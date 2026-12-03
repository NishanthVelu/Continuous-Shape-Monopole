"""
Continuous Shape Monopole V20 geometry generator.

Standalone implementation. Does not modify V18/V19 or shared GeometryConfig.

Geometry convention
-------------------
Array indexing is [y, x]. A cell is 1 mm x 1 mm.
Grid: 80 x 20 mm; fixed stem: x=30, y=0..11.
Forbidden cells: x=0..1 and y=0..1.
Design window: x=5..54 (50 cells), y=2..19 (18 cells).
The centreline starts at (x=30, y=12), immediately above the fixed stem.

A variable-width metal mask is produced by taking the union of square
cross-sections around centreline points. The width at each centreline point
can vary independently (with a smooth random profile by default).
Cross-sections are clipped to the design window. The centreline topology
is validated separately from the widened metal mask.

Important: 630 mm² is the provisional minimum generated-metal area in the
50 x 18 mm design window (70% of 900 mm²). It is configurable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class V20Config:
    grid_width_mm: int = 80
    grid_height_mm: int = 20
    cell_size_mm: int = 1
    feed_x_cell: int = 30
    stem_length_cells: int = 12
    left_forbidden_cells: int = 2
    bottom_forbidden_cells: int = 2
    design_x_min: int = 5
    design_x_max: int = 54  # inclusive: 50 cells
    design_y_min: int = 2
    design_y_max: int = 19  # inclusive: 18 cells
    minimum_generated_area_mm2: int = 630
    minimum_width_cells: int = 1
    maximum_width_cells: int = 17
    max_centreline_steps: int = 260
    max_attempts_per_geometry: int = 250
    random_seed: int = 20261202

    @property
    def shape(self) -> tuple[int, int]:
        return self.grid_height_mm, self.grid_width_mm

    @property
    def window_area(self) -> int:
        return (self.design_x_max - self.design_x_min + 1) * (
            self.design_y_max - self.design_y_min + 1
        )

    def validate(self) -> None:
        if self.grid_width_mm != 80 or self.grid_height_mm != 20:
            raise ValueError("V20 baseline expects an 80 x 20 mm grid.")
        if not (0 <= self.feed_x_cell < self.grid_width_mm):
            raise ValueError("feed_x_cell is outside the grid.")
        if self.stem_length_cells < 1 or self.stem_length_cells > self.grid_height_mm:
            raise ValueError("Invalid stem length.")
        if self.design_x_min < self.left_forbidden_cells:
            raise ValueError("Design window overlaps the left forbidden strip.")
        if self.design_y_min < self.bottom_forbidden_cells:
            raise ValueError("Design window overlaps the bottom forbidden strip.")
        if not (0 <= self.design_x_min <= self.design_x_max < self.grid_width_mm):
            raise ValueError("Invalid design-window x bounds.")
        if not (0 <= self.design_y_min <= self.design_y_max < self.grid_height_mm):
            raise ValueError("Invalid design-window y bounds.")
        if not (1 <= self.minimum_width_cells <= self.maximum_width_cells):
            raise ValueError("Invalid width range.")
        if self.minimum_generated_area_mm2 > self.window_area:
            raise ValueError("Minimum area exceeds the design-window area.")
        if self.minimum_generated_area_mm2 < 1:
            raise ValueError("Minimum generated area must be positive.")


def make_base_masks(cfg: V20Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cfg.validate()
    forbidden = np.zeros(cfg.shape, dtype=bool)
    forbidden[:, :cfg.left_forbidden_cells] = True
    forbidden[:cfg.bottom_forbidden_cells, :] = True

    fixed = np.zeros(cfg.shape, dtype=bool)
    stem_top = cfg.stem_length_cells - 1
    fixed[: cfg.stem_length_cells, cfg.feed_x_cell] = True

    allowed_window = np.zeros(cfg.shape, dtype=bool)
    allowed_window[
        cfg.design_y_min : cfg.design_y_max + 1,
        cfg.design_x_min : cfg.design_x_max + 1,
    ] = True
    return forbidden, fixed, allowed_window


def _neighbours4(point: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    x, y = point
    return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))


def validate_centreline(
    path: Iterable[tuple[int, int]], cfg: V20Config
) -> tuple[bool, list[str]]:
    points = list(path)
    errors: list[str] = []
    if len(points) < 2:
        return False, ["Centreline must contain at least two cells."]
    if points[0] != (cfg.feed_x_cell, cfg.stem_length_cells):
        errors.append("Centreline does not start immediately above the fixed stem.")
    if len(set(points)) != len(points):
        errors.append("Centreline revisits a cell (self-intersection).")

    for a, b in zip(points, points[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            errors.append("Centreline contains a non-orthogonal or disconnected step.")
            break

    point_set = set(points)
    for i, point in enumerate(points):
        occupied_neighbours = sum(n in point_set for n in _neighbours4(point))
        expected = 1 if i in (0, len(points) - 1) else 2
        if occupied_neighbours != expected:
            errors.append(
                f"Centreline topology violation at {point}: "
                f"degree {occupied_neighbours}, expected {expected}."
            )
            break

    for x, y in points:
        if not (
            cfg.design_x_min <= x <= cfg.design_x_max
            and cfg.design_y_min <= y <= cfg.design_y_max
        ):
            errors.append(f"Centreline cell {(x, y)} is outside the design window.")
            break
    return not errors, errors


def _make_self_avoiding_walk(cfg: V20Config, rng: np.random.Generator):
    """
    Build a simple serpentine centreline with randomized row spacing/direction.

    The path is one unbranched orthogonal chain. Runs are separated by at
    least one empty row, so the centreline does not self-touch. Width
    variation is applied later and is allowed to merge the metal regions.
    """
    x_left, x_right = cfg.design_x_min, cfg.design_x_max
    row_spacing = int(rng.choice([2, 2, 3]))
    rows = list(range(cfg.stem_length_cells, cfg.design_y_max + 1, row_spacing))
    if len(rows) < 2:
        return None

    first_direction = int(rng.choice([-1, 1]))
    first_edge = x_right if first_direction == 1 else x_left
    path = [(cfg.feed_x_cell, cfg.stem_length_cells)]

    # Start at the feed attachment and travel to a randomly selected edge.
    if first_direction == 1:
        path.extend((x, rows[0]) for x in range(cfg.feed_x_cell + 1, first_edge + 1))
    else:
        path.extend((x, rows[0]) for x in range(cfg.feed_x_cell - 1, first_edge - 1, -1))

    direction = -first_direction
    for row_index in range(1, len(rows)):
        previous_row, current_row = rows[row_index - 1], rows[row_index]
        connector_x = x_right if direction == -1 else x_left

        # Route through every intervening cell so the centreline stays 4-connected.
        for y in range(previous_row + 1, current_row + 1):
            path.append((connector_x, y))

        if direction == -1:
            path.extend((x, current_row) for x in range(x_right - 1, x_left - 1, -1))
        else:
            path.extend((x, current_row) for x in range(x_left + 1, x_right + 1))
        direction *= -1

    valid, _ = validate_centreline(path, cfg)
    return path if valid else None


def _smooth_width_profile(
    path_length: int, cfg: V20Config, rng: np.random.Generator
) -> np.ndarray:
    """Piecewise-smooth integer width profile; local width can change anywhere."""
    lo, hi = cfg.minimum_width_cells, cfg.maximum_width_cells
    knot_count = max(4, min(18, path_length // 5))
    knot_positions = np.linspace(0, path_length - 1, knot_count).round().astype(int)
    knot_widths = rng.integers(lo, hi + 1, size=knot_count)
    profile = np.interp(np.arange(path_length), knot_positions, knot_widths)
    profile += 1.5 + rng.normal(0.0, 0.8, size=path_length)
    return np.clip(np.rint(profile), lo, hi).astype(np.uint8)


def expand_variable_width(
    path: Iterable[tuple[int, int]],
    widths: np.ndarray,
    cfg: V20Config,
) -> np.ndarray:
    """
    Expand each centreline cell by its local perpendicular metal width.

    Horizontal path sections expand vertically; vertical sections expand
    horizontally. At a bend, both local cross-sections are unioned. This
    avoids using a square dilation kernel that would also artificially
    increase the conductor length at every point.
    """
    points = list(path)
    if len(points) != len(widths):
        raise ValueError("Each centreline cell must have exactly one width value.")

    mask = np.zeros(cfg.shape, dtype=bool)

    def add_horizontal_cross_section(x: int, y: int, width: int) -> None:
        low, high = (width - 1) // 2, width // 2
        y0 = max(cfg.design_y_min, y - low)
        y1 = min(cfg.design_y_max, y + high)
        if cfg.design_x_min <= x <= cfg.design_x_max:
            mask[y0 : y1 + 1, x] = True

    def add_vertical_cross_section(x: int, y: int, width: int) -> None:
        low, high = (width - 1) // 2, width // 2
        x0 = max(cfg.design_x_min, x - low)
        x1 = min(cfg.design_x_max, x + high)
        if cfg.design_y_min <= y <= cfg.design_y_max:
            mask[y, x0 : x1 + 1] = True

    for i, ((x, y), raw_width) in enumerate(zip(points, widths)):
        width = int(raw_width)
        if width < cfg.minimum_width_cells or width > cfg.maximum_width_cells:
            raise ValueError(f"Width {width} is outside the configured width range.")

        previous = points[i - 1] if i > 0 else None
        following = points[i + 1] if i + 1 < len(points) else None
        horizontal = (
            (previous is not None and previous[1] == y)
            or (following is not None and following[1] == y)
        )
        vertical = (
            (previous is not None and previous[0] == x)
            or (following is not None and following[0] == x)
        )
        if horizontal:
            add_horizontal_cross_section(x, y, width)
        if vertical:
            add_vertical_cross_section(x, y, width)

    # The fixed stem is modelled separately; remove overlapping stem cells
    # from the generated-extension mask to avoid double-counting its area.
    mask[: cfg.stem_length_cells, cfg.feed_x_cell] = False
    return mask


def _sha256(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask.astype(np.uint8)).tobytes()).hexdigest()


def validate_geometry(
    path: list[tuple[int, int]],
    widths: np.ndarray,
    metal_mask: np.ndarray,
    cfg: V20Config,
) -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    centreline_ok, centreline_errors = validate_centreline(path, cfg)
    errors.extend(centreline_errors)

    forbidden, fixed, window = make_base_masks(cfg)
    if metal_mask.shape != cfg.shape:
        errors.append("Metal mask has an incorrect shape.")
    if np.any(metal_mask & forbidden):
        errors.append("Generated metal overlaps a forbidden region.")
    if np.any(metal_mask & ~window):
        errors.append("Generated metal extends outside the design window.")
    # Extension may occupy lower rows, but the fixed stem cells themselves
    # are excluded from the extension mask and counted only in fixed_stem.
    if np.any(metal_mask[: cfg.stem_length_cells, cfg.feed_x_cell]):
        errors.append("Generated extension double-counts fixed-stem cells.")
    if not metal_mask[ cfg.stem_length_cells, cfg.feed_x_cell ]:
        errors.append("Generated metal is not connected to the fixed stem attachment.")

    # Full conductor must be one connected 4-neighbour component.
    full = fixed | metal_mask
    ys, xs = np.where(full)
    if len(xs):
        seen = {(int(xs[0]), int(ys[0]))}
        stack = list(seen)
        while stack:
            x, y = stack.pop()
            for nx, ny in _neighbours4((x, y)):
                if 0 <= nx < cfg.grid_width_mm and 0 <= ny < cfg.grid_height_mm:
                    if full[ny, nx] and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
        if len(seen) != int(full.sum()):
            errors.append("Full conductor is not 4-neighbour connected.")

    area = int(metal_mask.sum())
    if area < cfg.minimum_generated_area_mm2:
        errors.append(
            f"Generated area {area} mm² is below the "
            f"{cfg.minimum_generated_area_mm2} mm² minimum."
        )

    xs_m, ys_m = np.where(metal_mask)[1], np.where(metal_mask)[0]
    metrics = {
        "generated_metal_area_mm2": area,
        "window_area_mm2": cfg.window_area,
        "area_utilization": area / cfg.window_area,
        "centreline_length_mm": len(path) - 1,
        "centreline_cells": len(path),
        "width_min_cells": int(np.min(widths)),
        "width_max_cells": int(np.max(widths)),
        "width_mean_cells": float(np.mean(widths)),
        "horizontal_span_mm": int(xs_m.max() - xs_m.min() + 1) if len(xs_m) else 0,
        "vertical_span_mm": int(ys_m.max() - ys_m.min() + 1) if len(ys_m) else 0,
        "geometry_hash": _sha256(metal_mask),
        "centreline_valid": centreline_ok,
    }
    return not errors, errors, metrics


def generate_one(
    cfg: V20Config, rng: np.random.Generator, geometry_id: int
) -> dict | None:
    for _ in range(cfg.max_attempts_per_geometry):
        path = _make_self_avoiding_walk(cfg, rng)
        if path is None:
            continue
        widths = _smooth_width_profile(len(path), cfg, rng)
        metal = expand_variable_width(path, widths, cfg)
        valid, errors, metrics = validate_geometry(path, widths, metal, cfg)
        if valid:
            return {
                "geometry_id": geometry_id,
                "centreline_xy": [[int(x), int(y)] for x, y in path],
                "width_profile_cells": widths.astype(int).tolist(),
                "extension_mask": metal.astype(np.uint8),
                "metrics": metrics,
            }
    return None


def generate_dataset(
    count: int,
    output_dir: str | Path,
    cfg: V20Config | None = None,
    seed: int | None = None,
) -> dict:
    if count < 1:
        raise ValueError("count must be at least 1.")
    cfg = cfg or V20Config()
    cfg.validate()
    rng = np.random.default_rng(cfg.random_seed if seed is None else seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    masks, records = [], []
    seen_hashes = set()
    attempts = 0
    max_total_attempts = count * cfg.max_attempts_per_geometry * 4

    while len(records) < count and attempts < max_total_attempts:
        attempts += 1
        item = generate_one(cfg, rng, len(records))
        if item is None:
            continue
        digest = item["metrics"]["geometry_hash"]
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        masks.append(item.pop("extension_mask"))
        records.append(item)

    if len(records) != count:
        raise RuntimeError(
            f"Only generated {len(records)} of {count} requested valid unique "
            f"geometries after {attempts} attempts. No partial dataset was saved."
        )

    np.savez_compressed(
        output / "csm_v20_geometries.npz",
        extension_masks=np.stack(masks).astype(np.uint8),
        fixed_stem=np.broadcast_to(
            make_base_masks(cfg)[1].astype(np.uint8), (count, *cfg.shape)
        ).copy(),
    )
    with (output / "csm_v20_metadata.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")

    report = {
        "generator": "Continuous Shape Monopole V20",
        "count_requested": count,
        "count_generated": len(records),
        "attempts": attempts,
        "config": asdict(cfg),
        "area_min_mm2": min(r["metrics"]["generated_metal_area_mm2"] for r in records),
        "area_max_mm2": max(r["metrics"]["generated_metal_area_mm2"] for r in records),
        "area_mean_mm2": float(np.mean([
            r["metrics"]["generated_metal_area_mm2"] for r in records
        ])),
        "unique_geometry_hashes": len(seen_hashes),
        "files": ["csm_v20_geometries.npz", "csm_v20_metadata.jsonl"],
    }
    (output / "csm_v20_generation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("data/csm_v20"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--minimum-area", type=int, default=630)
    args = parser.parse_args()

    cfg = V20Config(minimum_generated_area_mm2=args.minimum_area)
    report = generate_dataset(args.count, args.output, cfg, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
