#!/usr/bin/env python3
"""
Continuous Shape Monopole V21 geometry generator.

V21 follows the approved reference interpretation:
- 80 x 20 mm grid, 1 mm cells
- fixed 12 mm x=30 mm stem (cells y=0..11)
- extension centreline starts at (30, 12)
- horizontal extension span is exactly 50 mm (occupied x cells 5..54)
- variable local conductor breadth is 1..4 cells
- one orthogonal, unbranched, non-self-intersecting centreline
- no extension metal in forbidden left/bottom regions
- footprint utilization = extension metal cells / extension bounding-box cells
- minimum footprint utilization is 70%

The centreline length is measured and reported separately. It is not forced
to equal the 50 mm horizontal span.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

Point = Tuple[int, int]


@dataclass(frozen=True)
class V21Config:
    grid_width_mm: int = 80
    grid_height_mm: int = 20
    cell_size_mm: int = 1
    feed_x_cell: int = 30
    stem_length_cells: int = 12
    left_forbidden_cells: int = 2
    bottom_forbidden_cells: int = 2
    design_x_min: int = 5
    design_x_max: int = 54  # inclusive: 50 occupied columns
    design_y_min: int = 2
    design_y_max: int = 19
    min_width_cells: int = 1
    max_width_cells: int = 4
    min_footprint_utilization: float = 0.70
    min_lane_spacing: int = 2
    max_lane_spacing: int = 3
    max_profile_attempts: int = 100
    max_geometry_attempts: int = 500


def fixed_stem_mask(cfg: V21Config) -> np.ndarray:
    m = np.zeros((cfg.grid_height_mm, cfg.grid_width_mm), dtype=np.uint8)
    m[:cfg.stem_length_cells, cfg.feed_x_cell] = 1
    return m


def build_centreline(cfg: V21Config, rng: np.random.Generator) -> List[Point]:
    """Build a simple serpentine path with randomized lane spacing and direction."""
    ys = [cfg.stem_length_cells]
    while True:
        step = int(rng.integers(cfg.min_lane_spacing, cfg.max_lane_spacing + 1))
        nxt = ys[-1] + step
        if nxt > cfg.design_y_max - 1:
            break
        ys.append(nxt)
    if len(ys) < 3:
        raise RuntimeError("Insufficient vertical room for a useful multi-lane path")

    left, right = cfg.design_x_min, cfg.design_x_max
    first_dir = 1 if rng.integers(0, 2) else -1
    path: List[Point] = [(cfg.feed_x_cell, cfg.stem_length_cells)]
    x = cfg.feed_x_cell
    y = cfg.stem_length_cells
    direction = first_dir

    # First partial lane: feed to one outer edge.
    edge = right if direction > 0 else left
    while x != edge:
        x += direction
        path.append((x, y))

    # Remaining lanes traverse the complete horizontal span, alternating ends.
    for next_y in ys[1:]:
        # Vertical connector at the current edge.
        y_target = next_y
        y_step = 1 if y_target > y else -1
        while y != y_target:
            y += y_step
            path.append((x, y))
        direction *= -1
        target_x = right if direction > 0 else left
        while x != target_x:
            x += direction
            path.append((x, y))

    # The final path must have touched both horizontal boundaries.
    if min(px for px, _ in path) != left or max(px for px, _ in path) != right:
        raise RuntimeError("Centreline failed to span the full horizontal design range")
    return path


def smooth_width_profile(n: int, rng: np.random.Generator, cfg: V21Config) -> List[int]:
    """Piecewise-smooth integer breadth profile, with local changes along the path."""
    knot_count = max(8, min(30, n // 5))
    knot_x = np.linspace(0, n - 1, knot_count)
    # Bias toward 3-cell breadth so dense lanes can meet the 70% footprint target.
    knot_y = rng.choice(np.array([2, 3, 3, 3, 4]), size=knot_count)
    # Add a small random local perturbation before interpolation.
    vals = np.interp(np.arange(n), knot_x, knot_y)
    vals += rng.normal(0.0, 0.42, size=n)
    widths = np.clip(np.rint(vals), cfg.min_width_cells, cfg.max_width_cells).astype(int)
    # Guarantee meaningful local variation in each generated profile.
    if np.unique(widths).size < 2:
        widths[rng.integers(0, n)] = cfg.min_width_cells
        widths[rng.integers(0, n)] = cfg.max_width_cells
    return widths.tolist()


def expand_path(path: List[Point], widths: List[int], cfg: V21Config) -> np.ndarray:
    """Expand each centreline point perpendicular to its local segment."""
    mask = np.zeros((cfg.grid_height_mm, cfg.grid_width_mm), dtype=np.uint8)
    for i, ((x, y), width) in enumerate(zip(path, widths)):
        if i == 0:
            dx, dy = path[1][0] - x, path[1][1] - y
        elif i == len(path) - 1:
            dx, dy = x - path[i - 1][0], y - path[i - 1][1]
        else:
            dx1, dy1 = x - path[i - 1][0], y - path[i - 1][1]
            dx2, dy2 = path[i + 1][0] - x, path[i + 1][1] - y
            # At a corner, add cross-sections for both incident directions.
            dirs = [(dx1, dy1), (dx2, dy2)]
            for sx, sy in dirs:
                _paint_cross_section(mask, x, y, width, sx, sy, cfg)
            continue
        _paint_cross_section(mask, x, y, width, dx, dy, cfg)

    # Clip extension to the permitted design window.
    allowed = np.zeros_like(mask)
    allowed[cfg.design_y_min:cfg.design_y_max + 1,
            cfg.design_x_min:cfg.design_x_max + 1] = 1
    mask *= allowed
    # Stem is stored separately; retain a one-cell contact at y=12.
    stem = fixed_stem_mask(cfg)
    mask[stem.astype(bool)] = 0
    return mask


def _paint_cross_section(mask: np.ndarray, x: int, y: int, width: int,
                         dx: int, dy: int, cfg: V21Config) -> None:
    lo = -(width // 2)
    hi = lo + width - 1
    if abs(dx) == 1 and dy == 0:  # horizontal path: breadth along y
        for off in range(lo, hi + 1):
            yy = y + off
            if 0 <= yy < cfg.grid_height_mm:
                mask[yy, x] = 1
    elif abs(dy) == 1 and dx == 0:  # vertical path: breadth along x
        for off in range(lo, hi + 1):
            xx = x + off
            if 0 <= xx < cfg.grid_width_mm:
                mask[y, xx] = 1


def bbox_metrics(mask: np.ndarray) -> Dict[str, float]:
    yy, xx = np.where(mask > 0)
    if len(xx) == 0:
        return {"area_cells": 0, "bbox_width_cells": 0, "bbox_height_cells": 0,
                "bbox_area_cells": 0, "footprint_utilization": 0.0,
                "x_min": -1, "x_max": -1, "y_min": -1, "y_max": -1}
    xmin, xmax = int(xx.min()), int(xx.max())
    ymin, ymax = int(yy.min()), int(yy.max())
    bw, bh = xmax - xmin + 1, ymax - ymin + 1
    area = int(mask.sum())
    return {
        "area_cells": area,
        "bbox_width_cells": bw,
        "bbox_height_cells": bh,
        "bbox_area_cells": bw * bh,
        "footprint_utilization": area / (bw * bh),
        "x_min": xmin, "x_max": xmax, "y_min": ymin, "y_max": ymax,
    }


def validate_path(path: List[Point], cfg: V21Config) -> None:
    if len(path) < 2 or len(set(path)) != len(path):
        raise ValueError("Centreline is empty or self-intersecting")
    if path[0] != (cfg.feed_x_cell, cfg.stem_length_cells):
        raise ValueError("Centreline does not start at the stem attachment")
    for a, b in zip(path, path[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            raise ValueError("Centreline contains a non-orthogonal or skipped step")
    if min(x for x, _ in path) != cfg.design_x_min:
        raise ValueError("Horizontal span does not reach x minimum")
    if max(x for x, _ in path) != cfg.design_x_max:
        raise ValueError("Horizontal span does not reach x maximum")
    neighbours = {}
    points = set(path)
    for p in points:
        x, y = p
        neighbours[p] = sum(q in points for q in
            ((x-1,y), (x+1,y), (x,y-1), (x,y+1)))
    if neighbours[path[0]] != 1 or neighbours[path[-1]] != 1:
        raise ValueError("Centreline endpoints have invalid degree")
    if any(d != 2 for p, d in neighbours.items() if p not in (path[0], path[-1])):
        raise ValueError("Centreline contains a branch or non-simple connection")


def validate_geometry(extension: np.ndarray, stem: np.ndarray,
                      path: List[Point], widths: List[int], cfg: V21Config) -> Dict[str, float]:
    if extension.shape != (cfg.grid_height_mm, cfg.grid_width_mm):
        raise ValueError("Incorrect mask dimensions")
    if not np.isin(extension, [0, 1]).all():
        raise ValueError("Extension mask is not binary")
    if np.any(extension & stem):
        raise ValueError("Extension overlaps fixed stem")
    if extension[:, :cfg.left_forbidden_cells].any():
        raise ValueError("Extension enters left forbidden region")
    if extension[:cfg.bottom_forbidden_cells, :].any():
        raise ValueError("Extension enters bottom forbidden region")
    outside = extension.copy()
    outside[cfg.design_y_min:cfg.design_y_max + 1,
            cfg.design_x_min:cfg.design_x_max + 1] = 0
    if outside.any():
        raise ValueError("Extension lies outside design window")
    if len(path) != len(widths) or min(widths) < 1 or max(widths) > 4:
        raise ValueError("Invalid width profile")
    validate_path(path, cfg)

    full = np.maximum(extension, stem)
    # 4-neighbour connected-component count.
    seen = set()
    components = 0
    for yy, xx in zip(*np.where(full > 0)):
        start = (int(xx), int(yy))
        if start in seen:
            continue
        components += 1
        stack = [start]
        seen.add(start)
        while stack:
            x, y = stack.pop()
            for q in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                qx, qy = q
                if 0 <= qx < cfg.grid_width_mm and 0 <= qy < cfg.grid_height_mm:
                    if full[qy, qx] and q not in seen:
                        seen.add(q)
                        stack.append(q)
    if components != 1:
        raise ValueError(f"Conductor has {components} connected components")
    if not extension[cfg.stem_length_cells, cfg.feed_x_cell]:
        raise ValueError("Extension is not connected to the fixed stem")
    metrics = bbox_metrics(extension)
    if metrics["x_min"] != cfg.design_x_min or metrics["x_max"] != cfg.design_x_max:
        raise ValueError("Expanded conductor does not preserve exact 50 mm horizontal span")
    if metrics["footprint_utilization"] + 1e-12 < cfg.min_footprint_utilization:
        raise ValueError("Footprint utilization below 70%")
    metrics["centreline_points"] = len(path)
    metrics["centreline_length_mm"] = (len(path) - 1) * cfg.cell_size_mm
    metrics["horizontal_span_mm"] = (cfg.design_x_max - cfg.design_x_min + 1) * cfg.cell_size_mm
    metrics["width_min_cells"] = int(min(widths))
    metrics["width_max_cells"] = int(max(widths))
    metrics["width_unique_values"] = int(len(set(widths)))
    metrics["connected_components"] = components
    return metrics


def generate_one(index: int, rng: np.random.Generator, cfg: V21Config):
    stem = fixed_stem_mask(cfg)
    last_error = None
    for attempt in range(1, cfg.max_geometry_attempts + 1):
        path = build_centreline(cfg, rng)
        widths = smooth_width_profile(len(path), rng, cfg)
        extension = expand_path(path, widths, cfg)
        try:
            metrics = validate_geometry(extension, stem, path, widths, cfg)
            # A content hash is computed from the actual stored masks.
            digest = hashlib.sha256(np.concatenate([extension.ravel(), stem.ravel()]).tobytes()).hexdigest()
            record = {
                "geometry_id": f"V21_{index:05d}",
                "geometry_hash_sha256": digest,
                "centreline": [[int(x), int(y)] for x, y in path],
                "width_profile_cells": [int(w) for w in widths],
                **metrics,
            }
            return extension, stem, record, attempt
        except ValueError as exc:
            last_error = str(exc)
    raise RuntimeError(f"Could not generate geometry {index}: {last_error}")


def generate_dataset(count: int, output: Path, seed: int, cfg: V21Config):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    extensions, stems, records = [], [], []
    hashes = set()
    attempts_total = 0
    for i in range(1, count + 1):
        for duplicate_try in range(cfg.max_geometry_attempts):
            ext, stem, rec, attempts = generate_one(i, rng, cfg)
            attempts_total += attempts
            if rec["geometry_hash_sha256"] not in hashes:
                hashes.add(rec["geometry_hash_sha256"])
                extensions.append(ext)
                stems.append(stem)
                records.append(rec)
                break
        else:
            raise RuntimeError(f"Unable to generate unique geometry {i}; try a different seed or count")
        if i % 100 == 0 or i == count:
            print(f"Generated {i}/{count} geometries", flush=True)

    ext_arr = np.stack(extensions).astype(np.uint8)
    stem_arr = np.stack(stems).astype(np.uint8)
    np.savez_compressed(output / "csm_v21_geometries.npz",
                        extension_masks=ext_arr, fixed_stem_masks=stem_arr)
    with (output / "csm_v21_metadata.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    areas = [r["area_cells"] for r in records]
    utils = [r["footprint_utilization"] for r in records]
    lengths = [r["centreline_length_mm"] for r in records]
    report = {
        "generator": "Continuous Shape Monopole V21",
        "count_requested": count,
        "count_generated": len(records),
        "unique_geometry_hashes": len(hashes),
        "attempts_total": attempts_total,
        "config": asdict(cfg),
        "extension_area_min_mm2": int(min(areas)),
        "extension_area_max_mm2": int(max(areas)),
        "extension_area_mean_mm2": float(np.mean(areas)),
        "footprint_utilization_min": float(min(utils)),
        "footprint_utilization_max": float(max(utils)),
        "footprint_utilization_mean": float(np.mean(utils)),
        "centreline_length_min_mm": int(min(lengths)),
        "centreline_length_max_mm": int(max(lengths)),
        "centreline_length_mean_mm": float(np.mean(lengths)),
        "files": ["csm_v21_geometries.npz", "csm_v21_metadata.jsonl"],
    }
    (output / "csm_v21_generation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Generate V21 continuous-shape monopole geometries")
    parser.add_argument("--count", type=int, default=100, help="number of unique geometries")
    parser.add_argument("--output", type=Path, default=Path("data/csm_v21"))
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be >= 1")
    cfg = V21Config()
    generate_dataset(args.count, args.output, args.seed, cfg)


if __name__ == "__main__":
    main()
