from typing import Optional, Dict, List, Tuple
import numpy as np

from config.geometry_config import CONFIG, GeometryConfig
from .validator import create_fixed_va, validate_geometry


class GeometryGenerator:
    """
    Generate left, right, and both-side monopole geometries.

    Coordinates are (x, y); raster indexing is mask[y, x].
    HA length is the number of centreline cells, excluding the VA.
    Thickness is the number of occupied cells in an HA x-column.
    """

    def __init__(
        self,
        config: GeometryConfig = CONFIG,
        seed: Optional[int] = None,
        max_attempts: int = 300,
    ):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.max_attempts = max_attempts
        self.config.validate_config()

    def _inside_grid(self, x: int, y: int) -> bool:
        return (
            0 <= x < self.config.width_cells
            and 0 <= y < self.config.height_cells
            and x >= self.config.left_forbidden_cells
            and x < self.config.right_forbidden_start_x
        )

    def _random_arm_length(self, maximum: int) -> int:
        if maximum < 1:
            raise ValueError("Maximum arm length must be at least 1.")
        return int(self.rng.integers(1, maximum + 1))

    def _generate_arm(self, side: str, length: int) -> List[Tuple[int, int]]:
        """Generate an exact-length, simple, orthogonal, outward-progressing path."""
        if side not in ("left", "right"):
            raise ValueError("Side must be 'left' or 'right'.")
        if not isinstance(length, int) or length < 1:
            raise ValueError("Arm length must be a positive integer.")

        cfg = self.config
        direction = -1 if side == "left" else 1
        root = (cfg.connection_x + direction, cfg.connection_y)
        if not self._inside_grid(*root):
            raise ValueError(f"Starting HA cell {root} is outside the allowed region.")

        side_columns = (
            cfg.connection_x - cfg.left_forbidden_cells
            if side == "left"
            else cfg.right_forbidden_start_x - cfg.connection_x - 1
        )
        max_cells = 1 + max(0, side_columns - 1) * cfg.max_ha_thickness_mm
        if length > max_cells:
            raise ValueError(
                f"Requested {side} path length {length} exceeds the "
                f"constructible limit ({max_cells}) for this grid."
            )

        path = [root]
        remaining = length - 1
        x, y = root
        # The root column stays one cell thick to prevent extra VA contact.
        x += direction

        while remaining > 0:
            if not self._inside_grid(x, y):
                raise RuntimeError(f"Cannot place remaining {remaining} cells on {side}.")

            # Enter the next outward column at the current row.
            path.append((x, y))
            remaining -= 1
            if remaining == 0:
                break

            # Add up to three vertical steps, keeping this column's
            # centreline span <= four cells.
            up_room = y
            down_room = cfg.height_cells - 1 - y
            possible_dirs = [d for d, room in ((-1, up_room), (1, down_room)) if room > 0]

            if possible_dirs:
                chosen_dir = int(self.rng.choice(possible_dirs))
                room = up_room if chosen_dir == -1 else down_room
                max_steps = min(3, room, remaining)
                vertical_steps = int(self.rng.integers(0, max_steps + 1))
                for _ in range(vertical_steps):
                    y += chosen_dir
                    path.append((x, y))
                    remaining -= 1
                    if remaining == 0:
                        break

            if remaining == 0:
                break

            # Advance to the next column at the final row of this segment.
            x += direction

        return path

    def _rasterize_arm(
        self,
        mask: np.ndarray,
        path: List[Tuple[int, int]],
    ) -> None:
        """
        Rasterize each centreline column as one contiguous metal band.

        The band contains every centreline cell in that column and has a
        total height between the configured minimum and maximum. The HA
        root column is kept exactly one cell thick so it contacts the VA
        only at connection_y.
        """
        cfg = self.config
        by_column: dict[int, list[int]] = {}
        for x, y in path:
            by_column.setdefault(x, []).append(y)

        for x, centreline_rows in by_column.items():
            low = min(centreline_rows)
            high = max(centreline_rows)
            required = high - low + 1

            if required > cfg.max_ha_thickness_mm:
                raise ValueError(
                    f"Centreline occupies more than {cfg.max_ha_thickness_mm} "
                    f"rows in column x={x}."
                )

            is_root_column = x == path[0][0]
            thickness = 1 if is_root_column else int(
                self.rng.integers(
                    max(cfg.min_ha_thickness_mm, required),
                    cfg.max_ha_thickness_mm + 1,
                )
            )

            min_start = max(0, high - thickness + 1)
            max_start = min(low, cfg.height_cells - thickness)
            if min_start > max_start:
                raise ValueError("Thickness expansion cannot fit around the centreline.")
            start = int(self.rng.integers(min_start, max_start + 1))
            end = start + thickness

            for y in range(start, end):
                mask[y, x] = 1

    def _resolve_lengths(
        self,
        geometry_type: str,
        left_length: Optional[int],
        right_length: Optional[int],
    ) -> tuple[int, int]:
        maximum = self.config.max_ha_length_mm

        if geometry_type == "left":
            if right_length is not None:
                raise ValueError("right_length must not be supplied for left geometry.")
            left = self._random_arm_length(maximum) if left_length is None else left_length
            right = 0
            if not isinstance(left, int) or not 1 <= left <= maximum:
                raise ValueError(f"left_length must be an integer from 1 to {maximum}.")
            return left, right

        if geometry_type == "right":
            if left_length is not None:
                raise ValueError("left_length must not be supplied for right geometry.")
            right = self._random_arm_length(maximum) if right_length is None else right_length
            left = 0
            if not isinstance(right, int) or not 1 <= right <= maximum:
                raise ValueError(f"right_length must be an integer from 1 to {maximum}.")
            return left, right

        if left_length is None and right_length is None:
            total = int(self.rng.integers(2, maximum + 1))
            left = int(self.rng.integers(1, total))
            right = total - left
        elif left_length is None:
            if not isinstance(right_length, int) or not 1 <= right_length < maximum:
                raise ValueError(f"right_length must be an integer from 1 to {maximum - 1}.")
            left = self._random_arm_length(maximum - right_length)
            right = right_length
        elif right_length is None:
            if not isinstance(left_length, int) or not 1 <= left_length < maximum:
                raise ValueError(f"left_length must be an integer from 1 to {maximum - 1}.")
            left = left_length
            right = self._random_arm_length(maximum - left)
        else:
            left, right = left_length, right_length

        if not isinstance(left, int) or not isinstance(right, int):
            raise ValueError("Arm lengths must be integers.")
        if left < 1 or right < 1:
            raise ValueError("Both-side geometry requires positive arm lengths.")
        if left + right > maximum:
            raise ValueError(f"Combined HA length cannot exceed {maximum} mm.")
        return left, right

    def generate(
        self,
        geometry_type: str,
        left_length: Optional[int] = None,
        right_length: Optional[int] = None,
    ) -> Dict:
        if not isinstance(geometry_type, str):
            raise ValueError("geometry_type must be 'left', 'right', or 'both'.")
        geometry_type = geometry_type.lower()
        if geometry_type not in ("left", "right", "both"):
            raise ValueError("geometry_type must be 'left', 'right', or 'both'.")

        left_length, right_length = self._resolve_lengths(
            geometry_type, left_length, right_length
        )

        left_path = self._generate_arm("left", left_length) if left_length else []
        right_path = self._generate_arm("right", right_length) if right_length else []

        # Thickness choices can occasionally overlap into a >4-cell column.
        # Retry rasterization with fresh thickness draws; never return invalid metal.
        last_errors = []
        for _ in range(self.max_attempts):
            mask = create_fixed_va(self.config)
            try:
                if left_path:
                    self._rasterize_arm(mask, left_path)
                if right_path:
                    self._rasterize_arm(mask, right_path)
            except ValueError as exc:
                last_errors = [str(exc)]
                continue

            valid, errors = validate_geometry(
                mask,
                self.config,
                left_path=left_path,
                right_path=right_path,
                expected_left_length=left_length,
                expected_right_length=right_length,
                geometry_type=geometry_type,
            )
            if valid:
                return {
                    "mask": mask,
                    "geometry_type": geometry_type,
                    "left_length_mm": left_length,
                    "right_length_mm": right_length,
                    "total_ha_length_mm": left_length + right_length,
                    "left_path": left_path,
                    "right_path": right_path,
                    "metal_cells": int(mask.sum()),
                    "valid": True,
                    "validation_errors": [],
                }
            last_errors = errors

        raise RuntimeError(
            "Could not rasterize a valid geometry after "
            f"{self.max_attempts} attempts. Last validation errors: {last_errors}"
        )
