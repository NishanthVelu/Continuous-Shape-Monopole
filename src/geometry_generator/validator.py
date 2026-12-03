from collections import deque
from typing import Optional, Sequence, Tuple
import numpy as np

from config.geometry_config import CONFIG, GeometryConfig


def create_fixed_va(config: GeometryConfig = CONFIG) -> np.ndarray:
    """Return the fixed vertical antenna mask. Array indexing is mask[y, x]."""
    mask = np.zeros((config.height_cells, config.width_cells), dtype=np.uint8)
    mask[
        config.vertical_top_y:config.vertical_bottom_y + 1,
        config.vertical_x,
    ] = 1
    return mask


def create_forbidden_mask(config: GeometryConfig = CONFIG) -> np.ndarray:
    """Return a mask in which 1 denotes a forbidden cell."""
    forbidden = np.zeros((config.height_cells, config.width_cells), dtype=np.uint8)
    forbidden[:, :config.left_forbidden_cells] = 1
    forbidden[:, config.right_forbidden_start_x:] = 1
    return forbidden


def is_connected(mask: np.ndarray) -> bool:
    """Check 4-neighbour connectivity of all occupied cells."""
    occupied = np.argwhere(mask == 1)
    if len(occupied) == 0:
        return False

    y0, x0 = map(int, occupied[0])
    visited = {(y0, x0)}
    queue = deque([(y0, x0)])
    height, width = mask.shape

    while queue:
        y, x = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if (
                0 <= ny < height
                and 0 <= nx < width
                and mask[ny, nx] == 1
                and (ny, nx) not in visited
            ):
                visited.add((ny, nx))
                queue.append((ny, nx))

    return len(visited) == len(occupied)


def _path_is_simple_orthogonal(path: Sequence[Tuple[int, int]]) -> bool:
    """A centreline must be unique-cell and 4-neighbour continuous."""
    if not path or len(set(path)) != len(path):
        return False
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        if abs(x1 - x2) + abs(y1 - y2) != 1:
            return False
    return True


def validate_geometry(
    mask: np.ndarray,
    config: GeometryConfig = CONFIG,
    *,
    left_path: Optional[Sequence[Tuple[int, int]]] = None,
    right_path: Optional[Sequence[Tuple[int, int]]] = None,
    expected_left_length: Optional[int] = None,
    expected_right_length: Optional[int] = None,
    geometry_type: Optional[str] = None,
) -> tuple[bool, list[str]]:
    """
    Strictly validate a generated raster geometry.

    Thickness is measured per HA x-column, excluding the fixed VA column.
    Paths are (x, y) centreline coordinates and their length is the number
    of centreline cells. The VA is excluded from HA length.
    """
    errors = []
    expected_shape = (config.height_cells, config.width_cells)

    if not isinstance(mask, np.ndarray):
        return False, ["Mask must be a NumPy array."]
    if mask.shape != expected_shape:
        return False, [f"Incorrect grid shape {mask.shape}; expected {expected_shape}."]

    if not np.isin(mask, (0, 1)).all():
        errors.append("Mask must contain only binary values 0 and 1.")
        return False, errors

    forbidden = create_forbidden_mask(config)
    if np.any(mask[forbidden == 1]):
        errors.append("Metal is present inside a forbidden region.")

    va = create_fixed_va(config)
    if not np.all(mask[va == 1] == 1):
        errors.append("The fixed vertical antenna is incomplete.")

    if mask[config.connection_y, config.connection_x] != 1:
        errors.append("The VA connection anchor is not occupied.")

    if not is_connected(mask):
        errors.append("All metal cells must form one 4-connected component.")

    # Validate the centreline metadata, where supplied.
    paths = {
        "left": list(left_path or []),
        "right": list(right_path or []),
    }
    expected = {
        "left": expected_left_length,
        "right": expected_right_length,
    }
    directions = {"left": -1, "right": 1}

    for side in ("left", "right"):
        path = paths[side]
        requested = expected[side]

        if requested is not None and len(path) != requested:
            errors.append(
                f"{side} centreline has {len(path)} cells; requested {requested}."
            )

        if path and not _path_is_simple_orthogonal(path):
            errors.append(f"{side} centreline is not a simple 4-connected path.")

        if path:
            root = (config.connection_x + directions[side], config.connection_y)
            if path[0] != root:
                errors.append(f"{side} centreline must start at {root}.")

            # A path may only progress outward or vertically, never back toward VA.
            for (x1, _), (x2, _) in zip(path, path[1:]):
                if directions[side] * (x2 - x1) < 0:
                    errors.append(f"{side} centreline moves back toward the VA.")
                    break

            if any(
                not (0 <= x < config.width_cells and 0 <= y < config.height_cells)
                for x, y in path
            ):
                errors.append(f"{side} centreline contains an out-of-grid cell.")

            if any(
                x < config.left_forbidden_cells
                or x >= config.right_forbidden_start_x
                for x, _ in path
            ):
                errors.append(f"{side} centreline enters a forbidden strip.")

    # HA must touch the VA only at the designated connection row.
    for adjacent_x in (config.vertical_x - 1, config.vertical_x + 1):
        if 0 <= adjacent_x < config.width_cells:
            touching_rows = np.flatnonzero(
                (mask[:, adjacent_x] == 1) & (va[:, config.vertical_x] == 1)
            )
            touching_rows = touching_rows[touching_rows != config.connection_y]
            if touching_rows.size:
                errors.append(
                    "HA contacts the VA outside the designated connection row "
                    f"at rows {touching_rows.tolist()}."
                )

    # Ensure HA exists only on the declared sides and does not add metal
    # to the VA column outside the fixed vertical antenna.
    va_column = mask[:, config.vertical_x]
    expected_va_column = va[:, config.vertical_x]
    if not np.array_equal(va_column, expected_va_column):
        errors.append("HA metal touches or extends into the VA column outside the fixed VA.")

    # Check actual raster thickness by column. The VA column is deliberately
    # excluded because its fixed length is 12 mm.
    for x in range(config.width_cells):
        if x == config.vertical_x:
            continue
        occupied_rows = np.flatnonzero(mask[:, x])
        if occupied_rows.size > config.max_ha_thickness_mm:
            errors.append(
                f"HA thickness exceeds {config.max_ha_thickness_mm} mm in column x={x} "
                f"({occupied_rows.size} occupied cells)."
            )

    if geometry_type is not None:
        if geometry_type not in ("left", "right", "both"):
            errors.append("geometry_type must be 'left', 'right', or 'both'.")
        else:
            if geometry_type == "left" and paths["right"]:
                errors.append("Right path supplied for left-only geometry.")
            if geometry_type == "right" and paths["left"]:
                errors.append("Left path supplied for right-only geometry.")
            if geometry_type == "both" and (not paths["left"] or not paths["right"]):
                errors.append("Both-side geometry requires both centreline paths.")

    total_length = sum(len(paths[s]) for s in ("left", "right"))
    if total_length > config.max_ha_length_mm:
        errors.append(
            f"Total HA centreline length {total_length} exceeds "
            f"{config.max_ha_length_mm} mm."
        )

    return len(errors) == 0, errors
