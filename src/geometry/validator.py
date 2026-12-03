
import numpy as np

from .grid import create_base_geometry
from .connectivity import is_connected, is_unbranched_path


def validate_geometry(
    mask,
    config,
    expected_horizontal_length_mm=None,
    path=None,
):
    """
    Validate a generated antenna geometry.

    If a path is supplied, verify that the path and geometry mask
    represent exactly the same conductor geometry.
    """

    errors = []
    mask = np.asarray(mask)

    expected_shape = (
        config.height_cells,
        config.width_cells,
    )

    if mask.shape != expected_shape:
        return {
            "valid": False,
            "errors": [
                f"Incorrect grid shape: {mask.shape}; "
                f"expected {expected_shape}."
            ],
        }

    if not np.all(np.isin(mask, [0, 1])):
        errors.append("Geometry mask must contain only 0 and 1.")

    base = create_base_geometry(config)

    forbidden = base["forbidden_mask"]
    fixed = base["fixed_mask"]

    forbidden_extension = (mask == 1) & forbidden & (fixed == 0)
    if np.any(forbidden_extension):
        errors.append("Generated extension occupies forbidden pixels.")

    if not np.all(mask[fixed == 1] == 1):
        errors.append("Fixed vertical antenna has been modified.")

    connected = is_connected(mask)
    unbranched = is_unbranched_path(mask)

    if not connected:
        errors.append("Antenna is not fully connected.")

    if not unbranched:
        errors.append(
            "Antenna is branched, contains a loop, or is not a simple path."
        )

    horizontal_steps = None

    if path is not None:
        normalized_path = []
        path_format_valid = True

        # Validate and normalize path coordinates.
        try:
            for point in path:
                if len(point) != 2:
                    raise ValueError

                x, y = map(int, point)
                normalized_path.append((x, y))

        except (TypeError, ValueError):
            path_format_valid = False
            errors.append(
                "Path must contain valid (x, y) coordinate pairs."
            )

        if path_format_valid:
            path = normalized_path

            if not path or path[0] != config.anchor:
                errors.append(
                    "Generated path does not start at the fixed anchor."
                )

            if len(path) != len(set(path)):
                errors.append("Generated path revisits an occupied cell.")

            # The fixed vertical antenna occupies physical Y=0..12 mm.
            # Its internal anchor is the final occupied cell (x=10, y=11).
            # The extension must immediately bend left or right at physical y=12 mm.
            if len(path) >= 2:
                first_dx = path[1][0] - path[0][0]
                first_dy = path[1][1] - path[0][1]
                if abs(first_dx) != 1 or first_dy != 0:
                    errors.append(
                        "The first extension step at the fixed antenna top (physical y=12 mm) must move left or right; vertical-first extension is forbidden."
                    )

            path_in_bounds = True

            for x, y in path:
                if not (
                    0 <= x < config.width_cells
                    and 0 <= y < config.height_cells
                ):
                    path_in_bounds = False
                    errors.append(
                        f"Path contains an out-of-bounds cell: {(x, y)}."
                    )
                    break

            if path_in_bounds:
                for x, y in path:
                    if forbidden[y, x]:
                        errors.append(
                            f"Path enters a forbidden pixel: {(x, y)}."
                        )
                        break

                # The extension may touch the fixed conductor only
                # at its starting anchor.
                for point in path[1:]:
                    x, y = point

                    if fixed[y, x] == 1:
                        errors.append(
                            "Generated path overlaps the fixed vertical "
                            "antenna beyond the anchor."
                        )
                        break

            for first, second in zip(path, path[1:]):
                distance = (
                    abs(second[0] - first[0])
                    + abs(second[1] - first[1])
                )

                if distance != 1:
                    errors.append(
                        "Path contains a non-adjacent movement."
                    )
                    break

            horizontal_steps = sum(
                first[0] != second[0]
                for first, second in zip(path, path[1:])
            )

            actual_length = (
                horizontal_steps * config.cell_size_mm
            )

            if expected_horizontal_length_mm is not None:
                if actual_length != expected_horizontal_length_mm:
                    errors.append(
                        f"Horizontal length mismatch: {actual_length} mm "
                        f"instead of {expected_horizontal_length_mm} mm."
                    )

            # Reconstruct the complete expected geometry:
            # fixed vertical conductor + generated path.
            if path_in_bounds:
                expected_mask = fixed.copy()

                for x, y in path:
                    expected_mask[y, x] = 1

                if not np.array_equal(mask, expected_mask):
                    errors.append(
                        "Geometry mask does not match the supplied path "
                        "and fixed vertical antenna."
                    )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "connected": connected,
        "unbranched": unbranched,
        "horizontal_steps": horizontal_steps,
        "occupied_cells": int(np.count_nonzero(mask)),
        "grid_shape": mask.shape,
    }
