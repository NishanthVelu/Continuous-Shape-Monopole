
from __future__ import annotations

from typing import Iterator

import numpy as np

from .grid import create_base_geometry


# Coordinates: (x, y)
# Array indexing: mask[y, x]
DIRECTIONS = (
    (0, 1),    # Up
    (1, 0),    # Right
    (0, -1),   # Down
    (-1, 0),   # Left
)


def maximum_vertical_step_bound(config, horizontal_steps: int, base=None) -> int:
    """Safe upper bound for vertical moves given the horizontal movement budget.

    The extension starts in the fixed antenna column. Each horizontal move
    can introduce at most one additional column, so the path can occupy cells
    in at most `horizontal_steps` other columns. This deliberately computes
    an upper bound; it does not guarantee that a path attaining it exists.
    """
    if horizontal_steps < 0:
        raise ValueError("horizontal_steps must be non-negative.")
    if base is None:
        base = create_base_geometry(config)

    fixed = base["fixed_mask"]
    forbidden = base["forbidden_mask"]
    width = fixed.shape[1]
    anchor_x = int(config.anchor[0])

    capacities = [
        int(np.count_nonzero((fixed[:, x] == 0) & (forbidden[:, x] == 0)))
        for x in range(width)
    ]
    other = [
        capacities[x]
        for x in range(width)
        if x != anchor_x and abs(x - anchor_x) <= horizontal_steps
    ]
    other.sort(reverse=True)

    maximum_extension_cells = capacities[anchor_x] + sum(other[:horizontal_steps])
    return max(0, maximum_extension_cells - horizontal_steps)


def iter_geometries(
    config,
    horizontal_length_mm: int,
    max_results: int | None = None,
    max_vertical_steps: int | None = None,
    exact_vertical_steps: int | None = None,
) -> Iterator[dict]:
    """
    Enumerate continuous, self-avoiding orthogonal antenna paths.

    The fixed vertical antenna remains unchanged.

    Horizontal length:
        Exact total horizontal movement, including left and right.

    Vertical movement:
        Allowed in both directions, subject to grid constraints.

    Enumeration:
        By default, uses iterative deepening over exact vertical
        movement counts, starting from zero.

        If exact_vertical_steps is supplied, only that exact
        vertical movement layer is enumerated.

    max_vertical_steps:
        Optional upper bound on vertical movements.
        None means use the maximum available extension-cell count.

    exact_vertical_steps:
        Optional exact vertical movement count to enumerate.
        Must be a non-negative integer not exceeding the
        available vertical search limit.

    max_results:
        Optional limit on the total number of returned geometries.
    """

    config.validate()

    target_horizontal_steps = config.validate_horizontal_length(
        horizontal_length_mm
    )

    # Validate result limit.
    if max_results is not None:
        if (
            not isinstance(max_results, int)
            or isinstance(max_results, bool)
            or max_results <= 0
        ):
            raise ValueError(
                "max_results must be a positive integer."
            )

    # Validate maximum vertical movement limit.
    if max_vertical_steps is not None:
        if (
            not isinstance(max_vertical_steps, int)
            or isinstance(max_vertical_steps, bool)
            or max_vertical_steps < 0
        ):
            raise ValueError(
                "max_vertical_steps must be a non-negative integer."
            )

    # Validate exact vertical movement request.
    if exact_vertical_steps is not None:
        if (
            not isinstance(exact_vertical_steps, int)
            or isinstance(exact_vertical_steps, bool)
            or exact_vertical_steps < 0
        ):
            raise ValueError(
                "exact_vertical_steps must be a non-negative integer."
            )

    # Construct the fixed and forbidden geometry.
    base = create_base_geometry(config)

    forbidden = base["forbidden_mask"]
    fixed_mask = base["fixed_mask"]

    height, width = fixed_mask.shape

    anchor = tuple(config.anchor)

    # Use only columns that can be reached with this horizontal movement budget.
    vertical_limit = maximum_vertical_step_bound(
        config, target_horizontal_steps, base=base
    )

    if max_vertical_steps is not None:
        vertical_limit = min(
            vertical_limit,
            max_vertical_steps,
        )

    # Select the vertical movement layers.
    if exact_vertical_steps is not None:

        if exact_vertical_steps > vertical_limit:
            raise ValueError(
                f"Requested exact_vertical_steps="
                f"{exact_vertical_steps} exceeds the available "
                f"vertical search limit of {vertical_limit}."
            )

        vertical_targets = (exact_vertical_steps,)

    else:
        # Preserve the original iterative-deepening behaviour.
        vertical_targets = range(vertical_limit + 1)

    generated_count = 0

    # Enumerate each selected exact vertical movement layer.
    for target_vertical_steps in vertical_targets:

        # All fixed antenna cells are initially occupied.
        occupied = {
            (int(x), int(y))
            for y, x in np.argwhere(fixed_mask == 1)
        }

        # Extension path starts at the fixed antenna anchor.
        path = [anchor]

        # Iterative DFS stack.
        frames = [{
            "next_direction": 0,
            "horizontal_steps": 0,
            "vertical_steps": 0,
            "yielded": False,
        }]

        while frames:

            frame = frames[-1]

            h_steps = frame["horizontal_steps"]
            v_steps = frame["vertical_steps"]

            # Check whether an exact movement-budget geometry
            # has been reached.
            if (
                h_steps == target_horizontal_steps
                and v_steps == target_vertical_steps
            ):

                if not frame["yielded"]:

                    frame["yielded"] = True

                    # Construct the complete geometry mask.
                    mask = fixed_mask.copy()

                    for x, y in path[1:]:
                        mask[y, x] = 1

                    generated_count += 1

                    yield {
                        "mask": mask,
                        "path": tuple(path),
                        "horizontal_length_mm": (
                            h_steps * config.cell_size_mm
                        ),
                        "horizontal_steps": h_steps,
                        "vertical_steps": v_steps,
                        "occupied_cells": int(
                            np.count_nonzero(mask)
                        ),
                    }

                    # Stop after reaching the requested
                    # total result limit.
                    if (
                        max_results is not None
                        and generated_count >= max_results
                    ):
                        return

                    continue

                # Backtrack after yielding this geometry.
                frames.pop()

                if frames:
                    removed = path.pop()
                    occupied.remove(removed)

                continue

            # Backtrack when all four directions have
            # been explored.
            if frame["next_direction"] >= len(DIRECTIONS):

                frames.pop()

                if frames:
                    removed = path.pop()
                    occupied.remove(removed)

                continue

            # Select the next movement direction.
            dx, dy = DIRECTIONS[frame["next_direction"]]
            frame["next_direction"] += 1

            # The fixed radiator occupies physical Y=0..12 mm.
            # Its physical top edge is y=12 mm; the internal seed is the
            # last occupied zero-based cell (x=10, y=11).
            # The first extension cell must be left or right of that seed.
            # Vertical extension moves are allowed only after this bend.
            if len(path) == 1 and dy != 0:
                continue

            next_h = h_steps + (1 if dx != 0 else 0)
            next_v = v_steps + (1 if dy != 0 else 0)

            # Enforce exact movement budgets.
            if next_h > target_horizontal_steps:
                continue

            if next_v > target_vertical_steps:
                continue

            current_x, current_y = path[-1]

            nx = current_x + dx
            ny = current_y + dy

            # Enforce grid boundaries.
            if not (0 <= nx < width and 0 <= ny < height):
                continue

            # Reject forbidden-region overlap.
            if forbidden[ny, nx]:
                continue

            candidate = (nx, ny)

            # Reject repeated pixels.
            if candidate in occupied:
                continue

            # Reject self-touching, branching and loops.
            touching_cells = []

            for ndx, ndy in DIRECTIONS:

                neighbour = (
                    nx + ndx,
                    ny + ndy,
                )

                if neighbour in occupied:
                    touching_cells.append(neighbour)

            # Only the immediately preceding path cell
            # may be adjacent to the new candidate.
            if touching_cells != [path[-1]]:
                continue

            # Accept the new path pixel.
            path.append(candidate)
            occupied.add(candidate)

            # Push the next DFS frame.
            frames.append({
                "next_direction": 0,
                "horizontal_steps": next_h,
                "vertical_steps": next_v,
                "yielded": False,
            })


def generate_geometries(
    config,
    horizontal_length_mm: int,
    max_results: int | None = 100,
    max_vertical_steps: int | None = None,
    exact_vertical_steps: int | None = None,
) -> list[dict]:
    """
    Convenience wrapper for collecting generated geometries.

    Parameters:
        config:
            Geometry configuration.

        horizontal_length_mm:
            Exact total horizontal movement in millimetres.

        max_results:
            Maximum number of geometries to collect.
            None means no result cap.

        max_vertical_steps:
            Maximum allowed vertical movement count.

        exact_vertical_steps:
            Enumerate only one exact vertical movement layer.

    Use max_results=None and max_vertical_steps=None only when
    genuinely requesting unrestricted exhaustive enumeration.
    """

    return list(
        iter_geometries(
            config=config,
            horizontal_length_mm=horizontal_length_mm,
            max_results=max_results,
            max_vertical_steps=max_vertical_steps,
            exact_vertical_steps=exact_vertical_steps,
        )
    )


class ResumableGeometryEnumerator:
    """
    Stateful DFS enumerator for one exact horizontal/vertical movement layer.

    Unlike iter_geometries(), this object exposes state_dict() so its
    traversal can be checkpointed and resumed without replaying earlier paths.
    """

    STATE_VERSION = 5

    def __init__(
        self,
        config,
        horizontal_length_mm: int,
        exact_vertical_steps: int,
        max_vertical_steps: int | None = None,
        state: dict | None = None,
    ):
        config.validate()
        self.config = config
        self.horizontal_length_mm = horizontal_length_mm
        self.target_horizontal_steps = config.validate_horizontal_length(
            horizontal_length_mm
        )

        if (
            not isinstance(exact_vertical_steps, int)
            or isinstance(exact_vertical_steps, bool)
            or exact_vertical_steps < 0
        ):
            raise ValueError("exact_vertical_steps must be a non-negative integer.")

        if max_vertical_steps is not None and (
            not isinstance(max_vertical_steps, int)
            or isinstance(max_vertical_steps, bool)
            or max_vertical_steps < 0
        ):
            raise ValueError("max_vertical_steps must be a non-negative integer.")

        self.base = create_base_geometry(config)
        self.forbidden = self.base["forbidden_mask"]
        self.fixed_mask = self.base["fixed_mask"]
        self.height, self.width = self.fixed_mask.shape
        self.anchor = tuple(config.anchor)

        vertical_limit = maximum_vertical_step_bound(
            config, self.target_horizontal_steps, base=self.base
        )
        if max_vertical_steps is not None:
            vertical_limit = min(vertical_limit, max_vertical_steps)

        if exact_vertical_steps > vertical_limit:
            raise ValueError(
                f"Requested exact_vertical_steps={exact_vertical_steps} "
                f"exceeds the available vertical search limit of {vertical_limit}."
            )

        self.exact_vertical_steps = exact_vertical_steps
        self.max_vertical_steps = max_vertical_steps
        self.signature = {
            "state_version": self.STATE_VERSION,
            "horizontal_length_mm": int(horizontal_length_mm),
            "target_horizontal_steps": int(self.target_horizontal_steps),
            "exact_vertical_steps": int(exact_vertical_steps),
            "max_vertical_steps": (
                None if max_vertical_steps is None else int(max_vertical_steps)
            ),
            "grid_shape": [int(self.height), int(self.width)],
            "anchor": [int(self.anchor[0]), int(self.anchor[1])],
            "cell_size_mm": float(config.cell_size_mm),
        }

        if state is None:
            self.path = [self.anchor]
            self.frames = [{
                "next_direction": 0,
                "horizontal_steps": 0,
                "vertical_steps": 0,
                "yielded": False,
            }]
            self.finished = False
        else:
            self._restore_state(state)

        self.occupied = {
            (int(x), int(y))
            for y, x in np.argwhere(self.fixed_mask == 1)
        }
        self.occupied.update(self.path[1:])

    def _restore_state(self, state: dict) -> None:
        if state.get("signature") != self.signature:
            raise ValueError(
                "Checkpoint configuration does not match this enumeration request."
            )
        if state.get("state_version") != self.STATE_VERSION:
            raise ValueError("Unsupported resumable-enumerator checkpoint version.")

        self.path = [tuple(map(int, point)) for point in state["path"]]
        self.frames = [
            {
                "next_direction": int(frame["next_direction"]),
                "horizontal_steps": int(frame["horizontal_steps"]),
                "vertical_steps": int(frame["vertical_steps"]),
                "yielded": bool(frame["yielded"]),
            }
            for frame in state["frames"]
        ]
        self.finished = bool(state["finished"])

        if self.finished:
            if self.path or self.frames:
                raise ValueError("Completed checkpoint must have an empty DFS stack.")
            return

        if not self.path or self.path[0] != self.anchor:
            raise ValueError("Checkpoint path does not start at the antenna anchor.")
        if len(self.path) != len(self.frames):
            raise ValueError("Checkpoint path and DFS stack lengths do not match.")
        if len(set(self.path)) != len(self.path):
            raise ValueError("Checkpoint path contains repeated coordinates.")

        for index, (x, y) in enumerate(self.path):
            if not (0 <= x < self.width and 0 <= y < self.height):
                raise ValueError("Checkpoint path contains an out-of-grid coordinate.")
            if self.forbidden[y, x]:
                raise ValueError("Checkpoint path intersects the forbidden region.")
            if index > 0:
                px, py = self.path[index - 1]
                if abs(x - px) + abs(y - py) != 1:
                    raise ValueError("Checkpoint path contains a non-orthogonal step.")

        for frame in self.frames:
            if not 0 <= frame["next_direction"] <= len(DIRECTIONS):
                raise ValueError("Checkpoint contains an invalid DFS direction index.")
            if frame["horizontal_steps"] < 0 or frame["vertical_steps"] < 0:
                raise ValueError("Checkpoint contains negative movement counts.")

    def state_dict(self) -> dict:
        """Return a JSON-serializable snapshot positioned after the last yield."""
        return {
            "state_version": self.STATE_VERSION,
            "signature": self.signature,
            "path": [[int(x), int(y)] for x, y in self.path],
            "frames": [dict(frame) for frame in self.frames],
            "finished": bool(self.finished),
        }

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        if self.finished:
            raise StopIteration

        while self.frames:
            frame = self.frames[-1]
            h_steps = frame["horizontal_steps"]
            v_steps = frame["vertical_steps"]

            if (
                h_steps == self.target_horizontal_steps
                and v_steps == self.exact_vertical_steps
            ):
                if not frame["yielded"]:
                    # Mark before returning. A checkpoint taken by the caller
                    # will therefore resume at the following DFS state.
                    frame["yielded"] = True
                    mask = self.fixed_mask.copy()
                    for x, y in self.path[1:]:
                        mask[y, x] = 1

                    return {
                        "mask": mask,
                        "path": tuple(self.path),
                        "horizontal_length_mm": (
                            h_steps * self.config.cell_size_mm
                        ),
                        "horizontal_steps": h_steps,
                        "vertical_steps": v_steps,
                        "occupied_cells": int(np.count_nonzero(mask)),
                    }

                self._backtrack()
                continue

            if frame["next_direction"] >= len(DIRECTIONS):
                self._backtrack()
                continue

            dx, dy = DIRECTIONS[frame["next_direction"]]
            frame["next_direction"] += 1

            # The fixed radiator occupies physical Y=0..12 mm.
            # Its physical top edge is y=12 mm; the internal seed is the
            # last occupied zero-based cell (x=10, y=11).
            # The first extension cell must be left or right of that seed.
            # Vertical extension moves are allowed only after this bend.
            if len(self.path) == 1 and dy != 0:
                continue

            next_h = h_steps + (1 if dx != 0 else 0)
            next_v = v_steps + (1 if dy != 0 else 0)

            if next_h > self.target_horizontal_steps:
                continue
            if next_v > self.exact_vertical_steps:
                continue

            current_x, current_y = self.path[-1]
            nx, ny = current_x + dx, current_y + dy

            if not (0 <= nx < self.width and 0 <= ny < self.height):
                continue
            if self.forbidden[ny, nx]:
                continue

            candidate = (nx, ny)
            if candidate in self.occupied:
                continue

            touching_cells = []
            for ndx, ndy in DIRECTIONS:
                neighbour = (nx + ndx, ny + ndy)
                if neighbour in self.occupied:
                    touching_cells.append(neighbour)

            if touching_cells != [self.path[-1]]:
                continue

            self.path.append(candidate)
            self.occupied.add(candidate)
            self.frames.append({
                "next_direction": 0,
                "horizontal_steps": next_h,
                "vertical_steps": next_v,
                "yielded": False,
            })

        self.finished = True
        raise StopIteration

    def _backtrack(self) -> None:
        self.frames.pop()
        if self.frames:
            removed = self.path.pop()
            self.occupied.remove(removed)
        else:
            self.path.clear()
            self.finished = True

