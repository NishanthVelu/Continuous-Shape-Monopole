from __future__ import annotations

import numpy as np
from .grid import create_base_geometry

# Search order prioritizes continuing horizontally, then vertical bumps.
DIRECTIONS = ((1, 0), (0, 1), (0, -1), (-1, 0))


class ResumablePixelBudgetEnumerator:
    """Enumerate simple continuous extensions using exactly N new 1 mm cells.

    The fixed antenna is already occupied. The path starts at its top cell;
    path[1:] are the N additional extension pixels. The first extension move
    must be horizontal. Horizontal and vertical moves share one total budget.
    """

    STATE_VERSION = 1

    def __init__(self, config, total_extension_pixels: int, state: dict | None = None):
        config.validate()
        if (not isinstance(total_extension_pixels, int)
                or isinstance(total_extension_pixels, bool)
                or total_extension_pixels < 1):
            raise ValueError("Total extension pixel budget must be a positive integer.")
        self.config = config
        self.total_extension_pixels = total_extension_pixels
        self.base = create_base_geometry(config)
        self.forbidden = self.base["forbidden_mask"]
        self.fixed = self.base["fixed_mask"]
        self.height, self.width = self.fixed.shape
        self.anchor = tuple(map(int, config.anchor))
        available = int(np.count_nonzero(self.base["available_mask"]))
        if total_extension_pixels > available:
            raise ValueError(
                f"Pixel budget {total_extension_pixels} exceeds the {available} available cells."
            )
        self.signature = {
            "state_version": self.STATE_VERSION,
            "total_extension_pixels": total_extension_pixels,
            "grid_shape": [self.height, self.width],
            "anchor": list(self.anchor),
            "cell_size_mm": config.cell_size_mm,
        }
        if state is None:
            self.path = [self.anchor]
            self.frames = [{"next_direction": 0, "yielded": False}]
            self.finished = False
        else:
            self._restore(state)
        self.occupied = {
            (int(x), int(y)) for y, x in np.argwhere(self.fixed == 1)
        }
        self.occupied.update(self.path[1:])

    def _restore(self, state):
        if state.get("signature") != self.signature or state.get("state_version") != self.STATE_VERSION:
            raise ValueError("Checkpoint does not match this pixel-budget enumeration rule.")
        self.path = [tuple(map(int, p)) for p in state["path"]]
        self.frames = [{"next_direction": int(f["next_direction"]), "yielded": bool(f["yielded"])} for f in state["frames"]]
        self.finished = bool(state["finished"])
        if self.finished:
            if self.path or self.frames:
                raise ValueError("Finished checkpoint must have an empty DFS stack.")
            return
        if not self.path or self.path[0] != self.anchor or len(self.path) != len(self.frames):
            raise ValueError("Invalid saved DFS path/stack.")
        if len(set(self.path)) != len(self.path):
            raise ValueError("Saved path contains repeated cells.")
        for i, (x, y) in enumerate(self.path):
            if not (0 <= x < self.width and 0 <= y < self.height) or self.forbidden[y, x]:
                raise ValueError("Saved path contains an invalid cell.")
            if i and abs(x-self.path[i-1][0]) + abs(y-self.path[i-1][1]) != 1:
                raise ValueError("Saved path contains a non-adjacent step.")
        if len(self.path) > 1 and self.path[1][1] != self.anchor[1]:
            raise ValueError("First extension step must be horizontal.")

    def state_dict(self):
        return {
            "state_version": self.STATE_VERSION,
            "signature": self.signature,
            "path": [[x, y] for x, y in self.path],
            "frames": [dict(f) for f in self.frames],
            "finished": self.finished,
        }

    def __iter__(self):
        return self

    def __next__(self):
        if self.finished:
            raise StopIteration
        while self.frames:
            frame = self.frames[-1]
            used = len(self.path) - 1
            if used == self.total_extension_pixels:
                if not frame["yielded"]:
                    frame["yielded"] = True
                    mask = self.fixed.copy()
                    for x, y in self.path[1:]:
                        mask[y, x] = 1
                    h = sum(a[0] != b[0] for a, b in zip(self.path, self.path[1:]))
                    v = self.total_extension_pixels - h
                    return {
                        "mask": mask,
                        "path": tuple(self.path),
                        "horizontal_steps": h,
                        "vertical_steps": v,
                        "extension_pixels": used,
                        "occupied_cells": int(np.count_nonzero(mask)),
                    }
                self._backtrack()
                continue
            if frame["next_direction"] >= len(DIRECTIONS):
                self._backtrack()
                continue
            dx, dy = DIRECTIONS[frame["next_direction"]]
            frame["next_direction"] += 1
            if len(self.path) == 1 and dy != 0:
                continue
            x, y = self.path[-1]
            nx, ny = x + dx, y + dy
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                continue
            if self.forbidden[ny, nx]:
                continue
            candidate = (nx, ny)
            if candidate in self.occupied:
                continue
            # Reject self-touching/branching: only the previous path cell may
            # be adjacent to the candidate among already occupied conductor cells.
            touching = []
            for ax, ay in DIRECTIONS:
                neighbour = (nx + ax, ny + ay)
                if neighbour in self.occupied:
                    touching.append(neighbour)
            if touching != [self.path[-1]]:
                continue
            self.path.append(candidate)
            self.occupied.add(candidate)
            self.frames.append({"next_direction": 0, "yielded": False})
        self.finished = True
        raise StopIteration

    def _backtrack(self):
        self.frames.pop()
        if self.frames:
            removed = self.path.pop()
            self.occupied.remove(removed)
        else:
            self.path.clear()
            self.finished = True
