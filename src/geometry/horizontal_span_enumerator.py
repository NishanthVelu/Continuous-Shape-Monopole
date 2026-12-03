from __future__ import annotations

"""Exhaustively enumerate connected extensions built around an exact horizontal backbone.

The user-entered width W means exactly W consecutive occupied 1-mm cells in one
horizontal row, starting at one of the two permitted attachment cells and extending
away from the fixed stem. Additional occupied cells may branch vertically or form
loops, but must remain 4-neighbour connected to this backbone and obey V8 rules.
The fixed stem column is never available to extension cells.
"""

from collections import deque
from typing import Iterator
import copy
import numpy as np

from config.geometry_config import GeometryConfig
from src.geometry.grid import create_base_geometry
from src.geometry.connected_enumerator_v8 import (
    RULE_VERSION, NEIGHBOURS, _cell_key, _key_cell, _neighbour_keys,
    validate_extension,
)


class ResumableHorizontalSpanEnumerator(Iterator[dict]):
    """Enumerate all valid connected supersets of either exact-W horizontal backbone."""

    STATE_VERSION = 3

    def __init__(self, config: GeometryConfig, exact_horizontal_width_cells: int,
                 state: dict | None = None):
        config.validate()
        if (not isinstance(exact_horizontal_width_cells, int)
                or isinstance(exact_horizontal_width_cells, bool)
                or not 1 <= exact_horizontal_width_cells <= config.width_cells):
            raise ValueError("exact_horizontal_width_cells must be an integer within the grid width")

        self.config = config
        self.exact_width = exact_horizontal_width_cells
        base = create_base_geometry(config)
        self.fixed = base["fixed_mask"].astype(np.uint8)
        self.available = base["available_mask"].astype(bool)
        self.height, self.width = self.fixed.shape
        ax, ay = config.anchor
        self.attachments = ((ax - 1, ay), (ax + 1, ay))
        self.allowed_keys = self._build_allowed_cells()
        self.spines = self._build_spines()
        if not self.spines:
            raise ValueError(
                f"No {self.exact_width}-cell horizontal backbone fits from either permitted attachment."
            )

        self.signature = {
            "rule_version": RULE_VERSION,
            "state_version": self.STATE_VERSION,
            "mode": "exact_horizontal_backbone_plus_connected_branches",
            "exact_horizontal_width_cells": self.exact_width,
            "grid_shape": [self.height, self.width],
            "anchor": [ax, ay],
            "attachments": [list(p) for p in self.attachments],
            "connectivity": "4-neighbour",
            "stem_column_extension": "prohibited",
            "backbone": "exactly_W_consecutive_cells_from_one_attachment_away_from_stem",
            "additional_cells": "any_connected_superset_allowed_by_V8",
        }

        if state is None:
            self.stack = []
            self.spine_index = 0
            self._start_next_spine()
            self.finished = False
            self.yielded = 0
        else:
            self._restore_state(state)

    def _build_allowed_cells(self) -> set[int]:
        fixed_cells = {(int(x), int(y)) for y, x in np.argwhere(self.fixed == 1)}
        permitted = set(self.attachments)
        allowed: set[int] = set()
        for y, x in np.argwhere(self.available):
            cell = (int(x), int(y))
            if cell[0] == self.config.feed_x_cell:
                continue
            if cell in permitted or not any(
                (cell[0] + dx, cell[1] + dy) in fixed_cells for dx, dy in NEIGHBOURS
            ):
                allowed.add(_cell_key(cell, self.width))
        return allowed

    def _build_spines(self) -> list[tuple[str, tuple[int, ...]]]:
        ax, ay = self.config.anchor
        candidates = []
        # Each spine begins at its legal attachment and extends away from x=feed.
        for side, dx in (("left", -1), ("right", 1)):
            cells = tuple((ax + dx * i, ay) for i in range(1, self.exact_width + 1))
            if all(0 <= x < self.width and _cell_key((x, y), self.width) in self.allowed_keys
                   for x, y in cells):
                candidates.append((side, tuple(_cell_key(c, self.width) for c in cells)))
        return candidates

    def _start_next_spine(self) -> None:
        if self.spine_index >= len(self.spines):
            self.stack = []
            return
        _, seed_tuple = self.spines[self.spine_index]
        selected = set(seed_tuple)
        spine_xs = [key % self.width for key in selected]
        x_lo, x_hi = min(spine_xs), max(spine_xs)
        # Critical constraint: every additional branch cell must stay inside the
        # exact horizontal footprint occupied by the mandatory backbone.
        self.active_allowed_keys = {k for k in self.allowed_keys if x_lo <= (k % self.width) <= x_hi}
        frontier = set()
        for key in selected:
            frontier.update(n for n in _neighbour_keys(key, self.width, self.height)
                            if n in self.active_allowed_keys and n not in selected)
        self.stack = [{"selected": sorted(selected), "untried": sorted(frontier), "forbidden": []}]
        # Emit the mandatory straight horizontal backbone itself before its supersets.
        self.pending_seed = tuple(sorted(selected))

    def _restore_state(self, state: dict) -> None:
        if state.get("signature") != self.signature:
            raise ValueError("Checkpoint signature does not match this exact-backbone search")
        if state.get("state_version") != self.STATE_VERSION:
            raise ValueError("Unsupported exact-backbone checkpoint version")
        self.stack = copy.deepcopy(state["stack"])
        pending = state.get("pending_seed")
        self.pending_seed = tuple(pending) if pending is not None else None
        self.spine_index = int(state["spine_index"])
        if self.spine_index < len(self.spines):
            _, seed = self.spines[self.spine_index]
            xs = [k % self.width for k in seed]
            lo, hi = min(xs), max(xs)
            self.active_allowed_keys = {k for k in self.allowed_keys if lo <= (k % self.width) <= hi}
        else:
            self.active_allowed_keys = set()
        self.finished = bool(state["finished"])
        self.yielded = int(state["yielded"])

    def state_dict(self) -> dict:
        return {
            "signature": copy.deepcopy(self.signature),
            "state_version": self.STATE_VERSION,
            "stack": copy.deepcopy(self.stack),
            "pending_seed": list(self.pending_seed) if self.pending_seed is not None else None,
            "spine_index": self.spine_index,
            "finished": self.finished,
            "yielded": self.yielded,
        }

    def __iter__(self):
        return self

    def _make_result(self, selected_keys: set[int] | tuple[int, ...]) -> dict:
        ext = np.zeros((self.height, self.width), dtype=np.uint8)
        for key in selected_keys:
            x, y = _key_cell(key, self.width)
            ext[y, x] = 1
        valid, errors, metrics = validate_extension(
            ext, self.config, len(selected_keys),
            left_attachment=self.attachments[0], right_attachment=self.attachments[1],
        )
        if not valid:
            raise RuntimeError("Enumerator generated a V8-invalid geometry: " + "; ".join(errors))
        cells = tuple(sorted((_key_cell(k, self.width) for k in selected_keys),
                             key=lambda p: (p[1], p[0])))
        xs = [x for x, _ in cells]
        self.yielded += 1
        return {
            "extension_mask": ext,
            "mask": (self.fixed | ext).astype(np.uint8),
            "extension_cells": cells,
            "extension_pixels": len(selected_keys),
            "horizontal_width_cells": max(xs) - min(xs) + 1,
            "backbone_width_cells": self.exact_width,
            "backbone_side": self.spines[self.spine_index][0],
            "branch_point_count": metrics["branch_points"],
            "cycle_count": metrics["cycle_rank"],
            "left_attachment_used": metrics["left_attachment_used"],
            "right_attachment_used": metrics["right_attachment_used"],
            "geometry_hash": metrics["geometry_hash"],
        }

    def __next__(self) -> dict:
        if self.finished:
            raise StopIteration
        while True:
            if self.pending_seed is not None:
                seed = self.pending_seed
                self.pending_seed = None
                return self._make_result(seed)
            if not self.stack:
                self.spine_index += 1
                if self.spine_index >= len(self.spines):
                    self.finished = True
                    raise StopIteration
                self._start_next_spine()
                continue

            frame = self.stack[-1]
            if not frame["untried"]:
                self.stack.pop()
                continue

            v = frame["untried"].pop(0)
            selected = set(frame["selected"])
            forbidden = set(frame["forbidden"])
            if v in selected or v in forbidden or v not in self.allowed_keys:
                continue

            child_selected = selected | {v}
            frame["forbidden"].append(v)
            candidates = set(frame["untried"])
            for nk in _neighbour_keys(v, self.width, self.height):
                if nk in self.active_allowed_keys:
                    candidates.add(nk)
            candidates.difference_update(child_selected)
            candidates.difference_update(forbidden)
            self.stack.append({
                "selected": sorted(child_selected),
                "untried": sorted(candidates),
                "forbidden": sorted(forbidden),
            })

            return self._make_result(child_selected)



def iter_all_geometries_with_exact_horizontal_width(config: GeometryConfig,
                                                    exact_horizontal_width_cells: int):
    return iter(ResumableHorizontalSpanEnumerator(config, exact_horizontal_width_cells))
