from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterator
import hashlib
import json
import copy

import numpy as np

from config.geometry_config import GeometryConfig
from src.geometry.grid import create_base_geometry


RULE_VERSION = 8
STATE_VERSION = 1
NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _cell_key(cell: tuple[int, int], width: int) -> int:
    x, y = cell
    return y * width + x


def _key_cell(key: int, width: int) -> tuple[int, int]:
    return key % width, key // width


def _neighbour_keys(key: int, width: int, height: int):
    x, y = _key_cell(key, width)
    if x > 0:
        yield key - 1
    if x + 1 < width:
        yield key + 1
    if y > 0:
        yield key - width
    if y + 1 < height:
        yield key + width


def _canonical_mask_digest(mask: np.ndarray) -> str:
    arr = np.ascontiguousarray(mask, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(json.dumps(list(arr.shape)).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def graph_metrics(mask: np.ndarray) -> dict:
    """Metrics of the complete conductor using 4-neighbour electrical edges."""
    mask = np.asarray(mask, dtype=np.uint8)
    ys, xs = np.where(mask == 1)
    vertices = len(xs)
    if vertices == 0:
        return {"vertices": 0, "edges": 0, "components": 0,
                "branch_points": 0, "cycle_rank": 0}
    h, w = mask.shape
    edges = 0
    degrees = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        degree = 0
        if x + 1 < w and mask[y, x + 1]:
            degree += 1
            edges += 1
        if x > 0 and mask[y, x - 1]:
            degree += 1
        if y + 1 < h and mask[y + 1, x]:
            degree += 1
            edges += 1
        if y > 0 and mask[y - 1, x]:
            degree += 1
        degrees.append(degree)

    unseen = set(zip(xs.tolist(), ys.tolist()))
    components = 0
    while unseen:
        components += 1
        start = unseen.pop()
        q = deque([start])
        while q:
            x, y = q.popleft()
            for dx, dy in NEIGHBOURS:
                p = (x + dx, y + dy)
                if p in unseen:
                    unseen.remove(p)
                    q.append(p)

    return {
        "vertices": vertices,
        "edges": edges,
        "components": components,
        "branch_points": sum(d >= 3 for d in degrees),
        "cycle_rank": edges - vertices + components,
    }


def validate_extension(
    extension_mask: np.ndarray,
    config: GeometryConfig,
    expected_pixels: int,
    left_attachment: tuple[int, int] | None = None,
    right_attachment: tuple[int, int] | None = None,
) -> tuple[bool, list[str], dict]:
    """
    Validate a V8 extension independently of its construction history.

    Diagonal adjacency is permitted but does not establish connectivity.
    Extension cells may touch the fixed antenna only at the two initial
    horizontal attachment cells.
    """
    errors: list[str] = []
    config.validate()
    base = create_base_geometry(config)
    ext = np.asarray(extension_mask)

    if ext.shape != base["fixed_mask"].shape:
        return False, ["Extension mask has the wrong grid shape."], {}

    if not np.isin(ext, [0, 1, False, True]).all():
        errors.append("Extension mask must be binary.")
        return False, errors, {}

    ext = ext.astype(np.uint8, copy=False)
    fixed = base["fixed_mask"].astype(bool)
    forbidden = base["forbidden_mask"].astype(bool)
    available = base["available_mask"].astype(bool)

    if np.any(ext & ~available):
        errors.append("Extension occupies a fixed or forbidden cell.")

    pixel_count = int(ext.sum())
    if pixel_count != int(expected_pixels):
        errors.append(
            f"Expected exactly {expected_pixels} extension cells; found {pixel_count}."
        )

    anchor_x, anchor_y = tuple(config.anchor)
    left = left_attachment or (anchor_x - 1, anchor_y)
    right = right_attachment or (anchor_x + 1, anchor_y)
    permitted = {left, right}

    for cell in permitted:
        x, y = cell
        if not (0 <= x < config.width_cells and 0 <= y < config.height_cells):
            errors.append(f"Permitted attachment {cell} lies outside the grid.")
        elif not available[y, x]:
            errors.append(f"Permitted attachment {cell} is not available.")

    occupied_cells = {(int(x), int(y)) for y, x in np.argwhere(ext == 1)}
    used_attachments = occupied_cells & permitted
    if not used_attachments:
        errors.append("At least one horizontal attachment cell must be occupied.")

    # No extension cell may touch the fixed antenna except at L/R attachment cells.
    fixed_cells = {(int(x), int(y)) for y, x in np.argwhere(fixed)}
    for x, y in occupied_cells:
        for dx, dy in NEIGHBOURS:
            p = (x + dx, y + dy)
            if p in fixed_cells and (x, y) not in permitted:
                errors.append(
                    f"Extension cell {(x, y)} reconnects to fixed antenna at {p}."
                )
                break

    # All extension cells must be edge-connected to the fixed antenna via L/R.
    full = fixed.astype(np.uint8) | ext
    metrics = graph_metrics(full)
    if metrics["components"] != 1:
        errors.append("Complete conductor is not 4-neighbour connected.")

    # More specifically, every extension cell must be reachable from the fixed stem.
    # This also rejects diagonal-only isolated components.
    if occupied_cells:
        start = next(iter(fixed_cells))
        visited = {start}
        q = deque([start])
        while q:
            x, y = q.popleft()
            for dx, dy in NEIGHBOURS:
                p = (x + dx, y + dy)
                if p in visited:
                    continue
                px, py = p
                if 0 <= px < config.width_cells and 0 <= py < config.height_cells:
                    if full[py, px]:
                        visited.add(p)
                        q.append(p)
        if not occupied_cells.issubset(visited):
            errors.append("One or more extension cells are not edge-connected to the antenna.")

    # Both initial attachment cells are allowed; no vertical-only first attachment.
    # If both are occupied, each is independently attached to the same fixed root.
    if any(c in occupied_cells for c in permitted):
        pass

    return len(errors) == 0, errors, {
        **metrics,
        "extension_pixels": pixel_count,
        "left_attachment_used": left in occupied_cells,
        "right_attachment_used": right in occupied_cells,
        "geometry_hash": _canonical_mask_digest(full),
    }


class ResumableConnectedGeometryEnumerator(Iterator[dict]):
    """
    Canonical fixed-root enumeration of connected extension cell sets.

    A virtual root represents the fixed antenna and is adjacent to both
    horizontal attachment cells. The left-rooted branch is explored first;
    after it is exhausted, the right-rooted branch excludes the left seed.
    This partitions geometries into:
      (1) all geometries containing the left attachment (including both),
      (2) geometries containing the right attachment but not the left.

    The Redelmeier-style untried/forbidden frontier prevents construction-order
    duplicates. Checkpoint state is JSON-serializable.
    """

    STATE_VERSION = STATE_VERSION

    def __init__(
        self,
        config: GeometryConfig,
        total_extension_pixels: int,
        state: dict | None = None,
    ):
        config.validate()
        if (not isinstance(total_extension_pixels, int)
                or isinstance(total_extension_pixels, bool)
                or total_extension_pixels < 1):
            raise ValueError("total_extension_pixels must be a positive integer.")

        self.config = config
        self.budget = total_extension_pixels
        self.base = create_base_geometry(config)
        self.fixed = self.base["fixed_mask"].astype(np.uint8)
        self.forbidden = self.base["forbidden_mask"].astype(bool)
        self.available = self.base["available_mask"].astype(bool)
        self.height, self.width = self.fixed.shape
        ax, ay = tuple(config.anchor)
        self.left = (ax - 1, ay)
        self.right = (ax + 1, ay)
        self.left_key = _cell_key(self.left, self.width)
        self.right_key = _cell_key(self.right, self.width)

        if not self._is_available(self.left) or not self._is_available(self.right):
            raise ValueError("Both horizontal attachment cells must be available.")

        self.allowed_keys = self._build_allowed_cells()
        self.signature = {
            "rule_version": RULE_VERSION,
            "state_version": self.STATE_VERSION,
            "budget": self.budget,
            "grid_shape": [self.height, self.width],
            "anchor": [ax, ay],
            "left_attachment": list(self.left),
            "right_attachment": list(self.right),
            "connectivity": "4-neighbour",
            "diagonal_touching": "allowed_but_not_connective",
            "antenna_reconnection": "initial_attachments_only",
        }

        if state is None:
            # One virtual-root frontier contains both legal first cells.
            # The canonical forbidden-set rule partitions results:
            # the left-seed branch includes geometries using left (including
            # both); after that branch returns, left becomes forbidden and
            # the right-seed branch enumerates right-only geometries.
            self.stack = [{
                "selected": [],
                "untried": sorted([self.left_key, self.right_key]),
                "forbidden": [],
                "branch": "virtual_root",
            }]
            self.finished = False
            self.yielded = 0
        else:
            self._restore_state(state)

    def _is_available(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height and bool(self.available[y, x])

    def _build_allowed_cells(self) -> set[int]:
        allowed = set()
        fixed_cells = {(int(x), int(y)) for y, x in np.argwhere(self.fixed == 1)}
        permitted = {self.left, self.right}
        for y, x in np.argwhere(self.available):
            cell = (int(x), int(y))
            if cell in permitted:
                allowed.add(_cell_key(cell, self.width))
                continue
            # Exclude any cell with an edge adjacency to the fixed antenna.
            # Diagonal proximity is intentionally not excluded.
            if any((cell[0] + dx, cell[1] + dy) in fixed_cells
                   for dx, dy in NEIGHBOURS):
                continue
            allowed.add(_cell_key(cell, self.width))
        return allowed

    def _restore_state(self, state: dict):
        if state.get("signature") != self.signature:
            raise ValueError("Checkpoint signature does not match this V8 search.")
        if state.get("state_version") != self.STATE_VERSION:
            raise ValueError("Unsupported V8 enumerator checkpoint version.")
        self.stack = state["stack"]
        self.finished = bool(state["finished"])
        self.yielded = int(state["yielded"])

    def state_dict(self) -> dict:
        # Return an independent snapshot: callers may continue the current
        # enumerator after checkpointing without mutating the saved state.
        return {
            "signature": copy.deepcopy(self.signature),
            "state_version": self.STATE_VERSION,
            "stack": copy.deepcopy(self.stack),
            "finished": self.finished,
            "yielded": self.yielded,
        }

    def __iter__(self):
        return self

    def __next__(self):
        if self.finished:
            raise StopIteration

        while self.stack:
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
            # Parent marks v forbidden for subsequent sibling branches.
            frame["forbidden"].append(v)

            if len(child_selected) == self.budget:
                ext = np.zeros((self.height, self.width), dtype=np.uint8)
                for key in child_selected:
                    x, y = _key_cell(key, self.width)
                    ext[y, x] = 1
                valid, errors, metrics = validate_extension(
                    ext, self.config, self.budget,
                    left_attachment=self.left, right_attachment=self.right,
                )
                if not valid:
                    # The construction rules should make these impossible;
                    # fail loudly rather than silently discard an algorithm bug.
                    raise RuntimeError("Enumerator produced invalid geometry: " + "; ".join(errors))
                self.yielded += 1
                return {
                    "extension_mask": ext,
                    "mask": (self.fixed | ext).astype(np.uint8),
                    "extension_cells": tuple(sorted(
                        (_key_cell(k, self.width) for k in child_selected),
                        key=lambda p: (p[1], p[0]),
                    )),
                    "left_attachment_used": metrics["left_attachment_used"],
                    "right_attachment_used": metrics["right_attachment_used"],
                    "branch_point_count": metrics["branch_points"],
                    "cycle_count": metrics["cycle_rank"],
                    "geometry_hash": metrics["geometry_hash"],
                    "extension_pixels": self.budget,
                }

            # New frontier = remaining candidates plus legal neighbours of v.
            # Existing forbidden/selected cells are excluded.
            candidates = set(frame["untried"])
            for nk in _neighbour_keys(v, self.width, self.height):
                if nk in self.allowed_keys:
                    candidates.add(nk)
            candidates.difference_update(child_selected)
            candidates.difference_update(forbidden)
            child = {
                "selected": sorted(child_selected),
                "untried": sorted(candidates),
                # Child inherits the parent's forbidden set before v is
                # forbidden at this level; this is the canonical DFS partition.
                "forbidden": sorted(forbidden),
                "branch": frame["branch"],
            }
            self.stack.append(child)

        self.finished = True
        raise StopIteration


def iter_connected_geometries(config, total_extension_pixels: int):
    return iter(ResumableConnectedGeometryEnumerator(config, total_extension_pixels))
