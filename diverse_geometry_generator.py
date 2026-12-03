from __future__ import annotations

import hashlib
import random
from typing import Iterable

import numpy as np

from config.geometry_config import GeometryConfig
from src.geometry.grid import create_base_geometry
from src.geometry.connected_enumerator_v8 import validate_extension, graph_metrics

FAMILIES = ("meander", "branched_backbone", "tree", "loop_fold", "hybrid")
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _digest(mask: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(mask, dtype=np.uint8).tobytes()
    ).hexdigest()


def _allowed_cells(config: GeometryConfig):
    base = create_base_geometry(config)
    available = base["available_mask"].astype(bool)
    fixed = base["fixed_mask"].astype(bool)
    fixed_cells = {(int(x), int(y)) for y, x in np.argwhere(fixed)}
    anchors = {
        (config.anchor[0] - 1, config.anchor[1]),
        (config.anchor[0] + 1, config.anchor[1]),
    }
    allowed = set(anchors)

    for y, x in np.argwhere(available):
        point = (int(x), int(y))
        if point in anchors:
            continue
        if any(
            (point[0] + dx, point[1] + dy) in fixed_cells
            for dx, dy in DIRS
        ):
            continue
        allowed.add(point)

    return allowed, anchors


def _neighbours(point):
    x, y = point
    return [(x + dx, y + dy) for dx, dy in DIRS]


def _make_one(
    config: GeometryConfig,
    budget: int,
    family: str,
    rng: random.Random,
    allowed,
    anchors,
):
    """Build one exact-budget morphology-guided extension and validate it."""
    seed_cell = rng.choice(tuple(anchors))
    occupied = {seed_cell}
    direction = -1 if seed_cell[0] < config.anchor[0] else 1

    def add_path_from(start, step_dir, count, prefer_vertical=False):
        current = start
        added = 0

        for _ in range(count):
            if prefer_vertical:
                directions = [(0, 1), (0, -1)]
            else:
                directions = [(step_dir, 0), (0, 1), (0, -1)]

            rng.shuffle(directions)
            if not prefer_vertical:
                directions = [(step_dir, 0)] + [
                    direction_item
                    for direction_item in directions
                    if direction_item != (step_dir, 0)
                ]

            options = []
            for dx, dy in directions:
                candidate = (current[0] + dx, current[1] + dy)

                if candidate not in allowed or candidate in occupied:
                    continue

                existing = [
                    neighbour
                    for neighbour in _neighbours(candidate)
                    if neighbour in occupied
                ]

                # A path extension must touch only its preceding cell.
                if len(existing) == 1 and existing[0] == current:
                    options.append(candidate)

            if not options:
                break

            next_cell = options[0]
            occupied.add(next_cell)
            current = next_cell
            added += 1

        return added, current

    if family == "meander":
        current = seed_cell
        while len(occupied) < budget:
            run_length = rng.randint(3, 7)
            _, current = add_path_from(
                current, direction, min(run_length, budget - len(occupied))
            )

            if len(occupied) >= budget:
                break

            added, current = add_path_from(
                current,
                0,
                min(rng.randint(1, 3), budget - len(occupied)),
                prefer_vertical=True,
            )
            if added == 0:
                break

    elif family in ("branched_backbone", "hybrid"):
        low = max(12, budget // 2)
        high = max(13, int(budget * 0.72))
        backbone_target = min(budget, rng.randint(low, high))
        current = seed_cell
        _, current = add_path_from(current, direction, backbone_target - 1)

        backbone = sorted(
            occupied, key=lambda point: point[0], reverse=(direction < 0)
        )
        rng.shuffle(backbone)
        stride = max(1, len(backbone) // rng.randint(4, 8))
        branch_sources = backbone[::stride]

        for source in branch_sources:
            if len(occupied) >= budget:
                break

            vertical_direction = rng.choice([-1, 1])
            branch_length = min(rng.randint(1, 5), budget - len(occupied))
            current_branch = source

            for _ in range(branch_length):
                candidate = (
                    current_branch[0],
                    current_branch[1] + vertical_direction,
                )
                if (
                    candidate not in allowed
                    or candidate in occupied
                    or sum(n in occupied for n in _neighbours(candidate)) != 1
                ):
                    break

                occupied.add(candidate)
                current_branch = candidate

    else:
        # Tree-like growth uses single-neighbour additions. loop_fold reserves
        # some cells for a deliberate loop-closing operation below.
        reserve = min(6, max(2, budget // 8)) if family == "loop_fold" else 0
        tree_target = budget - reserve

        while len(occupied) < tree_target:
            frontier = {
                candidate
                for point in occupied
                for candidate in _neighbours(point)
                if candidate in allowed
                and candidate not in occupied
                and sum(n in occupied for n in _neighbours(candidate)) == 1
            }
            if not frontier:
                break
            occupied.add(rng.choice(tuple(frontier)))

    if family in ("loop_fold", "hybrid") and len(occupied) < budget:
        loop_goal = 1
        closed = 0

        while len(occupied) < budget and closed < loop_goal:
            closers = {
                candidate
                for point in occupied
                for candidate in _neighbours(point)
                if candidate in allowed
                and candidate not in occupied
                and sum(n in occupied for n in _neighbours(candidate)) >= 2
            }
            if not closers:
                break
            occupied.add(rng.choice(tuple(closers)))
            closed += 1

    # Fill any remaining budget with tree-like additions.
    while len(occupied) < budget:
        frontier = {
            candidate
            for point in occupied
            for candidate in _neighbours(point)
            if candidate in allowed
            and candidate not in occupied
            and sum(n in occupied for n in _neighbours(candidate)) == 1
        }
        if not frontier:
            return None
        occupied.add(rng.choice(tuple(frontier)))

    extension = np.zeros(
        (config.height_cells, config.width_cells), dtype=np.uint8
    )
    for x, y in occupied:
        extension[y, x] = 1

    valid, errors, metrics = validate_extension(extension, config, budget)
    if not valid:
        return None

    graph = graph_metrics(extension)
    ys, xs = np.where(extension)
    degrees = []
    for x, y in zip(xs, ys):
        degree = sum(
            0 <= x + dx < config.width_cells
            and 0 <= y + dy < config.height_cells
            and bool(extension[y + dy, x + dx])
            for dx, dy in DIRS
        )
        degrees.append(degree)

    return {
        "extension_mask": extension,
        "geometry_hash": metrics.get("geometry_hash") or _digest(extension),
        "family": family,
        "extension_pixels": int(extension.sum()),
        "branch_points": int(graph["branch_points"]),
        "cycle_rank": int(graph["cycle_rank"]),
        "endpoints": int(sum(degree == 1 for degree in degrees)),
        "horizontal_span": int(xs.max() - xs.min() + 1),
        "vertical_span": int(ys.max() - ys.min() + 1),
        "left_attachment": bool(metrics["left_attachment_used"]),
        "right_attachment": bool(metrics["right_attachment_used"]),
        "degree2_cells": int(sum(degree == 2 for degree in degrees)),
    }


class DiverseGeometrySampler:
    """
    Stateful, unbounded stochastic sampler.

    Each call to sample_batch() performs exactly `batch_size` attempts.
    It preserves its random generator and duplicate set between calls.
    It does NOT claim exhaustive enumeration. Run until manually stopped.
    """

    def __init__(self, config: GeometryConfig, budget: int):
        config.validate()
        if not isinstance(budget, int) or isinstance(budget, bool):
            raise TypeError("budget must be an integer")
        if not 1 <= budget <= 1394:
            raise ValueError("Pixel budget must be between 1 and 1394.")

        self.config = config
        self.budget = budget
        self.rng = random.Random()  # System-seeded; no user-facing seed.
        self.allowed, self.anchors = _allowed_cells(config)
        if budget > len(self.allowed):
            raise ValueError(
                f"Budget {budget} exceeds allowed extension cells "
                f"({len(self.allowed)})."
            )

        self.records = []
        self.seen = set()
        self.attempts = 0
        self.valid_attempts = 0
        self.duplicate_attempts = 0
        self.invalid_attempts = 0
        self.family_attempts = {family: 0 for family in FAMILIES}
        self.family_unique = {family: 0 for family in FAMILIES}

    def sample_batch(self, batch_size: int):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")

        new_records = []
        for _ in range(batch_size):
            family = FAMILIES[self.attempts % len(FAMILIES)]
            self.attempts += 1
            self.family_attempts[family] += 1

            record = _make_one(
                self.config,
                self.budget,
                family,
                self.rng,
                self.allowed,
                self.anchors,
            )

            if record is None:
                self.invalid_attempts += 1
                continue

            self.valid_attempts += 1
            digest = record["geometry_hash"]

            if digest in self.seen:
                self.duplicate_attempts += 1
                continue

            self.seen.add(digest)
            self.records.append(record)
            new_records.append(record)
            self.family_unique[family] += 1

        return new_records

    def report(self):
        return {
            "budget": self.budget,
            "attempts": self.attempts,
            "valid_attempts": self.valid_attempts,
            "invalid_attempts": self.invalid_attempts,
            "duplicate_attempts": self.duplicate_attempts,
            "unique_geometries": len(self.records),
            "family_attempts": dict(self.family_attempts),
            "family_unique_geometries": dict(self.family_unique),
            "status": "RUNNING",
            "sampling": "unbounded stochastic; stopped by user",
        }
