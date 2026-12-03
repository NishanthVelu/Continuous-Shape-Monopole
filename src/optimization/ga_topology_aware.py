from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence
import hashlib
import random

import numpy as np

from config.geometry_config import GeometryConfig
from src.geometry.connected_enumerator_v8 import validate_extension, graph_metrics
from src.geometry.grid import create_base_geometry


GA_VERSION = "1.1"
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def geometry_hash(mask: np.ndarray) -> str:
    """Stable digest for an extension mask (not the full fixed-plus-extension mask)."""
    arr = np.ascontiguousarray(mask, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _edge_neighbours(cell, width, height):
    x, y = cell
    for dx, dy in NEIGHBOURS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield nx, ny


class FeasibleGeometryFactory:
    """
    Stochastic exact-budget generator and topology-aware variation operators.

    All returned masks contain extension cells only. Feasibility is always
    decided by the authoritative V8 validator; graph connectivity is 4-neighbour.
    """

    def __init__(self, config: GeometryConfig, budget: int,
                 rng: random.Random | None = None):
        config.validate()
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise ValueError("budget must be a positive integer")
        self.config = config
        self.budget = budget
        self.rng = rng or random.Random()
        base = create_base_geometry(config)
        self.fixed = base["fixed_mask"].astype(np.uint8)
        self.available = base["available_mask"].astype(bool)
        self.height, self.width = self.fixed.shape
        ax, ay = config.anchor
        self.attachments = ((ax - 1, ay), (ax + 1, ay))
        self.allowed: set[tuple[int, int]] = set()
        fixed_cells = {(int(x), int(y)) for y, x in np.argwhere(self.fixed)}
        for y, x in np.argwhere(self.available):
            cell = (int(x), int(y))
            if cell in self.attachments:
                self.allowed.add(cell)
            elif not any((cell[0] + dx, cell[1] + dy) in fixed_cells
                         for dx, dy in NEIGHBOURS):
                self.allowed.add(cell)
        for cell in self.attachments:
            x, y = cell
            if not (0 <= x < self.width and 0 <= y < self.height
                    and self.available[y, x]):
                raise ValueError(f"Attachment cell {cell} is unavailable")
        if budget > len(self.allowed):
            raise ValueError(
                f"Budget {budget} exceeds allowed extension cells ({len(self.allowed)})."
            )

    def _frontier(self, selected: set[tuple[int, int]]) -> set[tuple[int, int]]:
        frontier = set()
        for cell in selected:
            for nxt in _edge_neighbours(cell, self.width, self.height):
                if nxt in self.allowed and nxt not in selected:
                    frontier.add(nxt)
        return frontier

    def _mask(self, cells: Iterable[tuple[int, int]]) -> np.ndarray:
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        for x, y in cells:
            mask[y, x] = 1
        return mask

    def _validate(self, cells):
        mask = self._mask(cells)
        ok, errors, metrics = validate_extension(mask, self.config, self.budget)
        if not ok:
            raise RuntimeError("Factory generated invalid geometry: " + "; ".join(errors))
        return mask, metrics

    def _occupied(self, mask: np.ndarray) -> set[tuple[int, int]]:
        arr = np.asarray(mask)
        if arr.shape != (self.height, self.width):
            raise ValueError("Mask shape does not match configured grid.")
        if not np.isin(arr, [0, 1, False, True]).all():
            raise ValueError("Extension mask must be binary.")
        return {(int(x), int(y)) for y, x in np.argwhere(arr == 1)}

    def random_geometry(self, preferred: np.ndarray | None = None) -> np.ndarray:
        """Grow a feasible connected-to-root shape to exactly the requested budget."""
        if self.budget == 1:
            seed = {self.rng.choice(self.attachments)}
        else:
            mode = self.rng.choice(("left", "right", "both"))
            seed = ({self.attachments[0]} if mode == "left" else
                    {self.attachments[1]} if mode == "right" else
                    set(self.attachments))
        if len(seed) > self.budget:
            seed = {self.rng.choice(tuple(seed))}

        selected = set(seed)
        preferred_cells = set()
        if preferred is not None:
            preferred_cells = self._occupied(preferred)
            preferred_cells.intersection_update(self.allowed)

        while len(selected) < self.budget:
            frontier = self._frontier(selected)
            if not frontier:
                raise RuntimeError("No feasible frontier remains before exact budget.")
            inherited = frontier.intersection(preferred_cells)
            pool = inherited if inherited and self.rng.random() < 0.75 else frontier
            selected.add(self.rng.choice(tuple(pool)))

        mask, _ = self._validate(selected)
        return mask

    def _local_degree(self, cell, cells):
        return sum(n in cells for n in _edge_neighbours(cell, self.width, self.height))

    def _candidate_score(self, candidate, cells, mode):
        """Score an addition by its effect on branch/loop structure."""
        degree = self._local_degree(candidate, cells)
        if mode == "loop":
            return (degree >= 2, degree, self.rng.random())
        if mode == "branch":
            # Prefer adding beside an existing degree-2 cell, making it degree 3.
            creates_branch = any(
                self._local_degree(n, cells) == 2
                for n in _edge_neighbours(candidate, self.width, self.height)
                if n in cells
            )
            return (creates_branch, degree, self.rng.random())
        return (self.rng.random(),)

    def mutate(self, parent: np.ndarray, attempts: int = 120,
               mode: str = "auto") -> np.ndarray:
        """
        Exact-budget one-cell exchange.

        mode: auto | neutral | branch | loop. Every accepted child is checked
        by V8; branch/loop modes bias candidate selection but do not guarantee
        a topology change when the budget or available frontier prevents it.
        """
        if mode not in {"auto", "neutral", "branch", "loop"}:
            raise ValueError("mode must be auto, neutral, branch, or loop")
        occupied = self._occupied(parent)
        if len(occupied) != self.budget:
            raise ValueError("Parent mask violates the exact extension budget.")

        for _ in range(attempts):
            remove = self.rng.choice(tuple(occupied))
            remaining = occupied - {remove}
            if not remaining:
                continue
            frontier = self._frontier(remaining) - occupied
            if not frontier:
                continue

            selected_mode = mode
            if selected_mode == "auto":
                selected_mode = self.rng.choices(
                    ("neutral", "branch", "loop"), weights=(0.5, 0.25, 0.25), k=1
                )[0]
            candidates = list(frontier)
            if selected_mode in {"branch", "loop"}:
                candidates.sort(
                    key=lambda c: self._candidate_score(c, remaining, selected_mode),
                    reverse=True,
                )
            else:
                self.rng.shuffle(candidates)

            # Try a small ranked subset first, then all remaining candidates.
            for add in candidates:
                child_cells = remaining | {add}
                child = self._mask(child_cells)
                ok, _, _ = validate_extension(child, self.config, self.budget)
                if ok:
                    return child
        # Guaranteed-feasible fallback; this is a replacement, not a local mutation.
        return self.random_geometry(parent)

    def crossover(self, parent_a: np.ndarray, parent_b: np.ndarray) -> np.ndarray:
        """
        Parent-union-biased connected regrowth.

        This is a feasibility-preserving heuristic crossover, not a classical
        bitwise crossover; inherited cells are preferentially retained when
        they lie on the growing frontier.
        """
        a, b = self._occupied(parent_a), self._occupied(parent_b)
        if len(a) != self.budget or len(b) != self.budget:
            raise ValueError("Both parents must satisfy the exact extension budget.")
        return self.random_geometry(preferred=self._mask(a | b))


@dataclass
class Individual:
    mask: np.ndarray
    objectives: tuple[float, ...] = ()
    rank: int = 0
    crowding_distance: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def digest(self):
        return geometry_hash(self.mask)


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """Pareto dominance when every objective is minimised."""
    if len(a) != len(b) or not a:
        raise ValueError("Objective vectors must have the same non-zero length.")
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def nondominated_sort(population: list[Individual]) -> list[list[Individual]]:
    if not population:
        return []
    dimensions = len(population[0].objectives)
    if dimensions == 0 or any(len(p.objectives) != dimensions for p in population):
        raise ValueError("All individuals must have the same non-empty objective vector.")
    if any(not np.isfinite(p.objectives).all() for p in population):
        raise ValueError("Objective values must all be finite.")

    dominates_set = {id(p): [] for p in population}
    dominated_count = {id(p): 0 for p in population}
    fronts: list[list[Individual]] = [[]]
    for p in population:
        for q in population:
            if p is q:
                continue
            if dominates(p.objectives, q.objectives):
                dominates_set[id(p)].append(q)
            elif dominates(q.objectives, p.objectives):
                dominated_count[id(p)] += 1
        if dominated_count[id(p)] == 0:
            p.rank = 0
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dominates_set[id(p)]:
                dominated_count[id(q)] -= 1
                if dominated_count[id(q)] == 0:
                    q.rank = i + 1
                    nxt.append(q)
        if nxt:
            fronts.append(nxt)
        i += 1
    return fronts


def assign_crowding_distance(front: list[Individual]) -> None:
    if not front:
        return
    dimensions = len(front[0].objectives)
    if dimensions == 0 or any(len(p.objectives) != dimensions for p in front):
        raise ValueError("All individuals must have same non-empty objective vectors.")
    for p in front:
        p.crowding_distance = 0.0
    if len(front) <= 2:
        for p in front:
            p.crowding_distance = float("inf")
        return
    for j in range(dimensions):
        ordered = sorted(front, key=lambda p: p.objectives[j])
        ordered[0].crowding_distance = float("inf")
        ordered[-1].crowding_distance = float("inf")
        lo, hi = ordered[0].objectives[j], ordered[-1].objectives[j]
        if hi == lo:
            continue
        for k in range(1, len(ordered) - 1):
            if not np.isinf(ordered[k].crowding_distance):
                ordered[k].crowding_distance += (
                    ordered[k + 1].objectives[j] - ordered[k - 1].objectives[j]
                ) / (hi - lo)


class TopologyAwareGA:
    """
    NSGA-II-style multi-objective optimisation over exact-budget V8 geometries.

    The evaluator returns a tuple of finite objectives, all minimised. EM fitness
    is deliberately injected: no target frequency or antenna metric is assumed.
    """

    def __init__(
        self,
        config: GeometryConfig,
        budget: int,
        evaluator: Callable[[np.ndarray], Sequence[float]],
        population_size: int = 40,
        mutation_rate: float = 0.35,
        crossover_rate: float = 0.8,
        seed: int = 42,
    ):
        if not isinstance(population_size, int) or isinstance(population_size, bool) or population_size < 4:
            raise ValueError("population_size must be an integer of at least 4.")
        if not 0.0 <= mutation_rate <= 1.0 or not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("Mutation and crossover rates must be between 0 and 1.")
        self.config = config
        self.budget = budget
        self.evaluator = evaluator
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.rng = random.Random(seed)
        self.factory = FeasibleGeometryFactory(config, budget, self.rng)
        self.archive: dict[str, Individual] = {}
        self.history: list[dict] = []
        self.objective_count: int | None = None
        self.operator_counts = {"crossover": 0, "mutation": 0, "branch_mutation": 0,
                                "loop_mutation": 0, "neutral_mutation": 0}

    def _evaluate(self, mask: np.ndarray) -> Individual:
        ok, errors, metrics = validate_extension(mask, self.config, self.budget)
        if not ok:
            raise ValueError("GA attempted to evaluate invalid geometry: " + "; ".join(errors))
        values = tuple(float(x) for x in self.evaluator(mask.copy()))
        if not values or not np.isfinite(values).all():
            raise ValueError("Evaluator must return one or more finite objective values.")
        if self.objective_count is None:
            self.objective_count = len(values)
        elif len(values) != self.objective_count:
            raise ValueError(
                f"Evaluator returned {len(values)} objectives; expected {self.objective_count}."
            )
        ind = Individual(mask=np.asarray(mask, dtype=np.uint8).copy(),
                         objectives=values, metadata=metrics)
        # Preserve the first measured record for a genotype; evaluator should be deterministic.
        self.archive.setdefault(ind.digest, ind)
        return ind

    def _tournament(self, population: list[Individual]) -> Individual:
        a, b = self.rng.sample(population, 2)
        if a.rank != b.rank:
            return a if a.rank < b.rank else b
        if a.crowding_distance != b.crowding_distance:
            return a if a.crowding_distance > b.crowding_distance else b
        return self.rng.choice((a, b))

    def _rank(self, population):
        fronts = nondominated_sort(population)
        for front in fronts:
            assign_crowding_distance(front)
        return fronts

    def initialize(self) -> list[Individual]:
        population, seen = [], set()
        max_tries = self.population_size * 200
        while len(population) < self.population_size and max_tries > 0:
            max_tries -= 1
            mask = self.factory.random_geometry()
            digest = geometry_hash(mask)
            if digest in seen:
                continue
            seen.add(digest)
            population.append(self._evaluate(mask))
        if len(population) < self.population_size:
            raise RuntimeError(
                f"Could create only {len(population)} unique geometries for "
                f"population size {self.population_size}. Reduce population size."
            )
        self._rank(population)
        return population

    def step(self, population: list[Individual]) -> list[Individual]:
        if len(population) != self.population_size:
            raise ValueError("Input population size does not match configured population_size.")
        self._rank(population)
        offspring, seen = [], {p.digest for p in population}
        attempts, max_attempts = 0, self.population_size * 300

        while len(offspring) < self.population_size and attempts < max_attempts:
            attempts += 1
            p1 = self._tournament(population)
            p2 = self._tournament(population)
            if self.rng.random() < self.crossover_rate:
                child_mask = self.factory.crossover(p1.mask, p2.mask)
                self.operator_counts["crossover"] += 1
            else:
                child_mask = p1.mask.copy()

            if self.rng.random() < self.mutation_rate:
                mode = self.rng.choices(
                    ("neutral", "branch", "loop"), weights=(0.5, 0.25, 0.25), k=1
                )[0]
                child_mask = self.factory.mutate(child_mask, mode=mode)
                self.operator_counts["mutation"] += 1
                self.operator_counts[f"{mode}_mutation"] += 1

            digest = geometry_hash(child_mask)
            if digest in seen:
                continue
            seen.add(digest)
            offspring.append(self._evaluate(child_mask))

        if len(offspring) < self.population_size:
            raise RuntimeError(
                "Could not produce enough unique offspring. The feasible search "
                "space may be small; reduce population size or adjust variation rates."
            )

        combined = population + offspring
        fronts = self._rank(combined)
        next_pop: list[Individual] = []
        for front in fronts:
            if len(next_pop) + len(front) <= self.population_size:
                next_pop.extend(front)
            else:
                ordered = sorted(front, key=lambda p: p.crowding_distance, reverse=True)
                next_pop.extend(ordered[:self.population_size - len(next_pop)])
                break
        self._rank(next_pop)
        self._record(next_pop)
        return next_pop

    def _record(self, population):
        objectives = np.asarray([p.objectives for p in population], dtype=float)
        self.history.append({
            "generation": len(self.history),
            "population_size": len(population),
            "unique_archive_size": len(self.archive),
            "pareto_count": len(nondominated_sort(population)[0]),
            "objective_min": objectives.min(axis=0).tolist(),
            "objective_mean": objectives.mean(axis=0).tolist(),
            "topology_counts": {
                "branch_points": int(sum(p.metadata.get("branch_points", 0) > 0 for p in population)),
                "cycle_rank_positive": int(sum(p.metadata.get("cycle_rank", 0) > 0 for p in population)),
            },
            "operator_counts": self.operator_counts.copy(),
        })

    def run(self, generations: int, population: list[Individual] | None = None):
        if not isinstance(generations, int) or isinstance(generations, bool) or generations < 0:
            raise ValueError("generations must be a non-negative integer.")
        pop = population if population is not None else self.initialize()
        if len(pop) != self.population_size:
            raise ValueError("Initial population size does not match population_size.")
        self._rank(pop)
        self._record(pop)
        for _ in range(generations):
            pop = self.step(pop)
        return pop

    def pareto_archive_records(self):
        """Return unique non-dominated archived genotypes and their objective values."""
        records = list(self.archive.values())
        if not records:
            return []
        fronts = nondominated_sort(records)
        return [
            {
                "geometry_hash": ind.digest,
                "objectives": list(ind.objectives),
                "extension_pixels": int(ind.mask.sum()),
                "branch_points": int(ind.metadata.get("branch_points", 0)),
                "cycle_rank": int(ind.metadata.get("cycle_rank", 0)),
                "mask": ind.mask.copy(),
            }
            for ind in fronts[0]
        ]

    def archive_records(self):
        """Return every unique evaluated genotype (not only Pareto-optimal ones)."""
        return [
            {
                "geometry_hash": digest,
                "objectives": list(ind.objectives),
                "extension_pixels": int(ind.mask.sum()),
                "branch_points": int(ind.metadata.get("branch_points", 0)),
                "cycle_rank": int(ind.metadata.get("cycle_rank", 0)),
                "mask": ind.mask.copy(),
            }
            for digest, ind in self.archive.items()
        ]
