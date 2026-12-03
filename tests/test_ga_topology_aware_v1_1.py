import numpy as np
import pytest

from config.geometry_config import GeometryConfig
from src.geometry.connected_enumerator_v8 import validate_extension
from src.optimization.ga_topology_aware import (
    FeasibleGeometryFactory, TopologyAwareGA, Individual,
    dominates, nondominated_sort, geometry_hash,
)


def structural_evaluator(mask):
    ys, xs = np.where(mask == 1)
    return (float(xs.max() - xs.min()), float(ys.max() - ys.min()))


def test_dual_attachment_geometry_is_valid():
    cfg = GeometryConfig()
    factory = FeasibleGeometryFactory(cfg, 2)
    ext = np.zeros((cfg.height_cells, cfg.width_cells), dtype=np.uint8)
    ax, ay = cfg.anchor
    ext[ay, ax - 1] = 1
    ext[ay, ax + 1] = 1
    ok, errors, metrics = validate_extension(ext, cfg, 2)
    assert ok, errors
    assert metrics["left_attachment_used"]
    assert metrics["right_attachment_used"]


def test_factory_random_shapes_always_pass_authoritative_validator():
    cfg = GeometryConfig()
    factory = FeasibleGeometryFactory(cfg, 9)
    for _ in range(30):
        ext = factory.random_geometry()
        ok, errors, metrics = validate_extension(ext, cfg, 9)
        assert ok, errors
        assert int(ext.sum()) == 9
        assert metrics["components"] == 1


@pytest.mark.parametrize("mode", ["neutral", "branch", "loop", "auto"])
def test_topology_mutation_modes_preserve_v8_constraints(mode):
    cfg = GeometryConfig()
    factory = FeasibleGeometryFactory(cfg, 12)
    parent = factory.random_geometry()
    child = factory.mutate(parent, mode=mode)
    ok, errors, metrics = validate_extension(child, cfg, 12)
    assert ok, errors
    assert int(child.sum()) == 12
    assert metrics["components"] == 1


def test_crossover_preserves_exact_budget_and_v8_validity():
    cfg = GeometryConfig()
    factory = FeasibleGeometryFactory(cfg, 10)
    a, b = factory.random_geometry(), factory.random_geometry()
    child = factory.crossover(a, b)
    ok, errors, _ = validate_extension(child, cfg, 10)
    assert ok, errors
    assert int(child.sum()) == 10


def test_objective_dimension_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same non-zero length"):
        dominates((1.0, 2.0), (1.0,))
    pop = [Individual(np.zeros((20, 80)), (1.0, 2.0)),
           Individual(np.zeros((20, 80)), (1.0,))]
    with pytest.raises(ValueError, match="same non-empty objective"):
        nondominated_sort(pop)


def test_evaluator_objective_dimension_cannot_change():
    cfg = GeometryConfig()
    calls = {"n": 0}

    def changing_evaluator(mask):
        calls["n"] += 1
        return (1.0,) if calls["n"] == 1 else (1.0, 2.0)

    ga = TopologyAwareGA(cfg, 5, changing_evaluator, population_size=4, seed=4)
    ga._evaluate(ga.factory.random_geometry())
    with pytest.raises(ValueError, match="expected 1"):
        ga._evaluate(ga.factory.random_geometry())


def test_ga_population_is_genetically_unique_and_archive_is_valid():
    cfg = GeometryConfig()
    ga = TopologyAwareGA(cfg, 6, structural_evaluator, population_size=8, seed=17)
    final = ga.run(generations=2)
    digests = [p.digest for p in final]
    assert len(digests) == len(set(digests))
    assert all(p.mask.sum() == 6 for p in final)
    assert len(ga.archive_records()) == len(ga.archive)
    assert len(ga.pareto_archive_records()) >= 1
    assert len(ga.history) == 3


def test_invalid_mutation_mode_rejected():
    factory = FeasibleGeometryFactory(GeometryConfig(), 4)
    with pytest.raises(ValueError, match="mode must"):
        factory.mutate(factory.random_geometry(), mode="unknown")
