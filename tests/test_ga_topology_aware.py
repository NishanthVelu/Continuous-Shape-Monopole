import numpy as np
import pytest
from config.geometry_config import GeometryConfig
from src.optimization.ga_topology_aware import (
    FeasibleGeometryFactory, TopologyAwareGA, dominates, geometry_hash
)

def dummy_evaluator(mask):
    # Test-only structural objectives; not electromagnetic fitness.
    ys, xs = np.where(mask == 1)
    span_x = float(xs.max() - xs.min()) if len(xs) else 0.0
    span_y = float(ys.max() - ys.min()) if len(ys) else 0.0
    return (span_x, span_y)

def test_dominance_minimization():
    assert dominates((1, 2), (2, 3))
    assert not dominates((2, 3), (1, 2))
    assert not dominates((1, 3), (2, 2))

def test_factory_exact_budget_and_validator():
    cfg=GeometryConfig()
    factory=FeasibleGeometryFactory(cfg,5)
    for _ in range(20):
        mask=factory.random_geometry()
        assert mask.shape==(20,80)
        assert int(mask.sum())==5

def test_mutation_and_crossover_keep_exact_budget():
    cfg=GeometryConfig()
    factory=FeasibleGeometryFactory(cfg,8)
    a=factory.random_geometry()
    b=factory.random_geometry()
    for _ in range(20):
        child=factory.mutate(a)
        assert int(child.sum())==8
        cross=factory.crossover(a,b)
        assert int(cross.sum())==8

def test_ga_runs_small_multiobjective_search():
    cfg=GeometryConfig()
    ga=TopologyAwareGA(cfg,5,dummy_evaluator,population_size=8,seed=11)
    final=ga.run(generations=2)
    assert len(final)==8
    assert len(ga.archive)>=8
    assert all(int(x.mask.sum())==5 for x in final)
    assert all(len(x.objectives)==2 for x in final)
    assert len(ga.history)==3

def test_invalid_budget_rejected():
    with pytest.raises(ValueError):
        FeasibleGeometryFactory(GeometryConfig(),0)
