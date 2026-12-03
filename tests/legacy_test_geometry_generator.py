import numpy as np
import pytest
from config.geometry_config import GeometryConfig
from src.geometry_generator import generate_geometry,validate_geometry,build_fixed_stem

@pytest.mark.parametrize("seed",[1,2,3,10,42,1234,20261202])
def test_geometry_constraints(seed):
    c=GeometryConfig(); r=generate_geometry(c,seed); m=validate_geometry(r,c)
    assert m["valid"] and m["horizontal_span_mm"]==50
    assert m["footprint_utilization_percent"]>=70
    assert m["connected_components"]==1 and m["stem_contacts"]==1

def test_fixed_stem_is_unchanged():
    c=GeometryConfig(); r=generate_geometry(c,101)
    assert np.array_equal(r["stem_mask"],build_fixed_stem(c))
    assert not np.any(r["extension_mask"] & r["stem_mask"])

def test_forbidden_regions():
    r=generate_geometry(seed=2026); e=r["extension_mask"]
    assert not e[:2,:].any() and not e[:,:2].any()

def test_exact_span():
    c=GeometryConfig(); e=generate_geometry(c,99)["extension_mask"]
    cols=np.flatnonzero(e.sum(axis=0))
    assert cols.min()==5 and cols.max()==54 and len(cols)==50
