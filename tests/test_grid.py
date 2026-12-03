import numpy as np
from config.geometry_config import GeometryConfig
from src.geometry.grid import create_base_geometry


def test_grid_dimensions():
    base = create_base_geometry(GeometryConfig())
    # mask[y, x] => 20 rows (height), 80 columns (width).
    assert base["fixed_mask"].shape == (20, 80)
    assert base["forbidden_mask"].shape == (20, 80)
    assert base["available_mask"].shape == (20, 80)


def test_left_forbidden_region():
    base = create_base_geometry(GeometryConfig())
    assert np.all(base["forbidden_mask"][:, 0:2])


def test_bottom_forbidden_region():
    base = create_base_geometry(GeometryConfig())
    assert np.all(base["forbidden_mask"][0:2, :])


def test_forbidden_regions_form_l_shape():
    mask = create_base_geometry(GeometryConfig())["forbidden_mask"]
    assert mask[10, 0] and mask[10, 1]
    assert mask[0, 10] and mask[1, 10]
    assert not mask[10, 10]


def test_fixed_antenna_bottom_overlap_is_intentional():
    base = create_base_geometry(GeometryConfig())
    fixed, forbidden = base["fixed_mask"], base["forbidden_mask"]
    assert fixed[0, 10] == 1 and forbidden[0, 10]
    assert fixed[1, 10] == 1 and forbidden[1, 10]
    assert np.all(fixed[2:12, 10] == 1)
    assert not np.any(fixed[12:, :])
