import numpy as np

from config.geometry_config import CONFIG
from src.geometry_generator.validator import (
    create_fixed_va,
    create_forbidden_mask,
    validate_geometry,
    is_connected,
)


def test_grid_dimensions():
    assert CONFIG.width_cells == 80
    assert CONFIG.height_cells == 20


def test_fixed_va_dimensions():
    va = create_fixed_va()

    assert va.shape == (20, 80)
    assert np.count_nonzero(va) == 12
    assert np.all(va[8:20, 31] == 1)


def test_forbidden_regions():
    forbidden = create_forbidden_mask()

    assert np.all(forbidden[:, 0:2] == 1)
    assert np.all(forbidden[:, 78:80] == 1)
    assert np.all(forbidden[:, 2:78] == 0)


def test_right_connected_sample():
    mask = create_fixed_va()
    mask[13, 32:40] = 1

    valid, errors = validate_geometry(mask)

    assert valid, errors
    assert is_connected(mask)


def test_left_connected_sample():
    mask = create_fixed_va()
    mask[13, 23:31] = 1

    valid, errors = validate_geometry(mask)

    assert valid, errors
    assert is_connected(mask)


def test_disconnected_geometry_is_rejected():
    mask = create_fixed_va()
    mask[5, 10] = 1

    valid, errors = validate_geometry(mask)

    assert not valid
    assert any("connected component" in error for error in errors)