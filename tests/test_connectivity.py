
import numpy as np

from src.geometry.connectivity import (
    is_connected,
    is_unbranched_path
)


def test_connected_straight_path():
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[1:6, 3] = 1

    assert is_connected(mask)
    assert is_unbranched_path(mask)


def test_disconnected_geometry():
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[1, 1] = 1
    mask[5, 5] = 1

    assert not is_connected(mask)


def test_diagonal_contact_is_not_connected():
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[1, 1] = 1
    mask[2, 2] = 1

    assert not is_connected(mask)


def test_branched_geometry_is_rejected():
    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[4, 3:6] = 1
    mask[3, 4] = 1

    assert is_connected(mask)
    assert not is_unbranched_path(mask)
