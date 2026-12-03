import pytest
from config.geometry_config import GeometryConfig


def test_vertical_antenna_length():
    assert GeometryConfig().vertical_length_cells == 12


def test_vertical_antenna_position():
    config = GeometryConfig()
    assert config.vertical_start_y == 0
    assert config.vertical_end_y == 11


def test_anchor_position():
    assert GeometryConfig().anchor == (10, 11)


def test_feed_point_position():
    assert GeometryConfig().feed_point == (10.5, 0)


def test_horizontal_length_validation():
    config = GeometryConfig()
    assert config.validate_horizontal_length(50) == 50
    assert config.validate_horizontal_length(80) == 80


@pytest.mark.parametrize("length", [0, 81, -1])
def test_invalid_horizontal_length(length):
    with pytest.raises(ValueError):
        GeometryConfig().validate_horizontal_length(length)


def test_invalid_feed_position():
    with pytest.raises(ValueError):
        GeometryConfig(feed_x_cell=1).validate()
