import numpy as np
import pytest

from src.geometry_generator.generator import GeometryGenerator
from config.geometry_config import CONFIG


def test_generate_right_geometry():
    generator = GeometryGenerator(seed=42)
    result = generator.generate("right", right_length=20)

    assert result["valid"]
    assert result["right_length_mm"] == 20
    assert result["left_length_mm"] == 0
    assert result["total_ha_length_mm"] == 20


def test_generate_left_geometry():
    generator = GeometryGenerator(seed=42)
    result = generator.generate("left", left_length=20)

    assert result["valid"]
    assert result["left_length_mm"] == 20
    assert result["right_length_mm"] == 0


def test_generate_both_geometry():
    generator = GeometryGenerator(seed=42)
    result = generator.generate(
        "both",
        left_length=25,
        right_length=25,
    )

    assert result["valid"]
    assert result["left_length_mm"] == 25
    assert result["right_length_mm"] == 25
    assert result["total_ha_length_mm"] == 50


def test_both_sides_cannot_exceed_50_mm():
    generator = GeometryGenerator(seed=42)

    with pytest.raises(ValueError):
        generator.generate(
            "both",
            left_length=30,
            right_length=25,
        )


def test_geometry_respects_forbidden_regions():
    generator = GeometryGenerator(seed=42)
    result = generator.generate("both", 20, 20)

    mask = result["mask"]

    assert np.all(mask[:, :2] == 0)
    assert np.all(mask[:, 78:80] == 0)


def test_connection_point_is_occupied():
    generator = GeometryGenerator(seed=42)
    result = generator.generate("right", right_length=20)

    mask = result["mask"]

    assert mask[13, 31] == 1
    assert mask[13, 32] == 1


def test_seed_reproducibility():
    generator1 = GeometryGenerator(seed=123)
    generator2 = GeometryGenerator(seed=123)

    result1 = generator1.generate("both", 20, 20)
    result2 = generator2.generate("both", 20, 20)

    assert np.array_equal(result1["mask"], result2["mask"])


def test_invalid_geometry_type():
    generator = GeometryGenerator(seed=42)

    with pytest.raises(ValueError):
        generator.generate("invalid")