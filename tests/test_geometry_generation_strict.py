import numpy as np
import pytest

from config.geometry_config import CONFIG
from src.geometry_generator.generator import GeometryGenerator
from src.geometry_generator.validator import validate_geometry


def _strict_validate(result):
    return validate_geometry(
        result["mask"],
        CONFIG,
        left_path=result["left_path"],
        right_path=result["right_path"],
        expected_left_length=result["left_length_mm"],
        expected_right_length=result["right_length_mm"],
        geometry_type=result["geometry_type"],
    )


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        ("right", {"right_length": 20}),
        ("left", {"left_length": 20}),
        ("both", {"left_length": 25, "right_length": 25}),
    ],
)
def test_generate_exact_requested_lengths(kind, kwargs):
    result = GeometryGenerator(seed=42).generate(kind, **kwargs)
    assert result["valid"] is True
    assert len(result["left_path"]) == result["left_length_mm"]
    assert len(result["right_path"]) == result["right_length_mm"]
    assert _strict_validate(result) == (True, [])


def test_both_sides_cannot_exceed_50_mm():
    with pytest.raises(ValueError):
        GeometryGenerator(seed=42).generate("both", 30, 25)


def test_forbidden_regions_are_empty():
    result = GeometryGenerator(seed=42).generate("both", 20, 20)
    mask = result["mask"]
    assert np.all(mask[:, :2] == 0)
    assert np.all(mask[:, 78:80] == 0)


def test_va_is_exact_and_no_extra_metal_in_va_column():
    result = GeometryGenerator(seed=42).generate("right", right_length=20)
    mask = result["mask"]
    assert np.all(mask[8:20, 31] == 1)
    assert np.count_nonzero(mask[:, 31]) == 12


def test_root_is_adjacent_to_va():
    result = GeometryGenerator(seed=42).generate("right", right_length=20)
    assert result["mask"][13, 31] == 1
    assert result["mask"][13, 32] == 1
    assert result["right_path"][0] == (32, 13)


def test_actual_ha_column_thickness_never_exceeds_four():
    result = GeometryGenerator(seed=7).generate("both", 20, 20)
    mask = result["mask"]
    for x in range(CONFIG.width_cells):
        if x == CONFIG.vertical_x:
            continue
        assert np.count_nonzero(mask[:, x]) <= 4


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("length", [1, 2, 20, 50])
def test_boundary_lengths(side, length):
    kwargs = {"left_length": length} if side == "left" else {"right_length": length}
    result = GeometryGenerator(seed=123).generate(side, **kwargs)
    path = result["left_path"] if side == "left" else result["right_path"]
    assert len(path) == length


def test_both_side_max_total_length():
    result = GeometryGenerator(seed=99).generate("both", 25, 25)
    assert result["total_ha_length_mm"] == 50


def test_path_is_simple_and_orthogonal():
    result = GeometryGenerator(seed=11).generate("both", 20, 20)
    for key in ("left_path", "right_path"):
        path = result[key]
        assert len(path) == len(set(path))
        assert all(
            abs(x1 - x2) + abs(y1 - y2) == 1
            for (x1, y1), (x2, y2) in zip(path, path[1:])
        )


def test_seed_reproducibility():
    a = GeometryGenerator(seed=123).generate("both", 20, 20)
    b = GeometryGenerator(seed=123).generate("both", 20, 20)
    assert np.array_equal(a["mask"], b["mask"])
    assert a["left_path"] == b["left_path"]
    assert a["right_path"] == b["right_path"]


def test_invalid_type_rejected():
    with pytest.raises(ValueError):
        GeometryGenerator(seed=1).generate("invalid")


def test_non_integer_length_rejected():
    with pytest.raises(ValueError):
        GeometryGenerator(seed=1).generate("right", right_length=3.5)
