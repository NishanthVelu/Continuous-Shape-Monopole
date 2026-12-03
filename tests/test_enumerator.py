import pytest

from config.geometry_config import GeometryConfig
from src.geometry.enumerator import iter_geometries

def test_left_and_right_movements_are_generated():

    config = GeometryConfig()

    results = list(
        iter_geometries(
            config,
            horizontal_length_mm=4,
            max_vertical_steps=0,
        )
    )

    anchor_x, _ = config.anchor

    end_positions = {
        geometry["path"][-1][0]
        for geometry in results
    }

    assert any(x < anchor_x for x in end_positions)
    assert any(x > anchor_x for x in end_positions)


def test_bump_geometry_is_generated():

    config = GeometryConfig()

    results = iter_geometries(
        config,
        horizontal_length_mm=4,
        max_vertical_steps=2,
    )

    bump_found = False

    for geometry in results:

        path = geometry["path"]

        vertical_directions = [
            path[i + 1][1] - path[i][1]
            for i in range(len(path) - 1)
            if path[i + 1][1] != path[i][1]
        ]

        if (
            1 in vertical_directions
            and -1 in vertical_directions
        ):
            bump_found = True
            break

    assert bump_found, "No upward/downward bump geometry was generated."


def test_generated_paths_have_no_duplicate_cells():

    config = GeometryConfig()

    for geometry in iter_geometries(
        config,
        horizontal_length_mm=4,
        max_results=100,
        max_vertical_steps=3,
    ):

        path = geometry["path"]

        assert len(path) == len(set(path))


def test_horizontal_length_includes_both_directions():

    config = GeometryConfig()

    for geometry in iter_geometries(
        config,
        horizontal_length_mm=5,
        max_results=100,
        max_vertical_steps=3,
    ):

        path = geometry["path"]

        horizontal_steps = sum(
            abs(path[i + 1][0] - path[i][0])
            for i in range(len(path) - 1)
        )

        assert horizontal_steps == 5


def test_vertical_budget_is_respected():

    config = GeometryConfig()

    for geometry in iter_geometries(
        config,
        horizontal_length_mm=4,
        max_results=100,
        max_vertical_steps=3,
    ):

        assert geometry["vertical_steps"] <= 3


def test_exact_vertical_steps_returns_only_requested_layer():
    config = GeometryConfig()

    results = list(
        iter_geometries(
            config,
            horizontal_length_mm=4,
            max_vertical_steps=3,
            exact_vertical_steps=2,
        )
    )

    assert len(results) > 0

    for geometry in results:
        assert geometry["vertical_steps"] == 2


def test_exact_vertical_steps_rejects_negative_value():
    config = GeometryConfig()

    with pytest.raises(ValueError):
        list(
            iter_geometries(
                config,
                horizontal_length_mm=4,
                max_vertical_steps=3,
                exact_vertical_steps=-1,
            )
        )


def test_exact_vertical_steps_rejects_value_above_limit():
    config = GeometryConfig()

    with pytest.raises(ValueError):
        list(
            iter_geometries(
                config,
                horizontal_length_mm=4,
                max_vertical_steps=3,
                exact_vertical_steps=4,
            )
        )
