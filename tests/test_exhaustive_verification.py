import pytest
from config.geometry_config import GeometryConfig
from src.geometry.enumerator import iter_geometries

DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))


class SmallGridGeometryConfig(GeometryConfig):
    """Test-only geometry config; production GeometryConfig stays locked."""

    def validate(self):
        fields = (
            self.grid_width_mm, self.grid_height_mm, self.cell_size_mm,
            self.vertical_length_mm, self.antenna_thickness_mm,
            self.left_forbidden_width_mm, self.bottom_forbidden_height_mm,
            self.feed_x_cell,
        )
        if any(not isinstance(v, int) or isinstance(v, bool) for v in fields):
            raise ValueError("All test geometry dimensions must be integers.")
        if self.cell_size_mm <= 0 or self.grid_width_mm <= 0 or self.grid_height_mm <= 0:
            raise ValueError("Test grid dimensions and cell size must be positive.")
        if self.grid_width_mm % self.cell_size_mm or self.grid_height_mm % self.cell_size_mm:
            raise ValueError("Test grid dimensions must align with cell size.")
        if self.vertical_length_mm <= 0 or self.vertical_length_mm % self.cell_size_mm:
            raise ValueError("Test antenna length must be positive and grid-aligned.")
        if self.antenna_thickness_mm != self.cell_size_mm:
            raise ValueError("Test antenna thickness must equal one cell.")
        if self.left_forbidden_width_mm <= 0 or self.bottom_forbidden_height_mm <= 0:
            raise ValueError("Test forbidden-region dimensions must be positive.")
        if self.left_forbidden_width_mm % self.cell_size_mm or self.bottom_forbidden_height_mm % self.cell_size_mm:
            raise ValueError("Test forbidden-region dimensions must align with cell size.")
        if not self.left_forbidden_width_cells <= self.feed_x_cell < self.width_cells:
            raise ValueError("Test feed column is outside the allowed grid.")
        if self.vertical_end_y >= self.height_cells:
            raise ValueError("Test fixed antenna exceeds grid height.")
        if self.left_forbidden_width_cells >= self.width_cells or self.bottom_forbidden_height_cells >= self.height_cells:
            raise ValueError("Test forbidden region consumes the grid.")
        return True


def make_small_config(feed_x_cell=4):
    return SmallGridGeometryConfig(
        grid_width_mm=8, grid_height_mm=7, cell_size_mm=1,
        vertical_length_mm=2, antenna_thickness_mm=1,
        left_forbidden_width_mm=1, bottom_forbidden_height_mm=1,
        feed_x_cell=feed_x_cell,
    )


def reference_enumerator(config, horizontal_steps, max_vertical_steps):
    """Independent recursive reference implementation."""
    width, height = config.width_cells, config.height_cells
    anchor = config.anchor
    forbidden = {
        (x, y) for y in range(height) for x in range(width)
        if x < config.left_forbidden_width_cells or y < config.bottom_forbidden_height_cells
    }
    fixed = {
        (config.feed_x_cell, y)
        for y in range(config.vertical_start_y, config.vertical_end_y + 1)
    }
    occupied, path, results = set(fixed), [anchor], set()

    def search(h_steps, v_steps):
        if h_steps == horizontal_steps:
            results.add(tuple(path))
        for dx, dy in DIRECTIONS:
            # First extension cell must move horizontally; vertical moves follow the bend.
            if len(path) == 1 and dy != 0:
                continue
            nh = h_steps + (1 if dx else 0)
            nv = v_steps + (1 if dy else 0)
            if nh > horizontal_steps or nv > max_vertical_steps:
                continue
            x, y = path[-1]
            nx, ny = x + dx, y + dy
            candidate = (nx, ny)
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if candidate in forbidden or candidate in occupied:
                continue
            touching = [
                (nx + ddx, ny + ddy) for ddx, ddy in DIRECTIONS
                if (nx + ddx, ny + ddy) in occupied
            ]
            if touching != [path[-1]]:
                continue
            path.append(candidate)
            occupied.add(candidate)
            search(nh, nv)
            occupied.remove(candidate)
            path.pop()

    search(0, 0)
    return results


@pytest.mark.parametrize("horizontal_steps,max_vertical_steps", [
    (1, 0), (1, 1), (1, 2), (1, 3),
    (2, 0), (2, 1), (2, 2), (2, 3),
    (3, 0), (3, 1), (3, 2), (3, 3),
    (4, 0), (4, 2), (4, 4),
])
def test_enumerator_matches_independent_reference(horizontal_steps, max_vertical_steps):
    config = make_small_config()
    results = list(iter_geometries(
        config, horizontal_length_mm=horizontal_steps,
        max_results=None, max_vertical_steps=max_vertical_steps,
    ))
    paths = [tuple(result["path"]) for result in results]
    actual, expected = set(paths), reference_enumerator(config, horizontal_steps, max_vertical_steps)
    assert len(paths) == len(actual), "Enumerator generated duplicate paths."
    assert not (expected - actual), f"Missing paths: {list(expected - actual)[:5]}"
    assert not (actual - expected), f"Unexpected paths: {list(actual - expected)[:5]}"


def test_generated_masks_match_their_paths():
    import numpy as np
    config = make_small_config()
    results = list(iter_geometries(config, 2, max_results=None, max_vertical_steps=2))
    for result in results:
        reconstructed = np.zeros_like(result["mask"])
        for y in range(config.vertical_start_y, config.vertical_end_y + 1):
            reconstructed[y, config.feed_x_cell] = 1
        for x, y in result["path"][1:]:
            reconstructed[y, x] = 1
        assert np.array_equal(reconstructed, result["mask"]), result["path"]


def test_search_limit_does_not_change_geometry_validity():
    config = make_small_config()
    results = list(iter_geometries(config, 2, max_results=20, max_vertical_steps=2))
    assert len(results) <= 20
    for result in results:
        assert result["horizontal_steps"] == 2
        assert result["vertical_steps"] <= 2


def assert_paths_respect_grid(config, results):
    for result in results:
        for x, y in result["path"]:
            assert 0 <= x < config.width_cells
            assert 0 <= y < config.height_cells
            assert x >= config.left_forbidden_width_cells
            assert y >= config.bottom_forbidden_height_cells


def test_leftmost_allowed_column_is_reachable():
    config = make_small_config()
    results = list(iter_geometries(config, 3, max_results=None, max_vertical_steps=0))
    assert_paths_respect_grid(config, results)
    assert any(r["path"][-1][0] == config.left_forbidden_width_cells for r in results)


def test_rightmost_grid_column_is_reachable():
    config = make_small_config(feed_x_cell=6)
    results = list(iter_geometries(config, 1, max_results=None, max_vertical_steps=0))
    assert_paths_respect_grid(config, results)
    assert any(r["path"][-1][0] == config.width_cells - 1 for r in results)


def test_topmost_grid_row_is_reachable():
    config = make_small_config()
    # Anchor y=1 to top row y=6 requires five upward moves.
    results = list(iter_geometries(config, 1, max_results=None, max_vertical_steps=5))
    assert_paths_respect_grid(config, results)
    assert any(r["path"][-1][1] == config.height_cells - 1 for r in results)


def test_bottommost_allowed_row_is_reachable():
    config = make_small_config()
    results = list(iter_geometries(config, 2, max_results=None, max_vertical_steps=1))
    assert_paths_respect_grid(config, results)
    assert any(r["path"][-1][1] == config.bottom_forbidden_height_cells for r in results)
