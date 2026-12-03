from config.geometry_config import GeometryConfig
from src.geometry.grid import create_base_geometry
from src.geometry.validator import validate_geometry


def valid_horizontal_first_path(config):
    # Anchor (10, 11) -> right (11, 11) -> up (11, 12).
    return [config.anchor, (11, 11), (11, 12)]


def mask_for_path(base, path):
    mask = base["fixed_mask"].copy()
    for x, y in path[1:]:
        mask[y, x] = 1
    return mask


def test_valid_generated_geometry():
    config = GeometryConfig()
    base = create_base_geometry(config)
    path = valid_horizontal_first_path(config)
    report = validate_geometry(
        mask_for_path(base, path), config,
        expected_horizontal_length_mm=1, path=path,
    )
    assert report["valid"], report["errors"]
    assert report["connected"]
    assert report["unbranched"]
    assert report["horizontal_steps"] == 1


def test_forbidden_overlap_is_rejected():
    config = GeometryConfig()
    mask = create_base_geometry(config)["fixed_mask"].copy()
    mask[10, 0] = 1
    report = validate_geometry(mask, config)
    assert not report["valid"]
    assert any("forbidden" in error.lower() for error in report["errors"])


def test_extra_mask_pixel_not_present_in_path_is_rejected():
    config = GeometryConfig()
    base = create_base_geometry(config)
    path = valid_horizontal_first_path(config)
    mask = mask_for_path(base, path)
    mask[11, 12] = 1
    report = validate_geometry(mask, config, expected_horizontal_length_mm=1, path=path)
    assert not report["valid"]
    assert any("does not match" in error.lower() for error in report["errors"])


def test_path_pixel_missing_from_mask_is_rejected():
    config = GeometryConfig()
    base = create_base_geometry(config)
    path = valid_horizontal_first_path(config)
    mask = mask_for_path(base, path)
    mask[11, 11] = 0
    report = validate_geometry(mask, config, expected_horizontal_length_mm=1, path=path)
    assert not report["valid"]
    assert any("does not match" in error.lower() for error in report["errors"])


def test_path_cannot_reenter_fixed_vertical_antenna():
    config = GeometryConfig()
    base = create_base_geometry(config)
    mask = base["fixed_mask"].copy()
    # (10, 10) is an occupied cell of the fixed radiator.
    path = [config.anchor, (10, 10)]
    report = validate_geometry(mask, config, expected_horizontal_length_mm=0, path=path)
    assert not report["valid"]
    assert any("overlaps the fixed vertical antenna" in error.lower() for error in report["errors"])
