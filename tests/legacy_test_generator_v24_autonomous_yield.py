import numpy as np

from diverse_geometry_generator_full_domain_v24 import (
    ATTACHMENT_MODES, FAMILIES, CenteredFeedGeometryConfig,
    LOCAL_UTILIZATION_MAX, LOCAL_UTILIZATION_MIN,
    _mask_similarity, generate_unique_geometries, make_geometry,
)


def test_all_family_attachment_combinations_preserve_v23_constraints():
    config = CenteredFeedGeometryConfig()
    for family in FAMILIES:
        for mode in ATTACHMENT_MODES:
            record = make_geometry(family, mode, seed=20261201, config=config)
            assert LOCAL_UTILIZATION_MIN <= record["area_utilization"] <= LOCAL_UTILIZATION_MAX
            assert record["components"] == 1
            assert record["complete_horizontal_span_mm"] <= 50
            assert record["total_grid_utilization"] <= 0.70
            assert record["morphology_mask"].shape == (20, 80)
            assert record["morphology_window_mask"].shape == (20, 50)


def test_near_duplicate_metric_uses_pre_expansion_morphology():
    a = np.zeros((20, 50), dtype=np.uint8)
    b = np.zeros((20, 50), dtype=np.uint8)
    a[5:7, 5:35] = 1
    b[5:7, 5:34] = 1
    assert _mask_similarity(a, b) > 0.95


def test_autonomous_search_reaches_minimum_without_fixed_2000_target():
    result = generate_unique_geometries(
        minimum_count=1500, seed=20261201, max_attempts=5000,
        config=CenteredFeedGeometryConfig(),
    )
    assert result["status"] == "MINIMUM_REACHED"
    assert result["generated_count"] >= 1500
    assert result["generated_count"] == len(result["records"])
    assert len({r["geometry_hash"] for r in result["records"]}) == result["generated_count"]
    assert set(result["family_counts"]) == set(FAMILIES)
    assert set(result["attachment_counts"]) == set(ATTACHMENT_MODES)
    assert sum(result["family_counts"].values()) == result["generated_count"]
    assert sum(result["attachment_counts"].values()) == result["generated_count"]
