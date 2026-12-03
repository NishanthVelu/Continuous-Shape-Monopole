import numpy as np
import pytest
from diverse_geometry_generator_full_domain_v23 import (
    FAMILIES, ATTACHMENT_MODES, LOCAL_UTILIZATION_MIN, LOCAL_UTILIZATION_MAX,
    make_geometry, CenteredFeedGeometryConfig,
)
from src.geometry.grid import create_base_geometry

@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mode", ATTACHMENT_MODES)
def test_all_families_modes_obey_local_utilization(family, mode):
    record = make_geometry(family, mode, seed=2026)
    assert LOCAL_UTILIZATION_MIN <= record["area_utilization"] <= LOCAL_UTILIZATION_MAX
    assert record["area_denominator_mm2"] == 890
    assert record["design_window_width_mm"] == 50
    assert record["complete_horizontal_span_mm"] <= 50
    assert record["components"] == 1
    assert record["total_grid_utilization"] <= 0.70
    assert not np.any(record["extension_mask"].astype(bool) & create_base_geometry(CenteredFeedGeometryConfig())["forbidden_mask"])


def test_denominator_excludes_forbidden_and_fixed_cells():
    record = make_geometry("wide_meander", "both_sides", seed=17)
    assert record["area_denominator_mm2"] == int(
        create_base_geometry(CenteredFeedGeometryConfig())["available_mask"][:,
        record["design_window_x0_mm"]:record["design_window_x1_mm"]].sum()
    )
