import numpy as np
from diverse_geometry_generator_full_domain_v22 import (
    FAMILIES, ATTACHMENT_MODES, CenteredFeedGeometryConfig, make_geometry,
    generate_unique_geometries, MAX_TOTAL_GRID_OCCUPANCY, _mask_similarity
)
from src.geometry.grid import create_base_geometry

def test_all_family_attachment_combinations_valid():
    cfg = CenteredFeedGeometryConfig()
    base = create_base_geometry(cfg)
    forbidden = base["forbidden_mask"].astype(bool)
    fixed = base["fixed_mask"].astype(bool)
    for fi, family in enumerate(FAMILIES):
        for mi, mode in enumerate(ATTACHMENT_MODES):
            r = make_geometry(family, mode, seed=20261201 + fi*37 + mi*101, config=cfg)
            ext = r["extension_mask"].astype(bool)
            assert r["components"] == 1
            assert not np.any(ext & forbidden)
            assert not np.any(ext & fixed)
            assert r["complete_horizontal_span_mm"] <= 50
            assert r["total_grid_utilization"] <= MAX_TOTAL_GRID_OCCUPANCY
            assert r["total_conductor_area_mm2"] == int(r["full_mask"].sum())
            assert r["stem_contact_count"] == (2 if mode == "both_sides" else 1)

def test_multiple_seeds_create_structural_variation():
    for family in FAMILIES:
        a = make_geometry(family, "both_sides", seed=101)
        b = make_geometry(family, "both_sides", seed=202)
        assert a["geometry_hash"] != b["geometry_hash"]
        assert _mask_similarity(a["extension_mask"], b["extension_mask"]) < 0.98

def test_unique_generation_balances_families_and_rejects_near_duplicates():
    r = generate_unique_geometries(18, seed=77, max_attempts=12000, max_similarity=0.72)
    assert r["generated_count"] == 18
    masks = [x["extension_mask"] for x in r["records"]]
    for i in range(len(masks)):
        for j in range(i):
            assert _mask_similarity(masks[i], masks[j]) <= 0.72
    counts = r["family_counts"]
    assert max(counts.values()) - min(counts.values()) <= 2
