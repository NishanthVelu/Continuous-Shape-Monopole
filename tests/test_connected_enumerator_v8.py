import itertools
import numpy as np
import src.geometry.connected_enumerator_v8 as v8


class MiniConfig:
    def __init__(self, width=8, height=7, stem_x=4, stem_len=3,
                 left_forbidden=1, bottom_forbidden=1):
        self.grid_width_mm = width
        self.grid_height_mm = height
        self.cell_size_mm = 1
        self.vertical_length_mm = stem_len
        self.antenna_thickness_mm = 1
        self.left_forbidden_width_mm = left_forbidden
        self.bottom_forbidden_height_mm = bottom_forbidden
        self.feed_x_cell = stem_x
        self.width_cells = width
        self.height_cells = height
        self.vertical_start_y = 0
        self.vertical_end_y = stem_len - 1
        self.anchor = (stem_x, stem_len - 1)
    def validate(self):
        return True


def mini_base(config):
    forbidden = np.zeros((config.height_cells, config.width_cells), dtype=bool)
    forbidden[:, :config.left_forbidden_width_mm] = True
    forbidden[:config.bottom_forbidden_height_mm, :] = True
    fixed = np.zeros_like(forbidden, dtype=np.uint8)
    fixed[:config.vertical_length_mm, config.feed_x_cell] = 1
    return {"fixed_mask": fixed, "forbidden_mask": forbidden,
            "available_mask": ~(forbidden | fixed.astype(bool))}


def patch_base(monkeypatch):
    monkeypatch.setattr(v8, "create_base_geometry", mini_base)


def test_budget_and_both_root_choices(monkeypatch):
    patch_base(monkeypatch)
    cfg = MiniConfig()
    rows = list(v8.ResumableConnectedGeometryEnumerator(cfg, 1))
    assert len(rows) == 2
    assert {tuple(np.argwhere(r["extension_mask"])[0][::-1]) for r in rows} == {(3, 2), (5, 2)}
    assert all(r["extension_pixels"] == 1 for r in rows)


def test_small_budget_unique_and_valid(monkeypatch):
    patch_base(monkeypatch)
    cfg = MiniConfig()
    for n in range(1, 5):
        rows = list(v8.ResumableConnectedGeometryEnumerator(cfg, n))
        hashes = [r["geometry_hash"] for r in rows]
        assert len(hashes) == len(set(hashes))
        assert all(r["extension_pixels"] == n for r in rows)
        for row in rows:
            ok, errors, _ = v8.validate_extension(row["extension_mask"], cfg, n)
            assert ok, errors


def test_resume_state(monkeypatch):
    patch_base(monkeypatch)
    cfg = MiniConfig()
    enum = v8.ResumableConnectedGeometryEnumerator(cfg, 3)
    first = next(enum)
    import json
    state = json.loads(json.dumps(enum.state_dict()))
    resumed = v8.ResumableConnectedGeometryEnumerator(cfg, 3, state=state)
    rest_a = [x["geometry_hash"] for x in enum]
    rest_b = [x["geometry_hash"] for x in resumed]
    assert rest_a == rest_b
    assert first["extension_pixels"] == 3


def test_cycle_metric():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1, 1:4] = 1
    mask[3, 1:4] = 1
    mask[1:4, 1] = 1
    mask[1:4, 3] = 1
    m = v8.graph_metrics(mask)
    assert m["cycle_rank"] == 1


def test_reject_diagonal_only_island(monkeypatch):
    patch_base(monkeypatch)
    cfg = MiniConfig()
    ext = np.zeros((cfg.height_cells, cfg.width_cells), dtype=np.uint8)
    ext[2, 3] = 1
    ext[3, 4] = 1
    ok, errors, _ = v8.validate_extension(ext, cfg, 2)
    assert not ok


def test_against_bruteforce_on_small_grid(monkeypatch):
    patch_base(monkeypatch)
    cfg = MiniConfig()
    base = mini_base(cfg)
    avail = [(int(x), int(y)) for y, x in np.argwhere(base["available_mask"])]
    for n in range(1, 5):
        enum_hashes = {r["geometry_hash"] for r in v8.ResumableConnectedGeometryEnumerator(cfg, n)}
        brute_hashes = set()
        for combo in itertools.combinations(avail, n):
            ext = np.zeros_like(base["fixed_mask"], dtype=np.uint8)
            for x, y in combo:
                ext[y, x] = 1
            ok, _, metrics = v8.validate_extension(ext, cfg, n)
            if ok:
                brute_hashes.add(metrics["geometry_hash"])
        assert enum_hashes == brute_hashes, (n, len(enum_hashes), len(brute_hashes),
                                             len(enum_hashes - brute_hashes),
                                             len(brute_hashes - enum_hashes))
