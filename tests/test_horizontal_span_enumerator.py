import itertools
import json
import numpy as np
import pytest

import src.geometry.horizontal_span_enumerator as hs
import src.geometry.connected_enumerator_v8 as v8


class MiniConfig:
    def __init__(self, width=7, height=5, stem_x=3, stem_len=2,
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


@pytest.fixture
def patch_bases(monkeypatch):
    monkeypatch.setattr(hs, "create_base_geometry", mini_base)
    monkeypatch.setattr(v8, "create_base_geometry", mini_base)


def brute_backbone(config, exact_width):
    base = mini_base(config)
    avail = [(int(x), int(y)) for y, x in np.argwhere(base["available_mask"])
             if int(x) != config.feed_x_cell]
    ax, ay = config.anchor
    spines = []
    for dx in (-1, 1):
        spine = tuple((ax + dx * i, ay) for i in range(1, exact_width + 1))
        if all(0 <= x < config.width_cells and 0 <= y < config.height_cells
               and base["available_mask"][y, x] for x, y in spine):
            spines.append(set(spine))
    hashes = set()
    for spine in spines:
        optional = [p for p in avail if p not in spine]
        for n in range(len(optional) + 1):
            for combo in itertools.combinations(optional, n):
                cells = spine | set(combo)
                xs = [x for x, _ in cells]
                if max(xs) - min(xs) + 1 != exact_width:
                    continue
                # Extension itself must be 4-neighbour connected to its backbone.
                seen = {next(iter(spine))}
                todo = list(seen)
                while todo:
                    x0, y0 = todo.pop()
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        q = (x0 + dx, y0 + dy)
                        if q in cells and q not in seen:
                            seen.add(q); todo.append(q)
                if seen != cells:
                    continue
                ext = np.zeros_like(base["fixed_mask"], dtype=np.uint8)
                for x, y in cells:
                    ext[y, x] = 1
                ok, _, metrics = v8.validate_extension(ext, config, len(cells))
                if ok:
                    hashes.add(metrics["geometry_hash"])
    return hashes


def test_exact_backbone_enumeration_matches_bruteforce(patch_bases):
    cfg = MiniConfig()
    for width in (1, 2, 3):
        rows = list(hs.ResumableHorizontalSpanEnumerator(cfg, width))
        hashes = [r["geometry_hash"] for r in rows]
        assert len(hashes) == len(set(hashes))
        assert set(hashes) == brute_backbone(cfg, width)
        assert all(r["horizontal_width_cells"] == width for r in rows)
        assert all(r["backbone_width_cells"] == width for r in rows)
        assert all(all(x != cfg.feed_x_cell for x, _ in r["extension_cells"]) for r in rows)


def test_emits_horizontal_backbone_and_vertical_branch_supersets(patch_bases):
    rows = list(hs.ResumableHorizontalSpanEnumerator(MiniConfig(), 3))
    sizes = {r["extension_pixels"] for r in rows}
    assert 3 in sizes  # straight horizontal backbone itself
    assert any(size > 3 for size in sizes)  # extra vertical/branch cells
    assert all(r["horizontal_width_cells"] == 3 for r in rows)


def test_backbone_is_contiguous_and_on_anchor_row(patch_bases):
    cfg = MiniConfig()
    rows = list(hs.ResumableHorizontalSpanEnumerator(cfg, 3))
    for row in rows:
        cells = set(row["extension_cells"])
        ax, ay = cfg.anchor
        side = row["backbone_side"]
        dx = -1 if side == "left" else 1
        required = {(ax + dx * i, ay) for i in range(1, 4)}
        assert required.issubset(cells)


def test_checkpoint_resume_matches_uninterrupted(patch_bases):
    cfg = MiniConfig()
    enum = hs.ResumableHorizontalSpanEnumerator(cfg, 3)
    first = [next(enum)["geometry_hash"] for _ in range(5)]
    state = json.loads(json.dumps(enum.state_dict()))
    resumed = hs.ResumableHorizontalSpanEnumerator(cfg, 3, state=state)
    rest_a = [r["geometry_hash"] for r in enum]
    rest_b = [r["geometry_hash"] for r in resumed]
    assert rest_a == rest_b
    assert len(first + rest_a) == len(set(first + rest_a))


def test_rejects_invalid_width(patch_bases):
    with pytest.raises(ValueError):
        hs.ResumableHorizontalSpanEnumerator(MiniConfig(), 0)
