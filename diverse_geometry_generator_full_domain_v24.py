from __future__ import annotations

import hashlib
import random
import secrets
from collections import deque
import numpy as np

from config.geometry_config import GeometryConfig
from dataclasses import dataclass
from src.geometry.grid import create_base_geometry
# V19 is self-contained: do not depend on the legacy V5 generator module.
ATTACHMENT_MODES = ("left_only", "right_only", "both_sides")
_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_JOINING_POINT_MM = (11.0, 12.0)

def _joining_cells(config: GeometryConfig) -> dict[str, tuple[int, int]]:
    cell = float(config.cell_size_mm)
    x_left = config.feed_x_cell * cell
    x_right = (config.feed_x_cell + 1) * cell
    y_mm = _JOINING_POINT_MM[1]
    if abs(y_mm / cell - round(y_mm / cell)) > 1e-9:
        raise ValueError("Joining height y=12 mm must align with a cell boundary.")
    y_cell = int(round(y_mm / cell)) - 1
    left = (int(round(x_left / cell)) - 1, y_cell)
    right = (int(round(x_right / cell)), y_cell)
    return {"left_only": left, "right_only": right, "both_sides": left}

def _allowed_cells(config: GeometryConfig):
    base = create_base_geometry(config)
    available = base["available_mask"].astype(bool)
    fixed = base["fixed_mask"].astype(bool)
    joins = _joining_cells(config)
    left_cell, right_cell = joins["left_only"], joins["right_only"]
    allowed = {(int(x), int(y)) for y, x in np.argwhere(available)}
    fixed_cells = {(int(x), int(y)) for y, x in np.argwhere(fixed)}
    stem_neighbours = {
        (x + dx, y + dy)
        for x, y in fixed_cells
        for dx, dy in _DIRS
        if (x + dx, y + dy) not in fixed_cells
    }
    stem_neighbours.difference_update({left_cell, right_cell})
    allowed.difference_update(stem_neighbours)
    for cell_xy in (left_cell, right_cell):
        if cell_xy not in allowed:
            raise ValueError(f"Required side joining cell {cell_xy} is unavailable.")
    return allowed, {"left_only": {left_cell}, "right_only": {right_cell},
                     "both_sides": {left_cell, right_cell}}

GENERATOR_VERSION = 24
FAMILIES = (
    "wide_meander",
    "double_meander",
    "branched_patch",
    "rectangular_loop_array",
    "slotted_serpentine",
    "step_meander",
    "loop_meander_hybrid",
    "interlaced_meander",
    "multi_loop_branched",
)
AREA_DENOMINATOR_MM2 = 1394
OPERATING_FREQUENCY_MHZ = 600.0
C_MM_PER_US = 299792.458
LAMBDA12_MM = C_MM_PER_US / OPERATING_FREQUENCY_MHZ / 12.0
LAMBDA12_ENFORCED = False
MAX_COMPLETE_HORIZONTAL_SPAN_MM = 50.0
FIXED_FEED_X_MM = 30.0
TOTAL_GRID_AREA_MM2 = 80 * 20
MAX_TOTAL_GRID_OCCUPANCY = 0.70
LOCAL_UTILIZATION_MIN = 0.60
LOCAL_UTILIZATION_MAX = 0.76


@dataclass
class CenteredFeedGeometryConfig(GeometryConfig):
    """V18 geometry configuration: fixed 12 mm stem at x=30 mm."""
    feed_x_cell: int = 30

    def validate(self):
        if (self.grid_width_mm, self.grid_height_mm, self.cell_size_mm) != (80, 20, 1):
            raise ValueError("V18 requires an 80 x 20 mm grid with 1 mm cells.")
        if self.vertical_length_mm != 12 or self.antenna_thickness_mm != 1:
            raise ValueError("V18 requires a 12 mm, 1 mm-wide fixed stem.")
        if self.feed_x_cell != 30:
            raise ValueError("V18 fixed stem must be at x=30 mm.")
        if self.left_forbidden_width_mm != 2 or self.bottom_forbidden_height_mm != 2:
            raise ValueError("V18 retains the 2 mm left and bottom forbidden strips.")
        if self.vertical_start_y != 0 or self.vertical_end_y != 11:
            raise ValueError("V18 fixed stem must occupy y=0..11.")
        return True

def _orthogonal_points(points):
    out = []
    for a, b in zip(points[:-1], points[1:]):
        x, y = a
        if not out:
            out.append((x, y))
        if x != b[0] and y != b[1]:
            raise ValueError(f"Non-orthogonal segment: {a} -> {b}")
        while (x, y) != b:
            if x != b[0]:
                x += 1 if b[0] > x else -1
            else:
                y += 1 if b[1] > y else -1
            out.append((x, y))
    if len(points) == 1:
        out = [tuple(points[0])]
    return out

def _draw_path(mask, points, allowed, width=2):
    """Rasterize an orthogonal path with width measured perpendicular to its run."""
    h, w = mask.shape
    cells = _orthogonal_points(points)
    if len(cells) == 1:
        cells = [cells[0]]
    for i, (x, y) in enumerate(cells):
        if i < len(cells) - 1:
            nx, ny = cells[i + 1]
        elif i > 0:
            px, py = cells[i - 1]
            nx, ny = x + (x - px), y + (y - py)
        else:
            nx, ny = x + 1, y
        horizontal = (ny == y)
        offsets = list(range(-(width // 2), width - (width // 2)))
        for off in offsets:
            xx, yy = (x, y + off) if horizontal else (x + off, y)
            if 0 <= xx < w and 0 <= yy < h and (xx, yy) in allowed:
                mask[yy, xx] = 1

def _family_paths(family, seed):
    """Parameterized structural grammars for nine antenna-oriented families.

    Each seed changes topology (turn/loop/bridge/branch counts and placement),
    not merely a global translation. Paths remain orthogonal so the existing
    width-aware rasterizer produces clear, manufacturable cell masks.
    """
    rng = random.Random(seed)
    y0 = rng.choice([9, 10, 11, 12])
    top_levels = [rng.choice([14, 15, 16, 17, 18]) for _ in range(6)]
    low_levels = [rng.choice([3, 4, 5, 6, 7]) for _ in range(6)]
    widths = [rng.choice([2, 2, 3]) for _ in range(6)]
    paths = []
    xs = [14, 20, 26, 32, 38, 44, 50, 56, 60]

    def add(points, width=None):
        paths.append((points, width if width is not None else rng.choice([2, 2, 3])))

    if family == "wide_meander":
        turns = rng.randint(3, 5)
        xx = np.linspace(14, 60, turns + 1).round().astype(int).tolist()
        high, low = rng.choice([15, 16, 17, 18]), rng.choice([3, 4, 5, 6])
        pts = [(xx[0], y0)]
        for i, x in enumerate(xx):
            level = high if i % 2 == 0 else low
            pts.extend([(x, level), (min(60, x + 2), level)])
            if i < len(xx)-1:
                pts.append((xx[i+1], level))
        pts.append((60, y0 + rng.choice([-2, 0, 2])))
        add(pts, rng.choice([2, 3]))
        if rng.random() < .65:
            # Secondary return rail creates a distinct slot/loop topology.
            rail_y = rng.choice([7, 8, 13, 14])
            add([(xx[0]+2, rail_y), (xx[0]+2, y0), (xx[2], y0),
                 (xx[2], rail_y), (xx[-2], rail_y), (xx[-2], y0),
                 (xx[-1]-1, y0)], 2)

    elif family == "double_meander":
        turns = rng.randint(3, 5)
        xx = np.linspace(15, 59, turns + 1).round().astype(int).tolist()
        upper = rng.choice([14, 15, 16, 17])
        lower = rng.choice([5, 6, 7, 8])
        p1, p2 = [(xx[0], upper)], [(xx[0]+2, lower)]
        for i, x in enumerate(xx):
            p1.extend([(x, upper if i % 2 == 0 else y0),
                       (x+2, upper if i % 2 == 0 else y0)])
            p2.extend([(x, lower if i % 2 == 0 else y0-2),
                       (x+2, lower if i % 2 == 0 else y0-2)])
        add(p1, 2); add(p2, 2)
        # Two or three deliberate bridges; their positions vary per seed.
        for bx in sorted(rng.sample(xx[1:-1], k=min(rng.choice([2, 3]), len(xx)-2))):
            add([(bx, lower), (bx, upper)], 2)

    elif family == "branched_patch":
        # Backbone can be flat, stepped or gently stepped in alternating zones.
        levels = [y0 + rng.choice([-2, -1, 0, 1, 2]) for _ in range(6)]
        nodes = [(14 + i*9, levels[i]) for i in range(6)]
        add(nodes, rng.choice([3, 4]))
        branch_count = rng.randint(4, 7)
        branch_xs = sorted(rng.sample(range(17, 59), branch_count))
        for i, bx in enumerate(branch_xs):
            near = min(nodes, key=lambda p: abs(p[0]-bx))
            by = near[1]
            end_y = rng.choice([4, 5, 6, 15, 16, 17, 18])
            if abs(end_y-by) < 4:
                end_y = 17 if by < 11 else 4
            end_x = max(14, min(60, bx + rng.choice([-3, -2, 2, 3])))
            add([(bx, by), (bx, end_y), (end_x, end_y)], rng.choice([2, 3]))

    elif family == "rectangular_loop_array":
        nloops = rng.randint(2, 4)
        centers = np.linspace(19, 55, nloops).round().astype(int).tolist()
        base_y = rng.choice([9, 10, 11, 12])
        add([(14, base_y), (60, base_y)], 2)
        for i, cx in enumerate(centers):
            halfw = rng.randint(3, 6)
            ylo, yhi = rng.choice([4, 5, 6]), rng.choice([15, 16, 17, 18])
            left, right = max(14, cx-halfw), min(60, cx+halfw)
            # Each loop attaches to the common rail at a distinct position.
            add([(left, base_y), (left, yhi), (right, yhi),
                 (right, ylo), (left, ylo), (left, base_y)], 2)
            if rng.random() < .5:
                add([(right, base_y), (right, yhi if i % 2 else ylo)], 2)

    elif family == "slotted_serpentine":
        upper, lower = rng.choice([15, 16, 17]), rng.choice([4, 5, 6])
        add([(14, lower), (14, upper), (22, upper), (22, y0),
             (31, y0), (31, upper), (40, upper), (40, y0-1),
             (49, y0-1), (49, upper), (60, upper)], 3)
        add([(14, lower), (22, lower), (22, y0-2), (31, y0-2),
             (31, lower), (40, lower), (40, y0-2), (49, y0-2),
             (49, lower), (60, lower)], 2)
        # Selective bridges create multiple slots rather than a filled patch.
        for bx in sorted(rng.sample([18, 27, 36, 45, 54], 2)):
            add([(bx, lower), (bx, upper)], 2)

    elif family == "step_meander":
        nsteps = rng.randint(4, 7)
        xx = np.linspace(14, 60, nsteps+1).round().astype(int).tolist()
        levels = [rng.choice([4, 6, 8, 10, 12, 14, 16, 18]) for _ in xx]
        pts = [(xx[0], levels[0])]
        for i in range(1, len(xx)):
            pts.extend([(xx[i], levels[i-1]), (xx[i], levels[i])])
        add(pts, rng.choice([2, 3]))
        if rng.random() < .7:
            offset = rng.choice([-3, 3])
            rail = [(x, max(3, min(18, y+offset))) for x, y in pts[::2]]
            if len(rail) > 2:
                add(rail, 2)
                bx = rail[len(rail)//2]
                add([(bx[0], bx[1]), (bx[0], y0)], 2)

    elif family == "loop_meander_hybrid":
        nloops = rng.randint(2, 3)
        centers = np.linspace(20, 52, nloops).round().astype(int).tolist()
        rail_y = rng.choice([9, 10, 11, 12])
        pts = [(14, rail_y)]
        for cx in centers:
            halfw = rng.randint(3, 5)
            hi, lo = rng.choice([15, 16, 17]), rng.choice([4, 5, 6])
            pts.extend([(cx-halfw, rail_y), (cx-halfw, hi),
                        (cx+halfw, hi), (cx+halfw, lo),
                        (cx-halfw, lo), (cx-halfw, rail_y)])
        pts.append((60, rail_y))
        add(pts, 2)
        for cx in rng.sample(centers, k=min(2, len(centers))):
            ey = rng.choice([3, 18])
            add([(cx, ey), (cx, rail_y)], 2)

    elif family == "interlaced_meander":
        n = rng.randint(4, 6)
        xx = np.linspace(14, 60, n+1).round().astype(int).tolist()
        top, bottom = rng.choice([15, 16, 17]), rng.choice([4, 5, 6])
        ptop, pbot = [(xx[0], top)], [(xx[0], bottom)]
        for i, x in enumerate(xx):
            ptop.extend([(x, top if i % 2 == 0 else y0+1),
                         (min(60, x+2), top if i % 2 == 0 else y0+1)])
            pbot.extend([(x, bottom if i % 2 == 0 else y0-1),
                         (min(60, x+2), bottom if i % 2 == 0 else y0-1)])
        add(ptop, 2); add(pbot, 2)
        bridge_positions = rng.sample(xx[1:-1], k=min(rng.choice([2, 3]), len(xx)-2))
        for bx in bridge_positions:
            add([(bx, bottom), (bx, top)], 2)

    elif family == "multi_loop_branched":
        nloops = rng.randint(2, 4)
        centers = np.linspace(18, 56, nloops).round().astype(int).tolist()
        rail_y = rng.choice([9, 10, 11, 12])
        add([(14, rail_y), (60, rail_y)], 3)
        for cx in centers:
            halfw = rng.randint(3, 5)
            hi, lo = rng.choice([15, 16, 17]), rng.choice([4, 5, 6])
            add([(cx-halfw, rail_y), (cx-halfw, hi), (cx+halfw, hi),
                 (cx+halfw, lo), (cx-halfw, lo), (cx-halfw, rail_y)], 2)
        # Branches are deliberately distributed and may point either way.
        for bx in rng.sample(range(16, 59), rng.randint(2, 5)):
            ey = rng.choice([3, 4, 17, 18])
            add([(bx, rail_y), (bx, ey),
                 (max(14, min(60, bx+rng.choice([-3, 3]))), ey)], 2)
    else:
        raise ValueError(f"Unknown family: {family}")

    return paths

def _components(mask):
    occupied = set(zip(*np.where(mask)[::-1]))
    count = 0
    while occupied:
        count += 1
        start = occupied.pop()
        q = [start]
        while q:
            x, y = q.pop()
            for nb in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                if nb in occupied:
                    occupied.remove(nb)
                    q.append(nb)
    return count

def _connect_components(mask, allowed):
    while _components(mask) > 1:
        occupied = set(zip(*np.where(mask)[::-1]))
        comps = []
        while occupied:
            start = occupied.pop()
            comp = {start}
            q = [start]
            while q:
                x, y = q.pop()
                for nb in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if nb in occupied:
                        occupied.remove(nb)
                        comp.add(nb)
                        q.append(nb)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        targets = set().union(*comps[1:])
        q = deque(comps[0])
        parent = {c: None for c in comps[0]}
        found = None
        while q and found is None:
            x, y = q.popleft()
            for nb in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                if nb in parent or nb not in allowed:
                    continue
                parent[nb] = (x, y)
                if nb in targets:
                    found = nb
                    break
                q.append(nb)
        if found is None:
            raise ValueError("Cannot connect all metal regions within permitted cells.")
        cell = found
        while cell is not None:
            mask[cell[1], cell[0]] = 1
            cell = parent[cell]

def _build_extension(family, mode, seed, config):
    base = create_base_geometry(config)
    allowed_list, _ = _allowed_cells(config)
    joins = _joining_cells(config)
    placement_rng = random.Random(seed + 18030)
    # The 50 mm window may slide across the available domain while always
    # containing the x=30 feed and the selected side-attachment cells.
    window_x0 = placement_rng.randint(2, 30 if mode == "right_only" else 29)
    window_x1 = window_x0 + 49
    allowed = {
        cell for cell in allowed_list
        if window_x0 <= cell[0] <= window_x1
    }
    if mode == "left_only":
        allowed.discard(joins["right_only"])
    elif mode == "right_only":
        allowed.discard(joins["left_only"])

    mask = np.zeros((config.height_cells, config.width_cells), dtype=np.uint8)

    # Map each morphology template onto a seed-selected 50-column window.
    # The window always contains the fixed stem at x=30 and allows
    # the shape to shift left/right while preserving the total-span constraint.
    for points, width in _family_paths(family, seed):
        scaled = [
            (window_x0 + int(round((x - 14) * (49.0 / 46.0))), y)
            for x, y in points
        ]
        # Route diagonal control-point transitions through an orthogonal elbow.
        orthogonal = []
        for point in scaled:
            if orthogonal:
                px, py = orthogonal[-1]
                x, y = point
                if px != x and py != y:
                    # Alternate elbow orientation to avoid a repeated directional bias.
                    corner = (x, py) if (len(orthogonal) % 2 == 0) else (px, y)
                    orthogonal.append(corner)
            orthogonal.append(point)
        _draw_path(mask, orthogonal, allowed, width=width)

    # Family grammars already contain their own controlled branches/bridges.
    # Connect the selected stem side(s) outward; never route through the stem.
    if mode in ("left_only", "both_sides"):
        lx, ly = joins["left_only"]
        _draw_path(mask, [(lx, ly), (lx - 1, ly), (lx - 3, ly)],
                   allowed, width=1)
    if mode in ("right_only", "both_sides"):
        rx, ry = joins["right_only"]
        _draw_path(mask, [(rx, ry), (rx + 1, ry), (rx + 3, ry)],
                   allowed, width=1)

    _connect_components(mask, allowed)
    return mask, base, joins, window_x0, window_x1, allowed

def _expand_to_local_utilization(mask, allowed, base, window_x0, window_x1, seed):
    """Grow the recognizable seed morphology to a seeded 60–76% local occupancy.

    Growth is 4-neighbour connected and restricted to free cells inside the
    same 50 mm design window. Cells with more occupied neighbours are
    preferred so growth thickens existing structures instead of creating
    detached branches.
    """
    rng = random.Random(int(seed) ^ 0x23A51)
    free_window = base["available_mask"][:, window_x0:window_x1 + 1].astype(bool)
    denominator = int(free_window.sum())
    if denominator <= 0:
        raise ValueError("The selected 50 mm design window has no available free cells.")
    target_fraction = rng.uniform(LOCAL_UTILIZATION_MIN, LOCAL_UTILIZATION_MAX)
    target_cells = int(np.ceil(target_fraction * denominator))
    target_cells = min(target_cells, int(np.floor(LOCAL_UTILIZATION_MAX * denominator)), denominator)

    h, w = mask.shape
    allowed_window = {
        (int(x), int(y)) for y, x in np.argwhere(base["available_mask"])
        if window_x0 <= int(x) <= window_x1 and (int(x), int(y)) in allowed
    }
    occupied = {(int(x), int(y)) for y, x in np.argwhere(mask)}
    if len(occupied) > target_cells:
        raise ValueError("Base morphology already exceeds the selected local utilization target.")

    # Compute a 4-neighbour distance field outward from the original shape.
    # Filling complete distance shells creates a uniform, smooth thickening
    # rather than the noisy cell-by-cell blobs produced by random frontier growth.
    distance = {cell: 0 for cell in occupied}
    queue = deque(occupied)
    while queue:
        x, y = queue.popleft()
        for candidate in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if candidate in allowed_window and candidate not in distance:
                distance[candidate] = distance[(x, y)] + 1
                queue.append(candidate)
    if len(distance) < target_cells:
        raise ValueError(
            f"Only {len(distance)} connected free cells are reachable in the 50 mm window; "
            f"{target_cells} are required for the utilization target."
        )
    remaining = [cell for cell in distance if cell not in occupied]
    # Shuffle only within equal-distance shells to create controlled variation.
    shells = {}
    for cell in remaining:
        shells.setdefault(distance[cell], []).append(cell)
    ordered = []
    for shell_distance in sorted(shells):
        shell = shells[shell_distance]
        rng.shuffle(shell)
        ordered.extend(shell)
    occupied.update(ordered[:target_cells - len(occupied)])

    expanded = np.zeros((h, w), dtype=np.uint8)
    for x, y in occupied:
        expanded[y, x] = 1
    utilization = len(occupied) / denominator
    if not (LOCAL_UTILIZATION_MIN <= utilization <= LOCAL_UTILIZATION_MAX):
        raise ValueError(f"Local utilization {utilization:.2%} is outside 60–76%.")
    return expanded, denominator, target_fraction

def make_geometry(family, attachment_mode="left_only", seed=0, config=None, **kwargs):
    if family not in FAMILIES or attachment_mode not in ATTACHMENT_MODES:
        raise ValueError("Unknown family or attachment mode.")
    config = config or CenteredFeedGeometryConfig()
    extension, base, joins, window_x0, window_x1, allowed_cells = _build_extension(family, attachment_mode, int(seed), config)
    morphology_mask = extension.copy()
    morphology_window_mask = morphology_mask[:, window_x0:window_x1 + 1].copy()
    extension, local_free_area, target_local_fraction = _expand_to_local_utilization(
        extension, allowed_cells, base, window_x0, window_x1, int(seed)
    )
    fixed = base["fixed_mask"].astype(bool)
    forbidden = base["forbidden_mask"].astype(bool)
    if np.any(extension.astype(bool) & fixed):
        raise ValueError("Extension overlaps fixed stem.")
    if np.any(extension.astype(bool) & forbidden):
        raise ValueError("Extension occupies forbidden cells.")

    ext_cells = set(zip(*np.where(extension)[::-1]))
    stem_cells = set(zip(*np.where(fixed)[::-1]))
    contacts = {
        c for c in ext_cells
        if any(n in stem_cells for n in
               ((c[0]+1,c[1]),(c[0]-1,c[1]),(c[0],c[1]+1),(c[0],c[1]-1)))
    }
    expected = (
        {joins["left_only"]} if attachment_mode == "left_only" else
        {joins["right_only"]} if attachment_mode == "right_only" else
        {joins["left_only"], joins["right_only"]}
    )
    if contacts != expected:
        raise ValueError(f"Stem contacts {contacts} do not match expected {expected}.")

    full = (fixed | extension.astype(bool)).astype(np.uint8)
    total_grid_utilization = float(full.sum() / TOTAL_GRID_AREA_MM2)
    if total_grid_utilization > MAX_TOTAL_GRID_OCCUPANCY:
        raise ValueError(f"Full-grid conductor occupancy {total_grid_utilization:.1%} exceeds 70%.")
    components = _components(full)
    if components != 1:
        raise ValueError("Complete conductor is not 4-neighbour connected.")

    ys, xs = np.where(full)
    area = int(extension.sum())
    local_utilization = area / local_free_area
    if not (LOCAL_UTILIZATION_MIN <= local_utilization <= LOCAL_UTILIZATION_MAX):
        raise ValueError(f"Local utilization {local_utilization:.1%} is outside 60–76%.")
    hspan = int(xs.max() - xs.min() + 1)
    vspan = int(ys.max() - ys.min() + 1)
    coords = set(zip(*np.where(full)[::-1]))
    edges = sum(((x+1,y) in coords) + ((x,y+1) in coords) for x,y in coords)
    degree = {
        c: sum(n in coords for n in
               ((c[0]+1,c[1]),(c[0]-1,c[1]),(c[0],c[1]+1),(c[0],c[1]-1)))
        for c in coords
    }
    branches = sum(d >= 3 for d in degree.values())
    cycles = max(0, edges - len(coords) + components)
    digest = hashlib.sha256(np.ascontiguousarray(extension).tobytes()).hexdigest()
    zones = {}
    for name, (x0, x1) in {"left":(2,27), "centre":(27,54), "right":(54,80)}.items():
        zones[name] = float(extension[:,x0:x1].sum() / extension[:,x0:x1].size)

    # Option A: the complete conductor bounding-box span, including the
    # fixed stem, must be <= 50 mm; it is not a per-side allowance.
    complete_span_mm = float(xs.max() - xs.min() + 1)
    if complete_span_mm > MAX_COMPLETE_HORIZONTAL_SPAN_MM:
        raise ValueError(
            f"Complete horizontal conductor span {complete_span_mm:.1f} mm "
            f"exceeds {MAX_COMPLETE_HORIZONTAL_SPAN_MM:.0f} mm."
        )
    left_reach_mm = float(config.feed_x_cell - int(xs.min()))
    right_reach_mm = float(int(xs.max()) - config.feed_x_cell)

    return {
        "extension_mask": extension,
        "full_mask": full,
        # Preserve the unexpanded topology separately. Similarity checks use
        # this mask so area-filling does not make unrelated morphologies look alike.
        "morphology_mask": morphology_mask,
        "morphology_window_mask": morphology_window_mask,
        "family": family,
        "attachment_mode": attachment_mode,
        "geometry_hash": digest,
        "morphology_variant": f"{family}_structured_topology_v23",
        "generated_area_mm2": area,
        "permitted_area_mm2": int(local_free_area),
        "area_denominator_mm2": int(local_free_area),
        "area_utilization": local_utilization,
        "local_utilization_min": LOCAL_UTILIZATION_MIN,
        "local_utilization_max": LOCAL_UTILIZATION_MAX,
        "target_local_utilization": float(target_local_fraction),
        "design_window_x0_mm": int(window_x0),
        "design_window_x1_mm": int(window_x1 + 1),
        "design_window_width_mm": int(window_x1 - window_x0 + 1),
        "horizontal_span_mm": hspan,
        "horizontal_extension_mm": max(left_reach_mm, right_reach_mm),
        "left_reach_from_stem_mm": left_reach_mm,
        "right_reach_from_stem_mm": right_reach_mm,
        "fixed_feed_x_mm": FIXED_FEED_X_MM,
        "max_complete_horizontal_span_mm": MAX_COMPLETE_HORIZONTAL_SPAN_MM,
        "complete_horizontal_span_mm": complete_span_mm,
        "vertical_span_mm": vspan,
        "pixel_graph_branch_cells": int(branches),
        "pixel_graph_cycle_rank": int(cycles),
        "components": components,
        "total_grid_area_mm2": TOTAL_GRID_AREA_MM2,
        "total_conductor_area_mm2": int(full.sum()),
        "total_grid_utilization": total_grid_utilization,
        "max_total_grid_occupancy": MAX_TOTAL_GRID_OCCUPANCY,
        "structural_descriptor": (int(branches), int(cycles), int(hspan), int(vspan), int(area)),
        "stem_contact_count": len(contacts),
        "left_attachment_used": joins["left_only"] in contacts,
        "right_attachment_used": joins["right_only"] in contacts,
        "zone_coverage": zones,
        "operating_frequency_mhz": OPERATING_FREQUENCY_MHZ,
        "lambda12_mm": LAMBDA12_MM,
        "lambda12_enforced": False,
        "lambda12_span_exceeded": bool(hspan > LAMBDA12_MM),
        "generator_version": GENERATOR_VERSION,
        "seed": int(seed),
    }

def _mask_similarity(mask_a, mask_b):
    """Jaccard similarity; intended for the sparse pre-expansion morphology."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def _coarse_morphology_signature(mask):
    """Compact 4x2 occupancy signature used only to shortlist near-duplicate checks."""
    a = np.asarray(mask, dtype=bool)
    h, w = a.shape
    values = []
    for row in range(2):
        y0, y1 = row * h // 2, (row + 1) * h // 2
        for col in range(4):
            x0, x1 = col * w // 4, (col + 1) * w // 4
            block = a[y0:y1, x0:x1]
            fraction = float(block.mean()) if block.size else 0.0
            values.append(min(4, int(fraction * 5.0)))
    return tuple(values)


def _signature_neighbours(signature):
    """Yield the exact signature and its 16 one-bin neighbours."""
    yield signature
    for i, value in enumerate(signature):
        if value > 0:
            item = list(signature); item[i] -= 1
            yield tuple(item)
        if value < 4:
            item = list(signature); item[i] += 1
            yield tuple(item)


def generate_unique_geometries(minimum_count=1500, seed=None,
                               attachment_modes=ATTACHMENT_MODES,
                               families=FAMILIES, max_attempts=1_000_000,
                               config=None, max_morphology_similarity=0.88,
                               **legacy_kwargs):
    """Autonomously search for as many unique geometries as the attempt budget permits.

    `minimum_count` is a success floor, not a fixed output count. The sampler
    continues until the attempt budget is exhausted, so it may return more.
    No family quotas or fixed family/mode cycle are imposed. A system-random
    seed is used by default; callers may supply a seed for reproducibility.

    Exact uniqueness is checked on final conductor masks. Near-duplicate
    screening uses the sparse, pre-area-expansion morphology, not the dense
    60--76% final masks. A coarse spatial signature limits expensive Jaccard
    comparisons to structurally similar candidates.
    """
    # Backward-compatible handling for older callers using count/max_similarity.
    if "count" in legacy_kwargs:
        minimum_count = legacy_kwargs.pop("count")
    if "max_similarity" in legacy_kwargs:
        max_morphology_similarity = legacy_kwargs.pop("max_similarity")
    if legacy_kwargs:
        raise TypeError(f"Unexpected arguments: {', '.join(sorted(legacy_kwargs))}")
    minimum_count = int(minimum_count)
    max_attempts = int(max_attempts)
    if minimum_count < 1:
        raise ValueError("minimum_count must be >= 1")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if not 0.0 < float(max_morphology_similarity) < 1.0:
        raise ValueError("max_morphology_similarity must be in (0, 1)")
    families = tuple(families)
    attachment_modes = tuple(attachment_modes)
    if not families or not attachment_modes:
        raise ValueError("At least one morphology family and attachment mode are required.")

    actual_seed = secrets.randbits(64) if seed is None else int(seed)
    rng = random.Random(actual_seed)
    records = []
    seen_final = set()
    seen_morphology = set()
    signature_buckets = {}
    family_counts = {family: 0 for family in families}
    attachment_counts = {mode: 0 for mode in attachment_modes}
    attempts = failures = exact_duplicates = morphology_duplicates = near_duplicates = 0

    for _ in range(max_attempts):
        # Fully stochastic selection: no quotas, round-robin schedule or
        # forced family/attachment triplets. This lets the generator explore.
        family = rng.choice(families)
        mode = rng.choice(attachment_modes)
        candidate_seed = rng.randrange(0, 2**31 - 1)
        attempts += 1
        try:
            rec = make_geometry(family, mode, candidate_seed, config=config)
        except (ValueError, RuntimeError):
            failures += 1
            continue

        final_hash = rec["geometry_hash"]
        morphology_hash = hashlib.sha256(
            np.ascontiguousarray(rec["morphology_mask"], dtype=np.uint8).tobytes()
        ).hexdigest()
        if final_hash in seen_final or morphology_hash in seen_morphology:
            exact_duplicates += 1
            continue

        signature = _coarse_morphology_signature(rec["morphology_window_mask"])
        candidate_mask = rec["morphology_window_mask"]
        duplicate_found = False
        compared = set()
        for neighbour_signature in _signature_neighbours(signature):
            for old_index in signature_buckets.get(neighbour_signature, ()):
                if old_index in compared:
                    continue
                compared.add(old_index)
                old_mask = records[old_index]["morphology_window_mask"]
                if _mask_similarity(candidate_mask, old_mask) >= float(max_morphology_similarity):
                    duplicate_found = True
                    break
            if duplicate_found:
                break
        if duplicate_found:
            near_duplicates += 1
            continue

        record_index = len(records)
        seen_final.add(final_hash)
        seen_morphology.add(morphology_hash)
        signature_buckets.setdefault(signature, []).append(record_index)
        records.append(rec)
        family_counts[family] += 1
        attachment_counts[mode] += 1
        # The requested number is a minimum, not a fixed 2,000-record target.
        # Stop as soon as the user-defined floor is reached; the search may
        # exceed it only if one candidate batch is ever added in a future UI.
        if len(records) >= minimum_count:
            break

    generated = len(records)
    return {
        "records": records,
        "minimum_requested_count": minimum_count,
        "requested_count": minimum_count,
        "generated_count": generated,
        "attempts": attempts,
        "failed_candidates": failures,
        "duplicate_count": exact_duplicates + morphology_duplicates + near_duplicates,
        "exact_duplicate_count": exact_duplicates + morphology_duplicates,
        "near_duplicate_count": near_duplicates,
        "maximum_allowed_morphology_jaccard_similarity": float(max_morphology_similarity),
        "maximum_allowed_jaccard_similarity": float(max_morphology_similarity),
        "status": "MINIMUM_REACHED" if generated >= minimum_count else "BELOW_MINIMUM",
        "generator_version": GENERATOR_VERSION,
        "family_counts": family_counts,
        "attachment_counts": attachment_counts,
        "random_seed_used": int(actual_seed),
        "seed_mode": "system_random" if seed is None else "user_supplied_reproducible",
        "attempt_budget": max_attempts,
        "frequency_mhz": OPERATING_FREQUENCY_MHZ,
        "lambda12_mm": LAMBDA12_MM,
        "lambda12_enforced": False,
        "area_denominator_policy": "per_geometry_free_cells_inside_50mm_window_excluding_forbidden_and_fixed_stem",
        "local_utilization_range": [LOCAL_UTILIZATION_MIN, LOCAL_UTILIZATION_MAX],
        "max_complete_horizontal_span_mm": MAX_COMPLETE_HORIZONTAL_SPAN_MM,
        "fixed_feed_x_mm": FIXED_FEED_X_MM,
    }
