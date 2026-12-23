"""Pure NumPy geometry core for ARMORFORM.

Working coordinates are normalised "pattern space" metres:

    X = right, Y = up, Z = towards the front camera

They match the coordinates used by the web prototype, which lets the shared region
solver, clipping routine and shell builder be ported with the same behaviour.  Blender's
front view looks along +Y, so the bridge module maps Blender (x, y, z) to (X, Z, -Y).

Nothing in this module touches bpy.  The only Blender dependency is mathutils.kdtree,
used for a fast nearest-boundary query when turning the filled 2D mask into a signed
scalar field on the mesh.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
from mathutils import Vector

STROKE_WIDTH_M = 0.008
DOMAIN_GROW = 5
RETOPO_LONG_SIDE = 40


class RegionError(Exception):
    """A user-facing reason why a region could not be produced."""


@dataclass
class RegionGrid:
    min_x: float
    max_y: float
    cell: float
    cols: int
    rows: int
    seed_col: int
    seed_row: int
    seed_auto: bool
    area_m2: float
    area_pixels: int
    openings_used: int
    silhouette: np.ndarray | None = None

    @property
    def seed_x(self) -> float:
        return self.min_x + (self.seed_col + 0.5) * self.cell

    @property
    def seed_y(self) -> float:
        return self.max_y - (self.seed_row + 0.5) * self.cell


def _opening_points(opening) -> np.ndarray:
    """Accept either a mapping or an object with a ``points`` attribute."""
    if isinstance(opening, dict):
        return np.asarray(opening.get("points", []), dtype=np.float64)
    return np.asarray(opening.points, dtype=np.float64)


def _opening_enabled(opening) -> bool:
    if isinstance(opening, dict):
        return bool(opening.get("enabled", True))
    return bool(getattr(opening, "enabled", True))


def rasterize_silhouette(
    positions: np.ndarray,
    indices: np.ndarray,
    cols: int,
    rows: int,
    min_x: float,
    max_y: float,
    cell: float,
) -> np.ndarray:
    """Union of every projected triangle in front orthographic X/Y.

    Candidate pixels for all triangles are generated with NumPy, so this stays usable
    for dense sculpting meshes without a Python loop per pixel or per triangle.
    """
    mask = np.zeros((rows, cols), dtype=np.uint8)
    p2 = np.empty((len(positions), 2), dtype=np.float64)
    p2[:, 0] = (positions[:, 0] - min_x) / cell
    p2[:, 1] = (max_y - positions[:, 1]) / cell
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if len(tris) == 0:
        return mask

    a = p2[tris[:, 0]]
    b = p2[tris[:, 1]]
    c = p2[tris[:, 2]]
    ax, ay = a[:, 0], a[:, 1]
    bx, by = b[:, 0], b[:, 1]
    cx, cy = c[:, 0], c[:, 1]
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    valid = np.abs(den) > 1e-9
    inv_den = np.zeros_like(den)
    inv_den[valid] = 1.0 / den[valid]

    xmin = np.minimum(np.minimum(ax, bx), cx)
    xmax = np.maximum(np.maximum(ax, bx), cx)
    ymin = np.minimum(np.minimum(ay, by), cy)
    ymax = np.maximum(np.maximum(ay, by), cy)
    c0 = np.ceil(xmin - 0.5).astype(np.int64)
    c1 = np.floor(xmax - 0.5).astype(np.int64)
    r0 = np.ceil(ymin - 0.5).astype(np.int64)
    r1 = np.floor(ymax - 0.5).astype(np.int64)
    valid &= (c1 >= 0) & (c0 < cols) & (r1 >= 0) & (r0 < rows)
    np.clip(c0, 0, cols - 1, out=c0)
    np.clip(c1, 0, cols - 1, out=c1)
    np.clip(r0, 0, rows - 1, out=r0)
    np.clip(r1, 0, rows - 1, out=r1)
    widths = np.where(valid, c1 - c0 + 1, 0)
    heights = np.where(valid, r1 - r0 + 1, 0)
    counts = widths * heights
    tri_ids = np.flatnonzero(valid & (counts > 0))
    if len(tri_ids) == 0:
        return mask

    # Bound temporary arrays so very dense meshes do not spike memory.
    max_candidates = 2_000_000
    chunks: list[np.ndarray] = []
    start = 0
    acc = 0
    for pos in range(len(tri_ids)):
        n = int(counts[tri_ids[pos]])
        if acc + n > max_candidates and pos > start:
            chunks.append(tri_ids[start:pos])
            start = pos
            acc = 0
        acc += n
    chunks.append(tri_ids[start:])

    mask_flat = mask.reshape(-1)
    for ids in chunks:
        cnt = counts[ids]
        offs = np.cumsum(cnt)
        total = int(offs[-1])
        if total <= 0:
            continue
        starts = offs - cnt
        local = np.arange(total, dtype=np.int64) - np.repeat(starts, cnt)
        wrep = np.repeat(widths[ids], cnt)
        col = np.repeat(c0[ids], cnt) + local % wrep
        row = np.repeat(r0[ids], cnt) + local // wrep
        px = col + 0.5
        py = row + 0.5

        # These per-triangle arrays are indexed by triangle id (``ids``), so repeat
        # them per candidate pixel instead of indexing them with a vertex id.
        ax_r = np.repeat(ax[ids], cnt)
        ay_r = np.repeat(ay[ids], cnt)
        bx_r = np.repeat(bx[ids], cnt)
        by_r = np.repeat(by[ids], cnt)
        cx_r = np.repeat(cx[ids], cnt)
        cy_r = np.repeat(cy[ids], cnt)
        inv_r = np.repeat(inv_den[ids], cnt)
        w0 = ((by_r - cy_r) * (px - cx_r) + (cx_r - bx_r) * (py - cy_r)) * inv_r
        w1 = ((cy_r - ay_r) * (px - cx_r) + (ax_r - cx_r) * (py - cy_r)) * inv_r
        inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w0 + w1 <= 1.0 + 1e-6)
        if np.any(inside):
            mask_flat[row[inside] * cols + col[inside]] = 1
    return mask


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """4-neighbour dilation by ``radius`` cells."""
    grown = mask.astype(bool).copy()
    for _ in range(radius):
        nxt = grown.copy()
        nxt[1:, :] |= grown[:-1, :]
        nxt[:-1, :] |= grown[1:, :]
        nxt[:, 1:] |= grown[:, :-1]
        nxt[:, :-1] |= grown[:, 1:]
        grown = nxt
    return grown.astype(np.uint8)


def _wall_from_polyline(
    barriers: np.ndarray,
    points: list[tuple[float, float]],
    radius: float,
) -> None:
    """OR a round-capped, round-joined stroke of ``radius`` cells into ``barriers``."""
    if len(points) < 2:
        return
    pts = np.asarray(points, dtype=np.float64)
    rows, cols = barriers.shape
    bbox_min = pts.min(axis=0) - radius
    bbox_max = pts.max(axis=0) + radius
    c0 = max(0, int(math.floor(bbox_min[0])))
    c1 = min(cols - 1, int(math.ceil(bbox_max[0])))
    r0 = max(0, int(math.floor(bbox_min[1])))
    r1 = min(rows - 1, int(math.ceil(bbox_max[1])))
    if c0 > c1 or r0 > r1:
        return
    xs = np.arange(c0, c1 + 1, dtype=np.float64) + 0.5
    ys = np.arange(r0, r1 + 1, dtype=np.float64) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    best = np.full(gx.shape, np.inf, dtype=np.float64)
    r2 = radius * radius
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx = bx - ax
        dy = by - ay
        denom = dx * dx + dy * dy
        if denom < 1e-12:
            d2 = (gx - ax) ** 2 + (gy - ay) ** 2
        else:
            t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / denom, 0.0, 1.0)
            qx = ax + t * dx
            qy = ay + t * dy
            d2 = (gx - qx) ** 2 + (gy - qy) ** 2
        np.minimum(best, d2, out=best)
    sub = barriers[r0 : r1 + 1, c0 : c1 + 1]
    sub[best <= r2] = 1


def _nearest_point(rr: np.ndarray, cc: np.ndarray, px: float, py: float):
    """Closest cell centre in a precomputed cell set: (dx, dy, distance)."""
    if len(rr) == 0:
        return None
    dx = (cc + 0.5) - px
    dy = (rr + 0.5) - py
    d2 = dx * dx + dy * dy
    k = int(np.argmin(d2))
    return float(dx[k]), float(dy[k]), float(math.sqrt(float(d2[k])))


def _extend_endpoint_to_pass_through(
    silhouette: np.ndarray,
    inside_cells: tuple[np.ndarray, np.ndarray],
    outside_cells: tuple[np.ndarray, np.ndarray],
    px: float,
    py: float,
    radius: float,
) -> tuple[float, float]:
    """Extend one cut-plane end so it cuts completely through the silhouette.

    Cut strokes live in free screen space rather than on the surface. A short stroke
    drawn inside the silhouette is completed to the nearest outline on **both** ends,
    which is what turns it into a complete knife cut instead of a dead-end scratch.
    For an inside endpoint we aim at the nearest outside cell (crossing the grown
    flood-fill band); for an endpoint already outside we continue radially outward
    from the nearest silhouette cell. Straight strokes therefore behave exactly like
    an infinite planar cut extruded along the view axis.
    """
    rows, cols = silhouette.shape
    ci = int(math.floor(px))
    ri = int(math.floor(py))
    in_grid = 0 <= ci < cols and 0 <= ri < rows
    is_inside = bool(in_grid and silhouette[ri, ci] != 0)
    if is_inside:
        near = _nearest_point(outside_cells[0], outside_cells[1], px, py)
        if near is None:
            return px, py
        dx, dy, dist = near
        if dist < 1e-9:
            return px, py
        reach = dist + DOMAIN_GROW + radius + 2.5
    else:
        near = _nearest_point(inside_cells[0], inside_cells[1], px, py)
        if near is None:
            return px, py
        ix, iy, dist = near
        dx, dy = -ix, -iy
        if dist < 1e-9:
            return px, py
        # Already outside the outline: just clear the grown flood-fill band.
        reach = DOMAIN_GROW + radius + 3.0
    ux, uy = dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)
    return px + ux * reach, py + uy * reach


def _wall_path_for_opening(
    points: np.ndarray,
    silhouette: np.ndarray,
    min_x: float,
    max_y: float,
    cell: float,
    radius: float,
    auto_extend: bool = True,
    inside_cells: tuple[np.ndarray, np.ndarray] | None = None,
    outside_cells: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[tuple[float, float]]:
    pts = [((float(p[0]) - min_x) / cell, (max_y - float(p[1])) / cell) for p in points]
    if len(pts) < 2:
        return []
    path = list(pts)
    if auto_extend:
        if inside_cells is None or outside_cells is None:
            inside_cells = np.nonzero(silhouette)
            outside_cells = np.nonzero(silhouette == 0)
        start_ext = _extend_endpoint_to_pass_through(
            silhouette, inside_cells, outside_cells, pts[0][0], pts[0][1], radius
        )
        end_ext = _extend_endpoint_to_pass_through(
            silhouette, inside_cells, outside_cells, pts[-1][0], pts[-1][1], radius
        )
        if start_ext != pts[0]:
            path.insert(0, start_ext)
        if end_ext != pts[-1]:
            path.append(end_ext)
    return path


def rasterize_openings(
    openings,
    silhouette: np.ndarray,
    min_x: float,
    max_y: float,
    cell: float,
    stroke_width_m: float = STROKE_WIDTH_M,
    auto_extend: bool = True,
) -> np.ndarray:
    rows, cols = silhouette.shape
    barriers = np.zeros((rows, cols), dtype=np.uint8)
    radius = stroke_width_m / (2.0 * cell) + 0.35
    inside_cells = np.nonzero(silhouette)
    outside_cells = np.nonzero(silhouette == 0)
    for opening in openings:
        if not _opening_enabled(opening):
            continue
        points = _opening_points(opening)
        if points.ndim != 2 or points.shape[0] < 2:
            continue
        wall_path = _wall_path_for_opening(
            points,
            silhouette,
            min_x,
            max_y,
            cell,
            radius,
            auto_extend=auto_extend,
            inside_cells=inside_cells,
            outside_cells=outside_cells,
        )
        _wall_from_polyline(barriers, wall_path, radius)
    return barriers


def _nearest_valid_cell(
    domain: np.ndarray,
    barriers: np.ndarray,
    col: int,
    row: int,
    max_radius: int,
) -> tuple[int, int] | None:
    rows, cols = domain.shape
    cc = max(0, min(cols - 1, col))
    rr = max(0, min(rows - 1, row))
    if domain[rr, cc] and not barriers[rr, cc]:
        return cc, rr
    for rad in range(2, max_radius + 1, 2):
        c0 = max(0, cc - rad)
        c1 = min(cols - 1, cc + rad)
        r0 = max(0, rr - rad)
        r1 = min(rows - 1, rr + rad)
        if c0 > c1 or r0 > r1:
            break
        valid = domain[r0 : r1 + 1, c0 : c1 + 1].astype(bool) & ~barriers[r0 : r1 + 1, c0 : c1 + 1].astype(bool)
        if not np.any(valid):
            continue
        vr, vc = np.nonzero(valid)
        vr = vr + r0
        vc = vc + c0
        d2 = (vc - cc) ** 2 + (vr - rr) ** 2
        k = int(np.argmin(d2))
        return int(vc[k]), int(vr[k])
    return None


def flood_fill(
    domain: np.ndarray,
    barriers: np.ndarray,
    seed_col: int,
    seed_row: int,
) -> tuple[np.ndarray, int]:
    rows, cols = domain.shape
    allowed = (domain != 0) & (barriers == 0)
    mask = np.zeros((rows, cols), dtype=np.uint8)
    if not allowed[seed_row, seed_col]:
        return mask, 0
    flat_allowed = allowed.reshape(-1)
    flat_mask = mask.reshape(-1)
    queue: deque[int] = deque([seed_row * cols + seed_col])
    start = seed_row * cols + seed_col
    flat_mask[start] = 1
    area = 0
    while queue:
        idx = queue.popleft()
        area += 1
        c = idx % cols
        if c > 0:
            n = idx - 1
            if flat_allowed[n] and not flat_mask[n]:
                flat_mask[n] = 1
                queue.append(n)
        if c + 1 < cols:
            n = idx + 1
            if flat_allowed[n] and not flat_mask[n]:
                flat_mask[n] = 1
                queue.append(n)
        if idx >= cols:
            n = idx - cols
            if flat_allowed[n] and not flat_mask[n]:
                flat_mask[n] = 1
                queue.append(n)
        if idx + cols < cols * rows:
            n = idx + cols
            if flat_allowed[n] and not flat_mask[n]:
                flat_mask[n] = 1
                queue.append(n)
    return mask, area


def boundary_cells(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices (rows, cols) of mask cells having at least one 4-neighbour outside."""
    m = mask.astype(bool)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    interior = m & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    boundary = m & ~interior
    return np.nonzero(boundary)


def signed_scalar_at_vertices(
    positions: np.ndarray,
    mask: np.ndarray,
    min_x: float,
    max_y: float,
    cell: float,
) -> np.ndarray:
    """Signed distance to the filled mask edge, in grid cells, at every mesh vertex.

    This replaces the web version's dense bilinear SDF with an exact nearest-boundary
    lookup (KD-tree).  The zero crossing still lies midway between inside/outside
    boundary cell centres, so clipping a mesh edge finds the same smooth drafting contour.
    """
    rows, cols = mask.shape
    rr, cc = boundary_cells(mask)
    if len(rr) == 0:
        return np.full(len(positions), -10.0, dtype=np.float64)
    tree = KDTree(len(rr))
    for i in range(len(rr)):
        tree.insert((float(cc[i]) + 0.5, float(rr[i]) + 0.5, 0.0), i)
    tree.balance()

    px = (positions[:, 0] - min_x) / cell
    py = (max_y - positions[:, 1]) / cell
    col = np.floor(px).astype(np.int64)
    row = np.floor(py).astype(np.int64)
    in_bounds = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
    inside = np.zeros(len(positions), dtype=bool)
    if np.any(in_bounds):
        inside[in_bounds] = mask[row[in_bounds], col[in_bounds]] != 0

    scalar = np.empty(len(positions), dtype=np.float64)
    for i in range(len(positions)):
        _co, _idx, dist = tree.find((float(px[i]), float(py[i]), 0.0))
        d = float(dist) if dist is not None else 1e6
        scalar[i] = d + 0.5 if inside[i] else 0.5 - d
    return scalar


def solve_region(
    positions: np.ndarray,
    indices: np.ndarray,
    openings,
    seed: tuple[float, float] | None = None,
    stroke_width_m: float = STROKE_WIDTH_M,
    max_grid: int = 920,
    grow: int = DOMAIN_GROW,
    auto_extend: bool = True,
) -> tuple[np.ndarray, RegionGrid]:
    """Solve the projected armour region and return (per-vertex scalar, grid info).

    Raises RegionError with an actionable message when no usable region exists.
    """
    usable = [
        op
        for op in openings
        if _opening_enabled(op) and _opening_points(op).ndim == 2 and len(_opening_points(op)) >= 2
    ]
    if not usable:
        raise RegionError("先画出至少一条切割线（开口），再生成铠甲。")
    if len(positions) == 0 or len(indices) == 0:
        raise RegionError("制作对象没有可用的几何表面。")

    min_x = float(positions[:, 0].min())
    max_x = float(positions[:, 0].max())
    min_y = float(positions[:, 1].min())
    max_y_world = float(positions[:, 1].max())
    margin = max(stroke_width_m * 3.0, 0.035)
    width = (max_x - min_x) + margin * 2.0
    height = (max_y_world - min_y) + margin * 2.0
    cell = max(0.0015, max(width, height) / max_grid)
    cols = max(16, int(math.ceil(width / cell)))
    rows = max(16, int(math.ceil(height / cell)))
    grid_min_x = min_x - margin
    grid_max_y = max_y_world + margin

    silhouette = rasterize_silhouette(positions, indices, cols, rows, grid_min_x, grid_max_y, cell)
    barriers = rasterize_openings(
        openings,
        silhouette,
        grid_min_x,
        grid_max_y,
        cell,
        stroke_width_m,
        auto_extend=auto_extend,
    )
    domain = dilate_mask(silhouette, grow)

    seed_auto = seed is None
    if seed is None:
        sums = np.zeros(2, dtype=np.float64)
        count = 0
        for op in usable:
            pts = _opening_points(op)
            sums += pts[:, :2].sum(axis=0)
            count += len(pts)
        sx, sy = sums / max(1, count)
        seed_col = int(math.floor((sx - grid_min_x) / cell))
        seed_row = int(math.floor((grid_max_y - sy) / cell))
    else:
        sx, sy = float(seed[0]), float(seed[1])
        seed_col = int(math.floor((sx - grid_min_x) / cell))
        seed_row = int(math.floor((grid_max_y - sy) / cell))
        if seed_col < 0 or seed_row < 0 or seed_col >= cols or seed_row >= rows:
            raise RegionError("起点落在模型之外。请切到切面笔，按住 Shift 在甲片区域内单击。")

    resolved = _nearest_valid_cell(domain, barriers, seed_col, seed_row, 24 if seed is not None else max(cols, rows))
    if resolved is None:
        if seed is None or seed_auto:
            raise RegionError("没有找到可以填充的区域。请补充切割线，或按住 Shift 在甲片区域内单击设置起点。")
        raise RegionError("起点落在模型之外。请切到切面笔，按住 Shift 在甲片区域内单击。")
    seed_col, seed_row = resolved

    mask, area = flood_fill(domain, barriers, seed_col, seed_row)
    if area < 12:
        raise RegionError("切割线围出的区域太小。请拉开切割线间距，或在目标区域按住 Shift 单击。")

    scalar = signed_scalar_at_vertices(positions, mask, grid_min_x, grid_max_y, cell)
    grid = RegionGrid(
        min_x=grid_min_x,
        max_y=grid_max_y,
        cell=cell,
        cols=cols,
        rows=rows,
        seed_col=seed_col,
        seed_row=seed_row,
        seed_auto=seed_auto,
        area_m2=area * cell * cell,
        area_pixels=area,
        openings_used=len(usable),
        silhouette=silhouette,
    )
    return scalar, grid


def compute_vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Area-weighted smooth normals for an indexed triangle surface."""
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    normals = np.zeros((len(positions), 3), dtype=np.float64)
    if len(tris) == 0:
        normals[:, 2] = 1.0
        return normals
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, tris[:, k], face_n)
    lengths = np.linalg.norm(normals, axis=1)
    zero = lengths < 1e-12
    normals[~zero] /= lengths[~zero, None]
    normals[zero] = (0.0, 0.0, 1.0)
    return normals


@dataclass
class Patch:
    positions: np.ndarray
    normals: np.ndarray
    indices: np.ndarray


def clip_patch(
    positions: np.ndarray,
    normals: np.ndarray,
    indices: np.ndarray,
    scalar: np.ndarray,
    eps_area: float = 1e-22,
) -> Patch:
    """Clip an oriented indexed triangle mesh to scalar >= 0 with welded cut vertices."""
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    n_orig = len(positions)
    pos = np.asarray(positions, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    s = np.asarray(scalar, dtype=np.float64)
    tri_s = s[tris]
    in_tri = tri_s >= 0.0
    count_in = in_tri.sum(axis=1)

    full_tris = tris[count_in == 3]
    mixed_tris = tris[(count_in > 0) & (count_in < 3)]
    out_tri_blocks: list[np.ndarray] = []
    if len(full_tris):
        out_tri_blocks.append(full_tris.copy())

    cut_positions: list[np.ndarray] = []
    cut_normals: list[np.ndarray] = []
    edge_cache: dict[int, int] = {}

    def get_cut(a: int, b: int) -> int:
        lo, hi = (a, b) if a < b else (b, a)
        key = lo * n_orig + hi
        found = edge_cache.get(key)
        if found is not None:
            return found
        slo, shi = s[lo], s[hi]
        denom = slo - shi
        t = 0.5 if abs(denom) < 1e-12 else min(1.0, max(0.0, slo / denom))
        p = pos[lo] + (pos[hi] - pos[lo]) * t
        n = nrm[lo] + (nrm[hi] - nrm[lo]) * t
        ln = float(np.linalg.norm(n))
        n = n / ln if ln > 1e-12 else np.array((0.0, 0.0, 1.0))
        idx = n_orig + len(cut_positions)
        cut_positions.append(p)
        cut_normals.append(n)
        edge_cache[key] = idx
        return idx

    if len(mixed_tris):
        mixed_out: list[tuple[int, int, int]] = []
        for a, b, c in mixed_tris:
            tri = (int(a), int(b), int(c))
            poly: list[int] = []
            for e in range(3):
                ia = tri[e]
                ib = tri[(e + 1) % 3]
                ina = s[ia] >= 0.0
                inb = s[ib] >= 0.0
                if ina:
                    poly.append(ia)
                if ina != inb:
                    poly.append(get_cut(ia, ib))
            # Remove repeated consecutive vertices (happens with exact s == 0 values).
            dedup: list[int] = []
            for v in poly:
                if not dedup or dedup[-1] != v:
                    dedup.append(v)
            if len(dedup) > 1 and dedup[0] == dedup[-1]:
                dedup.pop()
            if len(dedup) < 3:
                continue
            p0 = dedup[0]
            for k in range(1, len(dedup) - 1):
                if p0 == dedup[k] or p0 == dedup[k + 1] or dedup[k] == dedup[k + 1]:
                    continue
                mixed_out.append((p0, dedup[k], dedup[k + 1]))
        if mixed_out:
            out_tri_blocks.append(np.asarray(mixed_out, dtype=np.int64))

    if not out_tri_blocks:
        return Patch(
            positions=np.zeros((0, 3), dtype=np.float64),
            normals=np.zeros((0, 3), dtype=np.float64),
            indices=np.zeros((0, 3), dtype=np.int64),
        )

    all_tris = np.vstack(out_tri_blocks)
    all_pos = np.vstack([pos, np.asarray(cut_positions, dtype=np.float64)]) if cut_positions else pos
    all_nrm = np.vstack([nrm, np.asarray(cut_normals, dtype=np.float64)]) if cut_normals else nrm

    # Remove zero-area / repeated-index triangles, then compact to used vertices.
    ia, ib, ic = all_tris[:, 0], all_tris[:, 1], all_tris[:, 2]
    unique_ok = (ia != ib) & (ib != ic) & (ia != ic)
    tri_pts = all_pos[all_tris]
    area_n = np.linalg.norm(np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]), axis=1)
    keep = unique_ok & (area_n > eps_area)
    all_tris = all_tris[keep]
    used = np.unique(all_tris)
    remap = np.full(len(all_pos), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return Patch(
        positions=all_pos[used],
        normals=all_nrm[used],
        indices=remap[all_tris].astype(np.int64),
    )


def extract_boundary_edges(indices: np.ndarray, vertex_count: int) -> np.ndarray:
    """Directed boundary edges (a -> b in triangle winding) of a triangle mesh."""
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if len(tris) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    key = lo * vertex_count + hi
    _uniq, idx, counts = np.unique(key, return_index=True, return_counts=True)
    return edges[idx[counts == 1]]


def _undirected_edges_from_triangles(indices: np.ndarray) -> np.ndarray:
    tris = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    return np.unique(np.column_stack([lo, hi]), axis=0)


def _count_boundary_loops(boundary_edges: np.ndarray, vertex_count: int) -> int:
    """Count connected components of the opening contour graph (UI stat)."""
    if len(boundary_edges) == 0:
        return 0
    parent = np.arange(vertex_count, dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for a, b in boundary_edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    return len({find(int(a)) for a in boundary_edges[:, 0]})


def _edge_component_labels(edges: np.ndarray, vertex_count: int) -> np.ndarray:
    """Connected-component label per edge (used to keep boundary snapping loop-local)."""
    if len(edges) == 0:
        return np.zeros(0, dtype=np.int64)
    parent = np.arange(vertex_count, dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    return np.asarray([find(int(a)) for a, _b in edges], dtype=np.int64)


def _snap_boundary_to_source(positions, normals, boundary, patch, spacing: float) -> None:
    """Snap generated boundary loops to their matching source cut loops (loop-local)."""
    boundary = np.asarray(boundary, dtype=np.int64).reshape(-1, 2)
    if len(boundary) == 0:
        return
    source_boundary = extract_boundary_edges(
        np.asarray(patch.indices, dtype=np.int64), len(patch.positions)
    )
    if len(source_boundary) == 0:
        return
    ts = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)[:, None]
    sp: list[np.ndarray] = []
    sn: list[np.ndarray] = []
    for a, b in source_boundary.tolist():
        pa, pb = patch.positions[a], patch.positions[b]
        sp.append(pa[None, :] * (1.0 - ts) + pb[None, :] * ts)
        na, nb = patch.normals[a], patch.normals[b]
        sn.append(na[None, :] * (1.0 - ts) + nb[None, :] * ts)
    samples = np.vstack(sp)
    sample_normals = np.vstack(sn)
    kd_all = KDTree(len(samples))
    for idx, p in enumerate(samples):
        kd_all.insert(Vector(p), idx)
    kd_all.balance()
    sample_loops = np.repeat(
        _edge_component_labels(source_boundary, len(patch.positions)), len(ts)
    )
    out_loop_labels = _edge_component_labels(boundary, len(positions))
    loop_kd: dict[int, KDTree] = {}
    for out_label in np.unique(out_loop_labels):
        verts = np.unique(boundary[out_loop_labels == out_label])
        votes: dict[int, int] = {}
        for v in verts.tolist():
            _co, nearest, _dist = kd_all.find(Vector(positions[v]))
            if int(nearest) >= 0:
                lbl = int(sample_loops[int(nearest)])
                votes[lbl] = votes.get(lbl, 0) + 1
        if not votes:
            continue
        chosen = max(votes, key=votes.get)
        if chosen not in loop_kd:
            ids = np.flatnonzero(sample_loops == chosen)
            tree = KDTree(len(ids))
            for idx in ids.tolist():
                tree.insert(Vector(samples[idx]), int(idx))
            tree.balance()
            loop_kd[chosen] = tree
        tree = loop_kd[chosen]
        for v in verts.tolist():
            co, idx, dist = tree.find(Vector(positions[v]))
            if co is None or dist > spacing * 8.0 or int(idx) < 0:
                continue
            positions[v] = (float(co.x), float(co.y), float(co.z))
            nv = sample_normals[int(idx)]
            ln = float(np.linalg.norm(nv))
            if ln > 1e-12:
                normals[v] = nv / ln


def _relax_envelope(
    original: np.ndarray,
    adj_u: np.ndarray,
    adj_v: np.ndarray,
    degree: np.ndarray,
    fixed: np.ndarray,
    iterations: int,
    base: np.ndarray,
    normals: np.ndarray,
    floor: float,
    lam: float = 0.58,
    neighbors: np.ndarray | None = None,
) -> np.ndarray:
    """Relax an offset shell with a radial clearance obstacle (vectorised Laplacian)."""
    pos = np.array(original, dtype=np.float64, copy=True)
    if iterations <= 0:
        return pos
    n = len(pos)
    interior = (~fixed) & (degree > 0)
    deg = np.maximum(degree, 1).astype(np.float64)[:, None]
    ext = np.zeros((n + 1, 3), dtype=np.float64) if neighbors is not None else None
    for _ in range(iterations):
        if neighbors is not None:
            ext[:n] = pos
            avg = ext[neighbors].sum(axis=1) / deg
        else:
            sums = np.zeros_like(pos)
            np.add.at(sums, adj_u, pos[adj_v])
            np.add.at(sums, adj_v, pos[adj_u])
            avg = sums / deg
        nxt = pos + (avg - pos) * lam
        nxt[~interior] = pos[~interior]
        radial = np.sum((nxt - base) * normals, axis=1)
        below = radial < floor
        if np.any(below):
            nxt[below] = base[below] + normals[below] * floor
        pos = nxt
    return pos


def smooth_iterations_for(smoothness: float) -> int:
    t = max(0.0, min(100.0, float(smoothness))) / 100.0
    return int(round(t * t * 140.0))


def clearance_for(fit: float) -> float:
    f = max(0.0, min(100.0, float(fit))) / 100.0
    return 0.0025 + (1.0 - f) * 0.0265


def fit_bezier_curve(points, max_segments: int = 12) -> np.ndarray:
    """Fit a smooth, interpolating chain of cubic Bézier segments to a pen stroke.

    The raw mouse path is arc-length resampled to a small number of knots and
    interpolated with a Catmull-Rom/Hermite tangent rule. A straight two-point stroke
    gives exactly a straight cubic Bézier (its controls sit at one third and two
    thirds of the chord); curved strokes keep their shape with a handful of editable
    control points rather than hundreds of polyline samples.

    Returns an array with shape (segments, 4, 2): [start, control1, control2, end].
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 2:
        return np.zeros((0, 4, 2), dtype=np.float64)
    pts = pts[:, :2]
    # Remove consecutive duplicates before measuring arc length.
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-7
    pts = pts[keep]
    if len(pts) < 2:
        return np.zeros((0, 4, 2), dtype=np.float64)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(step)])
    total = float(s[-1])
    if total < 1e-6:
        return np.zeros((0, 4, 2), dtype=np.float64)
    n_segments = int(max(1, min(max_segments, math.ceil(total / 0.07))))
    knot_s = np.linspace(0.0, total, n_segments + 1)
    knots = np.column_stack(
        [np.interp(knot_s, s, pts[:, 0]), np.interp(knot_s, s, pts[:, 1])]
    )
    h = total / n_segments
    tangents = np.zeros_like(knots)
    tangents[0] = (knots[1] - knots[0]) / h
    tangents[-1] = (knots[-1] - knots[-2]) / h
    if n_segments > 1:
        tangents[1:-1] = (knots[2:] - knots[:-2]) / (2.0 * h)
    segments = np.empty((n_segments, 4, 2), dtype=np.float64)
    for k in range(n_segments):
        segments[k, 0] = knots[k]
        segments[k, 3] = knots[k + 1]
        segments[k, 1] = knots[k] + tangents[k] * (h / 3.0)
        segments[k, 2] = knots[k + 1] - tangents[k + 1] * (h / 3.0)
    return segments


def sample_bezier_segments(segments, samples_per_segment: int = 6) -> np.ndarray:
    """Evaluate cubic Bézier segments into a dense 2D polyline (end-point inclusive)."""
    seg = np.asarray(segments, dtype=np.float64)
    if seg.ndim != 3 or seg.shape[1:] != (4, 2) or len(seg) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    n = max(2, int(samples_per_segment))
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    u = 1.0 - t
    b0 = (u**3)[:, None]
    b1 = (3.0 * u * u * t)[:, None]
    b2 = (3.0 * u * t * t)[:, None]
    b3 = (t**3)[:, None]
    out = (b0 * seg[0, 0] + b1 * seg[0, 1] + b2 * seg[0, 2] + b3 * seg[0, 3])
    for k in range(1, len(seg)):
        out = np.vstack(
            [
                out,
                b0 * seg[k, 0] + b1 * seg[k, 1] + b2 * seg[k, 2] + b3 * seg[k, 3],
            ]
        )
    return np.vstack([out, seg[-1, 3][None, :]])


def mirror_bezier_segments(segments) -> np.ndarray:
    """Mirror cubic Bézier control points across the normalised X=0 symmetry plane."""
    mirrored = np.array(segments, dtype=np.float64, copy=True)
    if mirrored.ndim == 3 and mirrored.shape[1:] == (4, 2):
        mirrored[:, :, 0] *= -1.0
    return mirrored


@dataclass
class SurfaceMesh:
    """Quad-dominant base surface produced by the layered-grid resampler."""

    positions: np.ndarray
    normals: np.ndarray
    faces: list[tuple[int, ...]]
    boundary_edges: np.ndarray
    boundary_loops: int
    cells: int
    spacing: float
    silhouette_caps: int
    adj_u: np.ndarray
    adj_v: np.ndarray
    degree: np.ndarray
    fixed: np.ndarray
    neighbors: np.ndarray
    seam_vertices: np.ndarray


@dataclass
class ArmorGeometry:
    positions: np.ndarray
    faces: list[tuple[int, ...]]
    material_indices: np.ndarray
    triangles: int
    vertices: int
    boundary_edges: int
    boundary_loops: int
    surface_area_m2: float
    volume_m3: float
    outer_triangles: int
    clearance_m: float
    thickness_m: float
    smooth_iterations: int
    inner_surface: bool = True
    rim_faces: bool = True
    quads: int = 0
    topo_cells: int = 0
    topo_spacing: float = 0.0


def _boundary_edges_from_faces(faces, vertex_count: int) -> np.ndarray:
    """Directed boundary edges of an arbitrary polygon mesh (winding preserved)."""
    directed: list[tuple[int, int]] = []
    for face in faces:
        k = len(face)
        for i in range(k):
            a = int(face[i])
            b = int(face[(i + 1) % k])
            if a != b:
                directed.append((a, b))
    if not directed:
        return np.zeros((0, 2), dtype=np.int64)
    arr = np.asarray(directed, dtype=np.int64)
    lo = np.minimum(arr[:, 0], arr[:, 1])
    hi = np.maximum(arr[:, 0], arr[:, 1])
    keys = lo * vertex_count + hi
    _u, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return arr[counts[inv] == 1]


def _polygon_adjacency(faces, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (adj_u, adj_v, degree) for the undirected edge graph of polygon faces."""
    pairs: list[tuple[int, int]] = []
    for face in faces:
        k = len(face)
        for i in range(k):
            a = int(face[i])
            b = int(face[(i + 1) % k])
            if a != b:
                pairs.append((a, b) if a < b else (b, a))
    if not pairs:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(n, dtype=np.int64)
    edges = np.unique(np.asarray(pairs, dtype=np.int64), axis=0)
    degree = np.bincount(edges.reshape(-1), minlength=n)
    return edges[:, 0], edges[:, 1], degree


def _build_neighbor_table(n: int, adj_u: np.ndarray, adj_v: np.ndarray, degree: np.ndarray) -> np.ndarray:
    """Fixed-width neighbour index table (dummy index n for missing slots)."""
    k = int(degree.max()) if n else 0
    nbr = np.full((n, max(1, k)), n, dtype=np.int64)
    src = np.concatenate([adj_u, adj_v])
    dst = np.concatenate([adj_v, adj_u])
    order = np.argsort(src, kind="stable")
    src = src[order]
    dst = dst[order]
    starts = np.cumsum(degree) - degree
    cols = np.arange(len(src), dtype=np.int64) - starts[src]
    nbr[src, cols] = dst
    return nbr


def _dedupe_polygon(poly: list[int]) -> list[int]:
    out: list[int] = []
    for v in poly:
        v = int(v)
        if not out or out[-1] != v:
            out.append(v)
    while len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _interpolate_patch_normal(patch: Patch, face_index: int, loc) -> np.ndarray:
    tri = np.asarray(patch.indices[int(face_index)], dtype=np.int64)
    a, b, c = patch.positions[tri]
    p = np.asarray(loc[:], dtype=np.float64)
    e0 = b - a
    e1 = c - a
    e2 = p - a
    d00 = float(np.dot(e0, e0))
    d01 = float(np.dot(e0, e1))
    d11 = float(np.dot(e1, e1))
    d20 = float(np.dot(e2, e0))
    d21 = float(np.dot(e2, e1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-24:
        out = patch.normals[tri].mean(axis=0)
    else:
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1.0 - v - w
        out = patch.normals[tri[0]] * u + patch.normals[tri[1]] * v + patch.normals[tri[2]] * w
    ln = float(np.linalg.norm(out))
    return out / ln if ln > 1e-12 else np.array((0.0, 0.0, 1.0))


def resample_surface(patch: Patch, grid: RegionGrid | None = None, n_long: int = RETOPO_LONG_SIDE) -> SurfaceMesh:
    """Rebuild clean quad topology instead of keeping the source mesh's triangles.

    A uniform X/Y lattice is ray-cast through the clipped patch. In a normal front
    view a body region has a front and a back hit; those become the two sides of one
    wrap-around surface (the same vertex is shared where a tangent ray has one hit).
    Partially covered cells at the natural silhouette get closing quads; boundaries
    inside the silhouette (the cuts) deliberately stay open. Boundary vertices are
    snapped back to the exact source cut curves so the coarse lattice does not make
    the openings stair-stepped. The source mesh contributes sample positions only;
    every vertex, edge and quad face is newly generated here.
    """
    positions_in = np.asarray(patch.positions, dtype=np.float64)
    indices = np.asarray(patch.indices, dtype=np.int64).reshape(-1, 3)
    if len(positions_in) == 0 or len(indices) == 0:
        raise RegionError("没有甲面落在填充区域里。请调整开口或重新设置起点。")
    n_long = max(12, int(n_long))
    xmin, xmax = float(positions_in[:, 0].min()), float(positions_in[:, 0].max())
    ymin, ymax = float(positions_in[:, 1].min()), float(positions_in[:, 1].max())
    dx, dy = xmax - xmin, ymax - ymin
    if dx < 1e-7 or dy < 1e-7:
        raise RegionError("甲面在正视图里太小，无法重排拓扑。请扩大切割区域。")
    spacing = max(dx, dy) / n_long
    nx = max(3, int(math.ceil(dx / spacing)) + 1)
    ny = max(3, int(math.ceil(dy / spacing)) + 1)
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)

    bvh = BVHTree.FromPolygons(positions_in.tolist(), indices.tolist(), all_triangles=True)
    z_hi = float(positions_in[:, 2].max()) + 0.25

    def cast_layers(x: float, y: float) -> list[tuple[float, np.ndarray]]:
        layers: list[tuple[float, np.ndarray]] = []
        start = z_hi
        for _ in range(6):
            loc, _n, face_index, _dist = bvh.ray_cast(
                Vector((x, y, start)), Vector((0.0, 0.0, -1.0))
            )
            if loc is None:
                break
            z = float(loc.z)
            layers.append((z, _interpolate_patch_normal(patch, int(face_index), loc)))
            start = z - 2.5e-4
        return layers

    hits: dict[tuple[int, int], list[tuple[float, np.ndarray]]] = {}
    for j in range(ny):
        y = float(ys[j])
        for i in range(nx):
            x = float(xs[i])
            layers = cast_layers(x, y)
            if layers:
                hits[(i, j)] = layers

    positions: list[tuple[float, float, float]] = []
    normals: list[np.ndarray] = []
    front: dict[tuple[int, int], int] = {}
    back: dict[tuple[int, int], int] = {}
    for j in range(ny):
        for i in range(nx):
            layers = hits.get((i, j))
            if not layers:
                continue
            f = len(positions)
            positions.append((float(xs[i]), float(ys[j]), layers[0][0]))
            normals.append(layers[0][1])
            front[(i, j)] = f
            if len(layers) >= 2:
                back[(i, j)] = len(positions)
                positions.append((float(xs[i]), float(ys[j]), layers[-1][0]))
                normals.append(layers[-1][1])
            else:
                back[(i, j)] = f

    faces: list[tuple[int, ...]] = []
    front_faces: list[tuple[int, ...]] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            cs = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if all(c in front for c in cs):
                f = tuple(front[c] for c in cs)
                front_faces.append(f)
                faces.append(f)
            if all(c in back for c in cs) and any(front[c] != back[c] for c in cs):
                faces.append(tuple(back[c] for c in reversed(cs)))

    sil_bool = None
    seam_old: set[int] = set()
    if grid is not None and getattr(grid, "silhouette", None) is not None:
        silhouette = grid.silhouette
        sil_bool = np.asarray(silhouette, dtype=bool)

        def inside_silhouette(x: float, y: float) -> bool:
            ci = int(math.floor((x - grid.min_x) / grid.cell))
            ri = int(math.floor((grid.max_y - y) / grid.cell))
            return 0 <= ci < grid.cols and 0 <= ri < grid.rows and bool(silhouette[ri, ci])
    else:
        def inside_silhouette(x: float, y: float) -> bool:
            return False

    front_coord = {v: c for c, v in front.items()}
    caps = 0
    front_boundary = _boundary_edges_from_faces(front_faces, len(positions))
    for a, b in front_boundary.tolist():
        ia, ja = front_coord[a]
        ib, jb = front_coord[b]
        if ia == ib:  # vertical grid edge: cells on its left and right
            adjacent = [(ia - 1, min(ja, jb)), (ia, min(ja, jb))]
        else:  # horizontal grid edge: cells below and above it
            adjacent = [(min(ia, ib), ja - 1), (min(ia, ib), ja)]
        cut_side = False
        for ci, cj in adjacent:
            if not (0 <= ci < nx - 1 and 0 <= cj < ny - 1):
                continue
            corners = [(ci, cj), (ci + 1, cj), (ci + 1, cj + 1), (ci, cj + 1)]
            if all(c in front for c in corners):
                continue  # the populated cell this front boundary edge borders
            missing = [c for c in corners if c not in front]
            # Skip capping only when this edge is a pure cut boundary (all missing
            # lattice nodes are inside the original silhouette). At a cut/silhouette
            # junction the missing set is mixed; leaving that edge uncapped creates a
            # deep front-to-back boundary seam and a huge rim web instead of wrapping
            # the armor around the shoulder. Prefer closing that seam whenever there
            # is any outside-silhouette missing node.
            if all(inside_silhouette(float(xs[c[0]]), float(ys[c[1]])) for c in missing):
                cut_side = True
        if cut_side:
            continue
        # Reverse the front boundary edge and step to the back sheet: this closes
        # the two layers around the natural silhouette while leaving cut loops open.
        ca, cb = front_coord[a], front_coord[b]
        poly = _dedupe_polygon([int(b), int(a), back[ca], back[cb]])
        if len(poly) >= 3 and len(set(poly)) >= 3:
            faces.append(tuple(poly))
            caps += 1

    boundary = _boundary_edges_from_faces(faces, len(positions))

    # Grid corners one cell inside the natural silhouette still make a stair-step
    # outline. Project them onto the exact silhouette contour, then relax their
    # spacing along that contour (project-and-average) so the wrap is a smooth chain
    # rather than independent nearest-point snaps. Depth is re-cast on the source
    # patch after every XY move so the vertices stay on the surface.
    if sil_bool is not None:
        padded = np.pad(sil_bool, 1, constant_values=False)
        contour = sil_bool & ~(
            padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        )
        rr, cc = np.nonzero(contour)
        if len(rr):
            cx = grid.min_x + (cc + 0.5) * grid.cell
            cy = grid.max_y - (rr + 0.5) * grid.cell
            kd_sil = KDTree(len(rr))
            for idx in range(len(rr)):
                kd_sil.insert(Vector((float(cx[idx]), float(cy[idx]), 0.0)), idx)
            kd_sil.balance()
            sil_nodes: dict[tuple[int, int], np.ndarray] = {}
            for (i, j) in front:
                touching_outline = False
                for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= ni < nx and 0 <= nj < ny:
                        if (ni, nj) not in front and not inside_silhouette(float(xs[ni]), float(ys[nj])):
                            touching_outline = True
                    else:
                        touching_outline = True
                if not touching_outline:
                    continue
                co, _idx, _dist = kd_sil.find(Vector((float(xs[i]), float(ys[j]), 0.0)))
                if co is not None:
                    sil_nodes[(i, j)] = np.array([float(co.x), float(co.y)], dtype=np.float64)
            for _ in range(14):
                nxt_nodes: dict[tuple[int, int], np.ndarray] = {}
                for i, j in sil_nodes:
                    p = sil_nodes[(i, j)]
                    nbr = [
                        sil_nodes[c]
                        for c in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                        if c in sil_nodes
                    ]
                    target = p
                    if nbr:
                        target = 0.45 * p + 0.55 * np.mean(nbr, axis=0)
                        co, _idx, _dist = kd_sil.find(Vector((float(target[0]), float(target[1]), 0.0)))
                        if co is not None:
                            target = np.array([float(co.x), float(co.y)], dtype=np.float64)
                    nxt_nodes[(i, j)] = target
                sil_nodes = nxt_nodes
            for (i, j), xy in sil_nodes.items():
                layers = cast_layers(float(xy[0]), float(xy[1]))
                if not layers:
                    continue
                sx, sy = float(xy[0]), float(xy[1])
                fv = front[(i, j)]
                bv = back[(i, j)]
                positions[fv] = (sx, sy, layers[0][0])
                normals[fv] = layers[0][1]
                if bv != fv:
                    positions[bv] = (sx, sy, layers[-1][0])
                    normals[bv] = layers[-1][1]
                seam_old.add(int(fv))
                seam_old.add(int(bv))

    # Pull boundary vertices onto the exact source cut curves (curved Bézier cuts
    # otherwise show the lattice's coarse stair-step boundary).
    if len(boundary):
        source_boundary = extract_boundary_edges(indices, len(positions_in))
        if len(source_boundary):
            ts = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)[:, None]
            sp: list[np.ndarray] = []
            sn: list[np.ndarray] = []
            for a, b in source_boundary.tolist():
                pa, pb = positions_in[a], positions_in[b]
                sp.append(pa[None, :] * (1.0 - ts) + pb[None, :] * ts)
                na, nb = patch.normals[a], patch.normals[b]
                sn.append(na[None, :] * (1.0 - ts) + nb[None, :] * ts)
            samples = np.vstack(sp)
            sample_normals = np.vstack(sn)
            kd = KDTree(len(samples))
            for idx, p in enumerate(samples):
                kd.insert(Vector(p), idx)
            kd.balance()
            sample_loops = np.repeat(
                _edge_component_labels(source_boundary, len(positions_in)), len(ts)
            )
            # Snap each generated boundary loop only to the nearest source loop. A
            # global nearest-point snap can jump between neckline and armhole where
            # the two real loops pass close to each other, producing long spike edges
            # and split loops. Votes from the whole output loop choose the source loop.
            out_loop_labels = _edge_component_labels(boundary, len(positions))
            loop_kd: dict[int, tuple[KDTree, np.ndarray]] = {}
            for out_label in np.unique(out_loop_labels):
                loop_edges = boundary[out_loop_labels == out_label]
                verts = np.unique(loop_edges)
                votes: dict[int, int] = {}
                for v in verts.tolist():
                    _co, nearest, _dist = kd.find(Vector(positions[v]))
                    if int(nearest) >= 0:
                        lbl = int(sample_loops[int(nearest)])
                        votes[lbl] = votes.get(lbl, 0) + 1
                if not votes:
                    continue
                chosen = max(votes, key=votes.get)
                if chosen not in loop_kd:
                    ids = np.flatnonzero(sample_loops == chosen)
                    tree = KDTree(len(ids))
                    for idx in ids.tolist():
                        tree.insert(Vector(samples[idx]), int(idx))
                    tree.balance()
                    loop_kd[chosen] = (tree, ids)
                tree, _ids = loop_kd[chosen]
                for v in verts.tolist():
                    co, idx, dist = tree.find(Vector(positions[v]))
                    if co is None or dist > spacing * 2.8 or int(idx) < 0:
                        continue
                    positions[v] = (float(co.x), float(co.y), float(co.z))
                    nv = sample_normals[int(idx)]
                    ln = float(np.linalg.norm(nv))
                    if ln > 1e-12:
                        normals[v] = nv / ln

    pos_arr = np.asarray(positions, dtype=np.float64)
    nrm_arr = np.asarray(normals, dtype=np.float64)

    # Snapping the front/back layers to the silhouette contour can make their two
    # vertices coincide (a tangent ray has one hit). Weld those duplicates and collapse
    # the zero-width cap quads to triangles; without this step the outline shows
    # overlapping double layers / tiny saw-tooth faces.
    tol = max(1e-6, spacing * 0.0015)
    keys = np.round(pos_arr / tol).astype(np.int64)
    _uniq, first_idx, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    welded_inverse = None
    if len(_uniq) < len(pos_arr):
        new_pos = pos_arr[first_idx]
        new_nrm = np.zeros((len(first_idx), 3), dtype=np.float64)
        np.add.at(new_nrm, inverse, nrm_arr)
        lengths = np.linalg.norm(new_nrm, axis=1)
        nonzero = lengths > 1e-12
        new_nrm[nonzero] /= lengths[nonzero, None]
        new_faces: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        for f in faces:
            remapped: list[int] = []
            for v in f:
                w = int(inverse[int(v)])
                if not remapped or remapped[-1] != w:
                    remapped.append(w)
            if len(remapped) > 1 and remapped[0] == remapped[-1]:
                remapped.pop()
            if len(remapped) < 3 or len(set(remapped)) < 3:
                continue
            canon = tuple(sorted(remapped))
            if canon in seen:
                continue
            seen.add(canon)
            new_faces.append(tuple(remapped))
        pos_arr = new_pos
        nrm_arr = new_nrm
        faces = new_faces
        boundary = _boundary_edges_from_faces(faces, len(pos_arr))
        welded_inverse = inverse

    # The cut boundary of a coarse lattice can pinch into a handful of tiny extra
    # islands (e.g. the tip of an armhole whose opening is narrower than one cell).
    # Fill those spurious tiny holes until the generated surface has the same number
    # of boundary loops as the source patch; legitimate cut loops stay open.
    source_loop_edges = extract_boundary_edges(indices, len(positions_in))
    source_loop_count = (
        _count_boundary_loops(source_loop_edges, len(positions_in)) if len(source_loop_edges) else 0
    )
    for _fill_guard in range(16):
        if len(boundary) == 0:
            break
        loop_labels = _edge_component_labels(boundary, len(pos_arr))
        groups: dict[int, list[tuple[int, int]]] = {}
        for edge, lbl in zip(boundary.tolist(), loop_labels.tolist()):
            groups.setdefault(int(lbl), []).append((int(edge[0]), int(edge[1])))
        if len(groups) <= source_loop_count:
            break
        # Fill the smallest extra loop first.
        smallest = min(groups.values(), key=lambda g: len({v for ab in g for v in ab}))
        next_map = {a: b for a, b in smallest}
        start = smallest[0][0]
        order = [start]
        cursor = next_map[start]
        while cursor != start and cursor in next_map and len(order) <= len(smallest) + 1:
            order.append(cursor)
            cursor = next_map[cursor]
        if cursor != start or len(order) < 3:
            break
        faces.append(tuple(reversed(order)))
        boundary = _boundary_edges_from_faces(faces, len(pos_arr))

    adj_u, adj_v, degree = _polygon_adjacency(faces, len(pos_arr))
    seam_mask = np.zeros(len(pos_arr), dtype=bool)
    if seam_old:
        seam_ids = np.asarray(sorted(seam_old), dtype=np.int64)
        if welded_inverse is not None:
            seam_ids = welded_inverse[seam_ids]
        seam_mask[np.unique(seam_ids)] = True
        # Pre-relax the contour seam in base surface space; the obstacle-clamped shell
        # smoother cannot move these vertices through the clearance floor, so without
        # this step the coarse lattice would leave a saw-tooth silhouette.
        for _ in range(8):
            sums = np.zeros_like(pos_arr)
            np.add.at(sums, adj_u, pos_arr[adj_v])
            np.add.at(sums, adj_v, pos_arr[adj_u])
            avg = sums / np.maximum(degree, 1)[:, None]
            pos_arr[seam_mask] = 0.55 * pos_arr[seam_mask] + 0.45 * avg[seam_mask]
    fixed = np.zeros(len(pos_arr), dtype=bool)
    if len(boundary):
        fixed[boundary.reshape(-1)] = True
    return SurfaceMesh(
        positions=pos_arr,
        normals=nrm_arr,
        faces=faces,
        boundary_edges=boundary,
        boundary_loops=_count_boundary_loops(boundary, len(pos_arr)) if len(boundary) else 0,
        cells=nx * ny,
        spacing=spacing,
        silhouette_caps=caps,
        adj_u=adj_u,
        adj_v=adj_v,
        degree=degree,
        fixed=fixed,
        neighbors=_build_neighbor_table(len(pos_arr), adj_u, adj_v, degree),
        seam_vertices=seam_mask,
    )


def resample_surface_radial(
    patch: Patch,
    grid: RegionGrid | None = None,
    rows: int = 40,
    angular_density: float = 1.05,
) -> SurfaceMesh:
    """Quad-wrap resampler for torso-like regions (replaces the silhouette cap seam).

    A front/back layered heightfield has to invent a flat cap where the projected
    silhouette ends, which on real shoulders becomes a fold-prone band. This variant
    instead advances rays from a vertical axis inside the body, so the resulting
    (angle, height) quad grid closes naturally around the body. Boundary loops are
    then snapped to the exact cut curves. It is intended for armor that wraps around
    an upright body and is only accepted by :func:`retopologize_surface` when its loop
    count matches the source patch; off-axis or open-sided regions use the layered
    fallback instead.
    """
    positions_in = np.asarray(patch.positions, dtype=np.float64)
    indices = np.asarray(patch.indices, dtype=np.int64).reshape(-1, 3)
    if len(positions_in) == 0 or len(indices) == 0:
        raise RegionError("没有甲面落在填充区域里。请调整开口或重新设置起点。")
    xmin, xmax = float(positions_in[:, 0].min()), float(positions_in[:, 0].max())
    ymin, ymax = float(positions_in[:, 1].min()), float(positions_in[:, 1].max())
    zmin, zmax = float(positions_in[:, 2].min()), float(positions_in[:, 2].max())
    dy = ymax - ymin
    if dy < 1e-7:
        raise RegionError("甲面在正视图里太小，无法重排拓扑。请扩大切割区域。")
    rows = max(12, int(rows))
    spacing = dy / rows
    circumference = math.pi * ((xmax - xmin) + (zmax - zmin)) * 0.5
    ntheta = int(round(circumference / spacing * angular_density))
    ntheta = max(48, min(192, ntheta))
    ny = rows + 1
    ys = np.linspace(ymin, ymax, ny)
    thetas = np.linspace(0.0, 2.0 * math.pi, ntheta, endpoint=False)
    axis_x = (xmin + xmax) * 0.5
    axis_z = (zmin + zmax) * 0.5
    bvh = BVHTree.FromPolygons(positions_in.tolist(), indices.tolist(), all_triangles=True)
    vid: dict[tuple[int, int], int] = {}
    pos: list[tuple[float, float, float]] = []
    nrm: list[np.ndarray] = []
    for j in range(ny):
        y = float(ys[j])
        for i in range(ntheta):
            th = float(thetas[i])
            loc, _n, fi, _dist = bvh.ray_cast(
                Vector((axis_x, y, axis_z)),
                Vector((math.cos(th), 0.0, math.sin(th))),
                max(0.5, (xmax - xmin + zmax - zmin)),
            )
            if loc is None:
                continue
            vid[(j, i)] = len(pos)
            pos.append((float(loc.x), y, float(loc.z)))
            nrm.append(_interpolate_patch_normal(patch, int(fi), loc))
    faces: list[tuple[int, ...]] = []
    for j in range(ny - 1):
        for i in range(ntheta):
            i2 = (i + 1) % ntheta
            cs = [(j, i), (j, i2), (j + 1, i2), (j + 1, i)]
            if all(c in vid for c in cs):
                faces.append((vid[cs[0]], vid[cs[3]], vid[cs[2]], vid[cs[1]]))
    if len(faces) < 24:
        raise RegionError("放射重排覆盖不足，改用分层重排。")
    pos_arr = np.asarray(pos, dtype=np.float64)
    nrm_arr = np.asarray(nrm, dtype=np.float64)
    boundary = _boundary_edges_from_faces(faces, len(pos_arr))
    _snap_boundary_to_source(pos_arr, nrm_arr, boundary, patch, spacing)
    # Use normals recomputed from the new (coarser) quad grid for offsetting. Source
    # normals carry the high-frequency sternum / abdominal creases; offsetting a whole
    # plate along those sharp normals folds the new surface at concave centers. Mesh
    # normals average the same features over the new edge length, which is the
    # expected behaviour of a retopologized armor surface.
    tri_parts: list[tuple[int, int, int]] = []
    for face in faces:
        f0 = int(face[0])
        for k in range(1, len(face) - 1):
            tri_parts.append((f0, int(face[k]), int(face[k + 1])))
    if tri_parts:
        nrm_arr = compute_vertex_normals(pos_arr, np.asarray(tri_parts, dtype=np.int64))
    adj_u, adj_v, degree = _polygon_adjacency(faces, len(pos_arr))
    fixed = np.zeros(len(pos_arr), dtype=bool)
    if len(boundary):
        fixed[boundary.reshape(-1)] = True
    return SurfaceMesh(
        positions=pos_arr,
        normals=nrm_arr,
        faces=faces,
        boundary_edges=boundary,
        boundary_loops=_count_boundary_loops(boundary, len(pos_arr)) if len(boundary) else 0,
        cells=ntheta * ny,
        spacing=spacing,
        silhouette_caps=0,
        adj_u=adj_u,
        adj_v=adj_v,
        degree=degree,
        fixed=fixed,
        neighbors=_build_neighbor_table(len(pos_arr), adj_u, adj_v, degree),
        seam_vertices=np.zeros(len(pos_arr), dtype=bool),
    )


def retopologize_surface(patch: Patch, grid: RegionGrid | None = None) -> SurfaceMesh:
    """Pick the cleanest valid quad parameterization for the current armor region."""
    if grid is not None and getattr(grid, "silhouette", None) is not None:
        try:
            radial = resample_surface_radial(patch, grid)
            src_edges = extract_boundary_edges(
                np.asarray(patch.indices, dtype=np.int64), len(patch.positions)
            )
            src_loops = (
                _count_boundary_loops(src_edges, len(patch.positions)) if len(src_edges) else 0
            )
            if radial.boundary_loops == src_loops and len(radial.faces) >= 24:
                return radial
        except Exception:
            pass
    return resample_surface(patch, grid=grid)


def _polygon_metrics(verts: np.ndarray, faces: list[tuple[int, ...]]) -> tuple[float, float]:
    """Return (total area, signed volume) for an arbitrary polygon mesh."""
    if not faces:
        return 0.0, 0.0
    tri_parts: list[tuple[int, int, int]] = []
    for face in faces:
        f0 = int(face[0])
        for k in range(1, len(face) - 1):
            tri_parts.append((f0, int(face[k]), int(face[k + 1])))
    tri = np.asarray(tri_parts, dtype=np.int64)
    p0 = verts[tri[:, 0]]
    p1 = verts[tri[:, 1]]
    p2 = verts[tri[:, 2]]
    area = float(np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum() * 0.5)
    signed = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)
    return area, signed


def build_armor_geometry(
    source,
    clearance_m: float,
    thickness_m: float,
    smooth_iterations: int,
    inner_surface: bool = True,
    rim_faces: bool = True,
    grid: RegionGrid | None = None,
    n_long: int = RETOPO_LONG_SIDE,
) -> ArmorGeometry:
    """Build the armor shell from a freshly remeshed, quad-dominant surface.

    ``source`` may be a SurfaceMesh (the cached result of :func:`resample_surface`) or
    a raw Patch for compatibility; the latter is resampled first. ``inner_surface`` and
    ``rim_faces`` let the user choose outer+inner+rim, two loose surfaces, or a
    single-layer outer shell. Rim faces are only meaningful when an inner surface
    exists and are ignored otherwise.
    """
    if isinstance(source, Patch):
        surface = resample_surface(source, grid=grid, n_long=n_long)
    else:
        surface = source
    pos = np.asarray(surface.positions, dtype=np.float64)
    nrm = np.asarray(surface.normals, dtype=np.float64)
    faces = [tuple(int(v) for v in f) for f in surface.faces]
    n = len(pos)
    boundary = np.asarray(surface.boundary_edges, dtype=np.int64).reshape(-1, 2)
    if n == 0 or not faces:
        raise RegionError("没有甲面落在填充区域里。请调整开口或重新设置起点。")

    outer_r = clearance_m + thickness_m
    inner_r = clearance_m

    adj_u, adj_v, degree = surface.adj_u, surface.adj_v, surface.degree
    fixed = surface.fixed
    if smooth_iterations > 0:
        # Fair the base skin before offsetting. Smoothing the already-offset shell
        # with a hard clearance floor folds at sharp concavities (sternum, abdominal
        # groove) because normals swing strongly across those creases. Fairing the
        # base surface first, clamping each vertex so it cannot move inward past the
        # source surface, then recomputing normals gives a moulded plate: bulges are
        # bridged and no vertex sinks into the body. Cut-boundary vertices stay fixed.
        base = pos.copy()
        orig_nrm = nrm
        deg = np.maximum(degree, 1).astype(np.float64)[:, None]
        ext = np.zeros((n + 1, 3), dtype=np.float64)
        interior = ~fixed
        for _ in range(smooth_iterations):
            ext[:n] = base
            avg = ext[surface.neighbors].sum(axis=1) / deg
            nxt = base + (avg - base) * 0.58
            nxt[~interior] = base[~interior]
            radial = np.einsum("ij,ij->i", nxt - pos, orig_nrm)
            below = radial < 0.0
            if np.any(below):
                nxt[below] = pos[below]
            base = nxt
        tri_parts: list[tuple[int, int, int]] = []
        for face in faces:
            f0 = face[0]
            for k in range(1, len(face) - 1):
                tri_parts.append((f0, face[k], face[k + 1]))
        if tri_parts:
            nrm = compute_vertex_normals(base, np.asarray(tri_parts, dtype=np.int64))
            nrm[fixed] = orig_nrm[fixed]  # keep exact offset on cut boundaries
        pos = base

    outer = pos + nrm * outer_r
    inner = pos + nrm * inner_r if inner_surface else None

    out_faces: list[tuple[int, ...]] = list(faces)
    mat_idx: list[int] = [0] * len(faces)
    if inner_surface:
        out_faces.extend(tuple(n + v for v in reversed(f)) for f in faces)
        mat_idx.extend([1] * len(faces))
        if rim_faces and len(boundary):
            out_faces.extend((int(a), n + int(a), n + int(b), int(b)) for a, b in boundary.tolist())
            mat_idx.extend([0] * len(boundary))

    verts = np.vstack([outer, inner]) if inner is not None else outer
    closed = bool(inner_surface and rim_faces)
    if closed:
        final_boundary_count = 0
    elif inner_surface:
        final_boundary_count = int(len(boundary) * 2)
    else:
        final_boundary_count = int(len(boundary))
    area, signed = _polygon_metrics(verts, out_faces)
    if closed and signed < 0.0:
        out_faces = [tuple(reversed(f)) for f in out_faces]
        signed = -signed

    triangles = sum(len(f) - 2 for f in out_faces)
    quads = sum(1 for f in out_faces if len(f) == 4)
    outer_triangles = sum(len(f) - 2 for f in faces)
    return ArmorGeometry(
        positions=verts,
        faces=out_faces,
        material_indices=np.asarray(mat_idx, dtype=np.int32),
        triangles=triangles,
        vertices=len(verts),
        boundary_edges=final_boundary_count,
        boundary_loops=int(surface.boundary_loops),
        surface_area_m2=area,
        volume_m3=abs(signed) if closed else 0.0,
        outer_triangles=outer_triangles,
        clearance_m=clearance_m,
        thickness_m=thickness_m,
        smooth_iterations=smooth_iterations,
        inner_surface=bool(inner_surface),
        rim_faces=bool(rim_faces and inner_surface),
        quads=quads,
        topo_cells=int(surface.cells),
        topo_spacing=float(surface.spacing),
    )
