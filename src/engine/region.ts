import type { Opening, RegionError } from '../types';

export interface RegionInput {
  positions: Float32Array;
  indices: Uint32Array;
  openings: Opening[];
  /** Fill seed in world/welded-model metres. If omitted, a seed inside the marks is used. */
  seed: { x: number; y: number } | null;
  /** Width of the opening cut in metres. */
  strokeWidthM: number;
  /** Complete every cut endpoint through the silhouette (default, same as the Blender add-on). */
  autoExtend?: boolean;
}

export interface RegionGrid {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  cell: number;
  cols: number;
  rows: number;
  silhouette: Uint8Array;
  barriers: Uint8Array;
  mask: Uint8Array;
  /** Signed distance to the mask edge, in grid cells. Positive = inside the armour region. */
  sdf: Float32Array;
  seedCol: number;
  seedRow: number;
  seedAuto: boolean;
  areaM2: number;
  silhouetteCells: number;
}

export type RegionBuildResult =
  | { ok: true; grid: RegionGrid; scalar: Float32Array }
  | { ok: false; error: RegionError };

const SQRT2 = Math.SQRT2;

function cellIndex(cols: number, c: number, r: number): number {
  return r * cols + c;
}

/**
 * Union of every target triangle projected along Z, in the front orthographic view.
 * The projection is deliberately view-independent: openings, silhouette and fill all live
 * in the same X/Y drafting plane, which keeps the result deterministic regardless of zoom.
 */
export function rasterizeSilhouette(
  positions: Float32Array,
  indices: Uint32Array,
  cols: number,
  rows: number,
  minX: number,
  maxY: number,
  cell: number,
): Uint8Array {
  const mask = new Uint8Array(cols * rows);

  for (let t = 0; t < indices.length; t += 3) {
    const ia = indices[t] * 3;
    const ib = indices[t + 1] * 3;
    const ic = indices[t + 2] * 3;
    const ax = (positions[ia] - minX) / cell - 0.5;
    const ay = (maxY - positions[ia + 1]) / cell - 0.5;
    const bx = (positions[ib] - minX) / cell - 0.5;
    const by = (maxY - positions[ib + 1]) / cell - 0.5;
    const cx = (positions[ic] - minX) / cell - 0.5;
    const cy = (maxY - positions[ic + 1]) / cell - 0.5;

    const den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(den) < 1e-9) continue;
    const invDen = 1 / den;

    const c0 = Math.max(0, Math.floor(Math.min(ax, bx, cx)));
    const c1 = Math.min(cols - 1, Math.ceil(Math.max(ax, bx, cx)));
    const r0 = Math.max(0, Math.floor(Math.min(ay, by, cy)));
    const r1 = Math.min(rows - 1, Math.ceil(Math.max(ay, by, cy)));
    const eps = -1e-7;

    for (let r = r0; r <= r1; r++) {
      const py = r + 0.5;
      for (let c = c0; c <= c1; c++) {
        const px = c + 0.5;
        const w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * invDen;
        if (w0 < eps) continue;
        const w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * invDen;
        if (w1 < eps) continue;
        if (w0 + w1 > 1 + 1e-6) continue;
        mask[cellIndex(cols, c, r)] = 1;
      }
    }
  }

  return mask;
}

function drawDisc(
  barriers: Uint8Array,
  cols: number,
  rows: number,
  cx: number,
  cy: number,
  radius: number,
): void {
  const r2 = radius * radius;
  const c0 = Math.max(0, Math.floor(cx - radius));
  const c1 = Math.min(cols - 1, Math.ceil(cx + radius));
  const r0 = Math.max(0, Math.floor(cy - radius));
  const r1 = Math.min(rows - 1, Math.ceil(cy + radius));
  for (let r = r0; r <= r1; r++) {
    const dy = r + 0.5 - cy;
    const dy2 = dy * dy;
    for (let c = c0; c <= c1; c++) {
      const dx = c + 0.5 - cx;
      if (dx * dx + dy2 <= r2) barriers[r * cols + c] = 1;
    }
  }
}

function drawSegment(
  barriers: Uint8Array,
  cols: number,
  rows: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
): void {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  const steps = Math.max(1, Math.ceil(len / 0.45));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    drawDisc(barriers, cols, rows, x0 + dx * t, y0 + dy * t, radius);
  }
}

const DOMAIN_GROW = 5;

function nearestCellPoint(
  cells: number[],
  cols: number,
  px: number,
  py: number,
): [dx: number, dy: number, dist: number] | null {
  let best = Infinity;
  let bx = 0;
  let by = 0;
  for (let i = 0; i < cells.length; i++) {
    const idx = cells[i];
    const c = idx % cols;
    const r = (idx - c) / cols;
    const dx = c + 0.5 - px;
    const dy = r + 0.5 - py;
    const d2 = dx * dx + dy * dy;
    if (d2 < best) {
      best = d2;
      bx = dx;
      by = dy;
    }
  }
  return Number.isFinite(best) ? [bx, by, Math.sqrt(best)] : null;
}

/**
 * Complete one freehand cut endpoint so it passes through the silhouette.
 * Mirrors the Blender add-on: an endpoint inside the outline aims at the nearest
 * outside cell (crossing the grown flood-fill band); one already outside continues
 * radially away from the nearest silhouette cell. No near-outline-only heuristic.
 */
function extendEndpointToPassThrough(
  silhouette: Uint8Array,
  insideCells: number[],
  outsideCells: number[],
  cols: number,
  rows: number,
  px: number,
  py: number,
  radius: number,
): [number, number] {
  const ci = Math.floor(px);
  const ri = Math.floor(py);
  const inGrid = ci >= 0 && ci < cols && ri >= 0 && ri < rows;
  const isInside = inGrid && silhouette[ri * cols + ci] !== 0;
  let dx = 0;
  let dy = 0;
  let reach = 0;
  if (isInside) {
    const near = nearestCellPoint(outsideCells, cols, px, py);
    if (!near || near[2] < 1e-9) return [px, py];
    dx = near[0];
    dy = near[1];
    reach = near[2] + DOMAIN_GROW + radius + 2.5;
  } else {
    const near = nearestCellPoint(insideCells, cols, px, py);
    if (!near || near[2] < 1e-9) return [px, py];
    dx = -near[0];
    dy = -near[1];
    reach = DOMAIN_GROW + radius + 3.0;
  }
  const norm = Math.hypot(dx, dy);
  if (norm < 1e-9) return [px, py];
  return [px + (dx / norm) * reach, py + (dy / norm) * reach];
}

export function rasterizeOpenings(
  openings: Opening[],
  silhouette: Uint8Array,
  cols: number,
  rows: number,
  minX: number,
  maxY: number,
  cell: number,
  strokeWidthM: number,
  autoExtend = true,
): Uint8Array {
  const barriers = new Uint8Array(cols * rows);
  const radius = strokeWidthM / (2 * cell) + 0.35;
  const insideCells: number[] = [];
  const outsideCells: number[] = [];
  for (let i = 0; i < silhouette.length; i++) {
    if (silhouette[i]) insideCells.push(i);
    else outsideCells.push(i);
  }
  for (const opening of openings) {
    if (!opening.enabled || opening.points.length < 2) continue;
    const pts = opening.points.map((p) => [
      (p[0] - minX) / cell,
      (maxY - p[1]) / cell,
    ] as [number, number]);
    const path = pts.slice();
    if (autoExtend) {
      const start = extendEndpointToPassThrough(
        silhouette,
        insideCells,
        outsideCells,
        cols,
        rows,
        pts[0][0],
        pts[0][1],
        radius,
      );
      if (Math.hypot(start[0] - pts[0][0], start[1] - pts[0][1]) > 1e-8) path.unshift(start);
      const end = extendEndpointToPassThrough(
        silhouette,
        insideCells,
        outsideCells,
        cols,
        rows,
        pts[pts.length - 1][0],
        pts[pts.length - 1][1],
        radius,
      );
      if (Math.hypot(end[0] - pts[pts.length - 1][0], end[1] - pts[pts.length - 1][1]) > 1e-8) {
        path.push(end);
      }
    }
    for (let i = 0; i < path.length - 1; i++) {
      drawSegment(
        barriers,
        cols,
        rows,
        path[i][0],
        path[i][1],
        path[i + 1][0],
        path[i + 1][1],
        radius,
      );
    }
  }
  return barriers;
}

function nearestValidCell(
  cols: number,
  rows: number,
  mask: Uint8Array,
  barriers: Uint8Array,
  col: number,
  row: number,
  maxRadius: number,
): { col: number; row: number } | null {
  const cc = Math.max(0, Math.min(cols - 1, Math.round(col)));
  const rr = Math.max(0, Math.min(rows - 1, Math.round(row)));
  if (mask[rr * cols + cc] && !barriers[rr * cols + cc]) return { col: cc, row: rr };

  for (let rad = 2; rad <= maxRadius; rad += 2) {
    const c0 = Math.max(0, cc - rad);
    const c1 = Math.min(cols - 1, cc + rad);
    const r0 = Math.max(0, rr - rad);
    const r1 = Math.min(rows - 1, rr + rad);
    let bestOnRing: { col: number; row: number; d2: number } | null = null;
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const onRing = c === c0 || c === c1 || r === r0 || r === r1;
        if (!onRing) continue;
        const idx = r * cols + c;
        if (!mask[idx] || barriers[idx]) continue;
        const d2 = (c - cc) * (c - cc) + (r - rr) * (r - rr);
        if (!bestOnRing || d2 < bestOnRing.d2) bestOnRing = { col: c, row: r, d2 };
      }
    }
    if (bestOnRing) return { col: bestOnRing.col, row: bestOnRing.row };
  }
  return null;
}

/**
 * Grow the silhouette by a few cells. Flood fill then runs on this grown domain, so the
 * mask boundary along a body silhouette lies *outside* the model. That is what lets the
 * front and back shells meet around the flank instead of leaving a hairline slit there.
 * Openings still bound the domain because their ends are extended through this band.
 */
export function dilateMask(mask: Uint8Array, cols: number, rows: number, radius: number): Uint8Array {
  let current = new Uint8Array(mask);
  for (let step = 0; step < radius; step++) {
    const next = new Uint8Array(current);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        if (current[idx]) {
          if (c > 0) next[idx - 1] = 1;
          if (c + 1 < cols) next[idx + 1] = 1;
          if (r > 0) next[idx - cols] = 1;
          if (r + 1 < rows) next[idx + cols] = 1;
        }
      }
    }
    current = next;
  }
  return current;
}

function floodFill(
  cols: number,
  rows: number,
  silhouette: Uint8Array,
  barriers: Uint8Array,
  seedCol: number,
  seedRow: number,
): { mask: Uint8Array; area: number } {
  const N = cols * rows;
  const mask = new Uint8Array(N);
  const queue = new Int32Array(N);
  let head = 0;
  let tail = 0;
  const start = seedRow * cols + seedCol;
  mask[start] = 1;
  queue[tail++] = start;
  let area = 0;

  while (head < tail) {
    const idx = queue[head++];
    area++;
    const r = (idx / cols) | 0;
    const c = idx - r * cols;

    if (c > 0) {
      const n = idx - 1;
      if (!mask[n] && silhouette[n] && !barriers[n]) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (c + 1 < cols) {
      const n = idx + 1;
      if (!mask[n] && silhouette[n] && !barriers[n]) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (r > 0) {
      const n = idx - cols;
      if (!mask[n] && silhouette[n] && !barriers[n]) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
    if (r + 1 < rows) {
      const n = idx + cols;
      if (!mask[n] && silhouette[n] && !barriers[n]) {
        mask[n] = 1;
        queue[tail++] = n;
      }
    }
  }

  return { mask, area };
}

function chamferDistance(inside: Uint8Array, zeroWhen: number): Float32Array {
  const N = inside.length;
  const d = new Float32Array(N);
  const INF = 1e9;
  for (let i = 0; i < N; i++) d[i] = inside[i] === zeroWhen ? 0 : INF;
  return d;
}

/** Two-pass 8-neighbour chamfer distance to cells whose value is zeroWhen. */
function runChamferPasses(d: Float32Array, cols: number, rows: number): void {
  const straight = 1;
  const diagonal = SQRT2;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      let v = d[i];
      if (v === 0) continue;
      if (c > 0 && d[i - 1] + straight < v) v = d[i - 1] + straight;
      if (r > 0) {
        const up = i - cols;
        if (d[up] + straight < v) v = d[up] + straight;
        if (c > 0 && d[up - 1] + diagonal < v) v = d[up - 1] + diagonal;
        if (c + 1 < cols && d[up + 1] + diagonal < v) v = d[up + 1] + diagonal;
      }
      d[i] = v;
    }
  }
  for (let r = rows - 1; r >= 0; r--) {
    for (let c = cols - 1; c >= 0; c--) {
      const i = r * cols + c;
      let v = d[i];
      if (v === 0) continue;
      if (c + 1 < cols && d[i + 1] + straight < v) v = d[i + 1] + straight;
      if (r + 1 < rows) {
        const down = i + cols;
        if (d[down] + straight < v) v = d[down] + straight;
        if (c > 0 && d[down - 1] + diagonal < v) v = d[down - 1] + diagonal;
        if (c + 1 < cols && d[down + 1] + diagonal < v) v = d[down + 1] + diagonal;
      }
      d[i] = v;
    }
  }
}

/**
 * Signed distance in cell units. The zero crossing sits between the last inside cell and
 * the first outside cell; bilinear sampling + triangle clipping turns the pixel mask into
 * a smooth polyline boundary on the actual mesh.
 */
export function signedDistanceField(mask: Uint8Array, cols: number, rows: number): Float32Array {
  const insideDist = chamferDistance(mask, 0);
  runChamferPasses(insideDist, cols, rows);
  const outsideDist = chamferDistance(mask, 1);
  runChamferPasses(outsideDist, cols, rows);
  const out = new Float32Array(mask.length);
  for (let i = 0; i < out.length; i++) out[i] = insideDist[i] - outsideDist[i] + 0.5;
  return out;
}

export function sampleGridBilinear(grid: RegionGrid, x: number, y: number): number {
  const gx = (x - grid.minX) / grid.cell - 0.5;
  const gy = (grid.maxY - y) / grid.cell - 0.5;
  const c0 = Math.max(0, Math.min(grid.cols - 2, Math.floor(gx)));
  const r0 = Math.max(0, Math.min(grid.rows - 2, Math.floor(gy)));
  const fx = Math.max(0, Math.min(1, gx - c0));
  const fy = Math.max(0, Math.min(1, gy - r0));
  const i00 = r0 * grid.cols + c0;
  const s = grid.sdf;
  const a = s[i00] * (1 - fx) + s[i00 + 1] * fx;
  const b = s[i00 + grid.cols] * (1 - fx) + s[i00 + grid.cols + 1] * fx;
  return a * (1 - fy) + b * fy;
}

/**
 * Compute the armour region in the front drafting plane.
 *
 * Openings are walls. The silhouette is the outer wall. Flood fill from a seed produces
 * the connected torso-shaped region; the back is covered by the same XY region, so a
 * front-half opening stroke automatically becomes a closed opening around the body.
 */
export function solveRegion(input: RegionInput): RegionBuildResult {
  const { positions, indices, openings, seed, strokeWidthM, autoExtend = true } = input;
  const usable = openings.filter((o) => o.enabled && o.points.length >= 2);
  if (usable.length === 0) {
    return {
      ok: false,
      error: { code: 'no-marks', message: '先画出至少一条切割线（开口），再生成铠甲。' },
    };
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  if (!Number.isFinite(minX)) {
    return { ok: false, error: { code: 'empty', message: '制作对象没有可用的几何表面。' } };
  }

  const margin = Math.max(strokeWidthM * 3, 0.035);
  const width = maxX - minX + margin * 2;
  const height = maxY - minY + margin * 2;
  const cell = Math.max(0.0015, Math.max(width, height) / 920);
  const cols = Math.max(16, Math.ceil(width / cell));
  const rows = Math.max(16, Math.ceil(height / cell));
  const gridMinX = minX - margin;
  const gridMaxY = maxY + margin;

  const silhouette = rasterizeSilhouette(positions, indices, cols, rows, gridMinX, gridMaxY, cell);
  let silhouetteCells = 0;
  for (let i = 0; i < silhouette.length; i++) silhouetteCells += silhouette[i];

  const barriers = rasterizeOpenings(
    openings,
    silhouette,
    cols,
    rows,
    gridMinX,
    gridMaxY,
    cell,
    strokeWidthM,
    autoExtend,
  );
  const domain = dilateMask(silhouette, cols, rows, 5);

  let seedAuto = false;
  let seedCol: number;
  let seedRow: number;
  if (seed) {
    seedCol = Math.round((seed.x - gridMinX) / cell - 0.5);
    seedRow = Math.round((gridMaxY - seed.y) / cell - 0.5);
  } else {
    seedAuto = true;
    let sx = 0;
    let sy = 0;
    let count = 0;
    for (const o of usable) {
      for (const p of o.points) {
        sx += p[0];
        sy += p[1];
        count++;
      }
    }
    sx /= Math.max(1, count);
    sy /= Math.max(1, count);
    seedCol = Math.round((sx - gridMinX) / cell - 0.5);
    seedRow = Math.round((gridMaxY - sy) / cell - 0.5);
  }

  if (seed && (seedCol < 0 || seedRow < 0 || seedCol >= cols || seedRow >= rows)) {
    return {
      ok: false,
      error: {
        code: 'no-seed',
        message: '起点落在模型之外。请切到切面笔，按住 Shift 在甲片区域内单击。',
      },
    };
  }

  const resolved = nearestValidCell(
    cols,
    rows,
    domain,
    barriers,
    seedCol,
    seedRow,
    seed ? 24 : Math.max(cols, rows),
  );
  if (!resolved) {
    return {
      ok: false,
      error: {
        code: 'no-seed',
        message: seed
          ? '起点落在模型之外。请切到切面笔，按住 Shift 在甲片区域内单击。'
          : '没有找到可以填充的区域。请补充切割线，或按住 Shift 在胸口单击设置起点。',
      },
    };
  }

  // "Flip" on a cut line keeps the opposite side of that line. We first find the
  // normal (seed-side) component for each flipped cut on its own, then subtract
  // those side masks from the domain and continue from the nearest remaining
  // region. Unflipped solves take exactly the same path as before.
  let solveDomain = domain;
  let startCol = resolved.col;
  let startRow = resolved.row;
  const flipped = usable.filter((opening) => opening.flip);
  if (flipped.length > 0) {
    solveDomain = domain.slice();
    for (const cut of flipped) {
      const cutOnly = rasterizeOpenings(
        [cut],
        silhouette,
        cols,
        rows,
        gridMinX,
        gridMaxY,
        cell,
        strokeWidthM,
        autoExtend,
      );
      const side = floodFill(cols, rows, domain, cutOnly, resolved.col, resolved.row).mask;
      for (let i = 0; i < solveDomain.length; i++) if (side[i]) solveDomain[i] = 0;
    }
    const alternate = nearestValidCell(
      cols,
      rows,
      solveDomain,
      barriers,
      resolved.col,
      resolved.row,
      Math.max(cols, rows),
    );
    if (!alternate) {
      return {
        ok: false,
        error: {
          code: 'empty',
          message:
            '按当前翻转设置没有留下可填充的区域。请取消翻转，或在切面笔里按住 Shift 给这个部件换一个填充起点。',
        },
      };
    }
    startCol = alternate.col;
    startRow = alternate.row;
  }

  const { mask, area } = floodFill(
    cols,
    rows,
    solveDomain,
    barriers,
    startCol,
    startRow,
  );
  if (area < 12) {
    return {
      ok: false,
      error: {
        code: 'empty',
        message: '切割线围出的区域太小。请拉开笔触间距，或在目标区域按住 Shift 单击。',
      },
    };
  }

  const sdf = signedDistanceField(mask, cols, rows);
  const grid: RegionGrid = {
    minX: gridMinX,
    maxX: minX + (width - margin),
    minY: minY - margin,
    maxY: gridMaxY,
    cell,
    cols,
    rows,
    silhouette,
    barriers,
    mask,
    sdf,
    seedCol: startCol,
    seedRow: startRow,
    seedAuto,
    areaM2: area * cell * cell,
    silhouetteCells,
  };

  // Bilinear SDF sampled at every welded mesh vertex. Clipping uses this scalar field.
  const vertexCount = positions.length / 3;
  const scalar = new Float32Array(vertexCount);
  for (let i = 0; i < vertexCount; i++) {
    scalar[i] = sampleGridBilinear(grid, positions[i * 3], positions[i * 3 + 1]);
  }

  return { ok: true, grid, scalar };
}
