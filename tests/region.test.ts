import { describe, expect, it } from 'vitest';
import {
  buildArmorGeometry,
  clipPatch,
  computeVertexNormals,
  extractBoundaryEdges,
} from '../src/engine/geometry';
import { dilateMask, rasterizeOpenings, solveRegion } from '../src/engine/region';
import type { Opening, Vec3 } from '../src/types';

function cylinderColumns(radial = 64, height = 16): {
  positions: Float32Array;
  indices: Uint32Array;
} {
  // Explicitly welded topology: rings share their last vertex with the next ring so the
  // test surface has no UV-seam cracks of its own.
  const pos: number[] = [];
  const idx: number[] = [];
  const r = 0.4;
  const y0 = 0;
  const y1 = 1.6;
  for (let j = 0; j <= height; j++) {
    const y = y0 + ((y1 - y0) * j) / height;
    for (let i = 0; i < radial; i++) {
      const a = (i / radial) * Math.PI * 2;
      pos.push(r * Math.cos(a), y, r * Math.sin(a));
    }
  }
  for (let j = 0; j < height; j++) {
    for (let i = 0; i < radial; i++) {
      const i1 = (i + 1) % radial;
      const a = j * radial + i;
      const b = j * radial + i1;
      const c = (j + 1) * radial + i;
      const d = (j + 1) * radial + i1;
      idx.push(a, c, d, a, d, b); // outward-facing side
    }
  }
  const bottomCenter = pos.length / 3;
  pos.push(0, y0, 0);
  const topCenter = pos.length / 3;
  pos.push(0, y1, 0);
  for (let i = 0; i < radial; i++) {
    const i1 = (i + 1) % radial;
    idx.push(bottomCenter, i, i1); // faces -Y
    idx.push(topCenter, height * radial + i1, height * radial + i); // faces +Y
  }
  return { positions: Float32Array.from(pos), indices: Uint32Array.from(idx) };
}

function horizontalOpening(y: number, id: string): Opening {
  const points: Vec3[] = [];
  for (let i = 0; i <= 40; i++) {
    const x = -0.392 + 0.784 * (i / 40);
    points.push([x, y, 0.4]);
  }
  return { id, color: '#ff664f', points, backPoints: points.map(([x, yy]) => [x, yy, -0.4]), enabled: true };
}

describe('dilateMask', () => {
  it('grows a single cell by the requested cross-shaped radius', () => {
    const cols = 9;
    const rows = 7;
    const mask = new Uint8Array(cols * rows);
    mask[3 * cols + 4] = 1;
    const grown = dilateMask(mask, cols, rows, 2);
    let count = 0;
    for (const v of grown) count += v;
    // Manhattan diamond of radius 2: 1 + 4 + 8 = 13 cells.
    expect(count).toBe(13);
    expect(grown[3 * cols + 6]).toBe(1);
    expect(grown[1 * cols + 4]).toBe(1);
    expect(grown[1 * cols + 1]).toBe(0);
  });
});

describe('rasterizeOpenings', () => {
  it('draws a continuous wall for a stroke and extends its ends through the silhouette', () => {
    const cols = 64;
    const rows = 48;
    const silhouette = new Uint8Array(cols * rows);
    for (let r = 0; r < rows; r++) for (let c = 10; c < 51; c++) silhouette[r * cols + c] = 1;
    const opening: Opening = {
      id: 'cut',
      color: '#fff',
      enabled: true,
      points: [
        [10.6, 23.5, 0],
        [50.4, 23.5, 0],
      ],
    };
    const barriers = rasterizeOpenings([opening], silhouette, cols, rows, 0, 48, 1, 2);
    expect(barriers[24 * cols + 30]).toBe(1);
    expect(barriers[10 * cols + 30]).toBe(0);
    // Both stroke ends must punch through the silhouette into the exterior on both sides.
    let leftOutside = 0;
    let rightOutside = 0;
    for (let r = 20; r <= 28; r++) {
      for (let c = 0; c < 10; c++) leftOutside += barriers[r * cols + c];
      for (let c = 51; c < cols; c++) rightOutside += barriers[r * cols + c];
    }
    expect(leftOutside).toBeGreaterThan(8);
    expect(rightOutside).toBeGreaterThan(8);
    // Only the stroke's row band is cut, not a full vertical wall across the silhouette.
    expect(barriers[28 * cols]).toBe(0);
  });

  it('leaves endpoints unextended when autoExtend is off', () => {
    const cols = 64;
    const rows = 48;
    const silhouette = new Uint8Array(cols * rows);
    for (let r = 0; r < rows; r++) for (let c = 10; c < 51; c++) silhouette[r * cols + c] = 1;
    const opening: Opening = {
      id: 'short-cut',
      color: '#fff',
      enabled: true,
      points: [
        [20.5, 23.5, 0],
        [40.5, 23.5, 0],
      ],
    };
    const barriers = rasterizeOpenings([opening], silhouette, cols, rows, 0, 48, 1, 2, false);
    expect(barriers[23 * cols + 30]).toBe(1);
    expect(barriers[23 * cols + 12]).toBe(0);
    expect(barriers[23 * cols + 49]).toBe(0);
    const extended = rasterizeOpenings([opening], silhouette, cols, rows, 0, 48, 1, 2, true);
    expect(extended[23 * cols + 12]).toBe(1);
    expect(extended[23 * cols + 49]).toBe(1);
  });
});

describe('solveRegion', () => {
  it('returns a helpful error when no opening marks exist', () => {
    const { positions, indices } = cylinderColumns();
    const result = solveRegion({
      positions,
      indices,
      openings: [],
      seed: null,
      strokeWidthM: 0.008,
    });
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error.code).toBe('no-marks');
  });

  it('fills a full torso band, wraps both sides through the silhouette and has exactly two clean cut loops', () => {
    const { positions, indices } = cylinderColumns();
    const openings = [horizontalOpening(0.55, 'waist'), horizontalOpening(1.3, 'neck')];
    const result = solveRegion({
      positions,
      indices,
      openings,
      seed: null,
      strokeWidthM: 0.008,
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const grid = result.grid;
    // The filled domain extends slightly past the source silhouette so the contour does
    // not slit the flank. Its seed must be inside the band and auto-detected.
    expect(grid.seedAuto).toBe(true);
    const seedY = grid.maxY - (grid.seedRow + 0.5) * grid.cell;
    expect(seedY).toBeGreaterThan(0.55);
    expect(seedY).toBeLessThan(1.3);
    expect(grid.areaM2).toBeGreaterThan(0.55);
    expect(grid.areaM2).toBeLessThan(0.72);

    const normals = computeVertexNormals(positions, indices);
    const patch = clipPatch(positions, normals, indices, result.scalar);
    expect(patch.indices.length).toBeGreaterThan(500);

    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < patch.positions.length; i += 3) {
      minZ = Math.min(minZ, patch.positions[i + 2]);
      maxZ = Math.max(maxZ, patch.positions[i + 2]);
    }
    expect(minZ).toBeLessThan(-0.35);
    expect(maxZ).toBeGreaterThan(0.35);

    // Every boundary edge should belong to one of the two horizontal marked cuts; a
    // boundary vertex on the flank (mid-band) would mean an unwanted vertical slit.
    const n = patch.positions.length / 3;
    const boundary = extractBoundaryEdges(patch.indices, n);
    expect(boundary.length).toBeGreaterThan(80);
    for (const edge of boundary) {
      const y = (patch.positions[edge.a * 3 + 1] + patch.positions[edge.b * 3 + 1]) / 2;
      const nearWaist = Math.abs(y - 0.55) < 0.035;
      const nearNeck = Math.abs(y - 1.3) < 0.035;
      expect(nearWaist || nearNeck).toBe(true);
    }

    const shell = buildArmorGeometry(patch, {
      clearanceM: 0.005,
      thicknessM: 0.006,
      smoothIterations: 18,
    });
    expect(shell.stats.volumeM3).toBeGreaterThan(0);
    expect(shell.stats.triangles).toBeGreaterThan(1000);
    expect(shell.stats.boundaryEdges).toBe(boundary.length);
  });

  it('honours a manual seed outside the band and reports a seed that misses the body', () => {
    const { positions, indices } = cylinderColumns();
    const openings = [horizontalOpening(0.55, 'waist'), horizontalOpening(1.3, 'neck')];
    const outside = solveRegion({
      positions,
      indices,
      openings,
      seed: { x: 5, y: 5 },
      strokeWidthM: 0.008,
    });
    expect(outside.ok).toBe(false);
    if (!outside.ok) expect(outside.error.code).toBe('no-seed');

    const lower = solveRegion({
      positions,
      indices,
      openings,
      seed: { x: 0, y: 0.3 },
      strokeWidthM: 0.008,
    });
    expect(lower.ok).toBe(true);
    if (lower.ok) {
      expect(lower.grid.seedAuto).toBe(false);
      expect(lower.grid.areaM2).toBeLessThan(0.52);
      expect(lower.grid.areaM2).toBeGreaterThan(0.35);
    }
  });

  it('flips one cut to keep the opposite side while leaving its curve in place', () => {
    const { positions, indices } = cylinderColumns();
    const cut = horizontalOpening(0.8, 'mid');
    const seed = { x: 0, y: 1.2 };
    const normal = solveRegion({
      positions,
      indices,
      openings: [cut],
      seed,
      strokeWidthM: 0.008,
    });
    const flipped = solveRegion({
      positions,
      indices,
      openings: [{ ...cut, flip: true }],
      seed,
      strokeWidthM: 0.008,
    });
    expect(normal.ok).toBe(true);
    expect(flipped.ok).toBe(true);
    if (!normal.ok || !flipped.ok) return;
    const contains = (grid: typeof normal.grid, x: number, y: number) => {
      const c = Math.round((x - grid.minX) / grid.cell - 0.5);
      const r = Math.round((grid.maxY - y) / grid.cell - 0.5);
      return grid.mask[r * grid.cols + c] === 1;
    };
    expect(contains(normal.grid, 0, 1.2)).toBe(true);
    expect(contains(normal.grid, 0, 0.4)).toBe(false);
    expect(contains(flipped.grid, 0, 0.4)).toBe(true);
    expect(contains(flipped.grid, 0, 1.2)).toBe(false);
    expect(flipped.grid.areaM2).toBeGreaterThan(0.35);
    expect(flipped.grid.areaM2).toBeLessThan(0.7);
  });
});
