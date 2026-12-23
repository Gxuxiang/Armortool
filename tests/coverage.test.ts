import { describe, expect, it } from 'vitest';
import {
  liftPatchOverOtherParts,
  shapePatchForPart,
  straightenPatchSilhouette,
} from '../src/engine/ArmorEngine';
import type { Patch } from '../src/engine/geometry';
import { sampleGridBilinear, signedDistanceField, type RegionGrid } from '../src/engine/region';

function coverageFixture(): { grid: RegionGrid; mask: Uint8Array } {
  const cols = 24;
  const rows = 24;
  const cell = 0.01;
  const minX = -0.12;
  const maxY = 0.12;
  const mask = new Uint8Array(cols * rows);
  for (let r = 10; r < 15; r++) for (let c = 10; c < 15; c++) mask[r * cols + c] = 1;
  const grid: RegionGrid = {
    minX,
    maxX: maxY,
    minY: -maxY,
    maxY,
    cell,
    cols,
    rows,
    silhouette: mask,
    barriers: new Uint8Array(cols * rows),
    mask,
    sdf: new Float32Array(cols * rows),
    seedCol: 12,
    seedRow: 12,
    seedAuto: true,
    areaM2: 0,
    silhouetteCells: mask.reduce((a, b) => a + b, 0),
  };
  return { grid, mask };
}

describe('cover layer lift', () => {
  it('raises an overlapped patch by the lift height and falls back smoothly outside the footprint', () => {
    const { grid, mask } = coverageFixture();
    const field = signedDistanceField(mask, grid.cols, grid.rows);
    const fieldGrid = { ...grid, sdf: field };

    let midX: number | null = null;
    let midSd = 0;
    for (let x = 0; x < grid.maxX; x += 0.001) {
      const sd = sampleGridBilinear(fieldGrid, x, 0);
      if (sd < -0.05 && sd > -1) {
        midX = x;
        midSd = sd;
        break;
      }
    }
    expect(midX).not.toBeNull();
    if (midX === null) return;

    const xs = [0, midX, grid.maxX - 0.01];
    const patch: Patch = {
      positions: xs.flatMap((x) => [x, 0, 0]),
      normals: xs.flatMap(() => [0, 0, 1]),
      indices: [],
    };
    const liftM = 0.01;
    const transitionM = 0.01;
    const lifted = liftPatchOverOtherParts(patch, grid, mask, liftM, transitionM);
    const z = (i: number) => lifted.positions[i * 3 + 2];
    expect(z(0)).toBeCloseTo(liftM, 4);
    expect(z(2)).toBe(0);
    const t = 1 + midSd / (transitionM / grid.cell);
    const expected = liftM * t * t * (3 - 2 * t);
    expect(z(1)).toBeGreaterThan(0);
    expect(z(1)).toBeLessThan(liftM);
    expect(z(1)).toBeCloseTo(expected, 5);

    // A disabled lift is a no-op; unrelated patches stay on the body.
    expect(liftPatchOverOtherParts(patch, grid, mask, 0, transitionM)).toBe(patch);
  });

  it('displaces along the full 3-axis surface normal rather than only depth', () => {
    const { grid, mask } = coverageFixture();
    const normal = [0.6, 0.8, 0];
    const patch: Patch = {
      positions: [0, 0, 0],
      normals: [...normal],
      indices: [],
    };
    const lifted = liftPatchOverOtherParts(patch, grid, mask, 0.01, 0.01);
    expect(lifted.positions[0]).toBeCloseTo(0.006, 5);
    expect(lifted.positions[1]).toBeCloseTo(0.008, 5);
    expect(lifted.positions[2]).toBeCloseTo(0, 8);
  });
});

describe('part shape morphs', () => {
  it('bows the widest axis along the depth axis and leaves zero bend untouched', () => {
    const patch: Patch = {
      positions: [-1, -0.5, 0, 1, -0.5, 0, -1, 0.5, 0, 1, 0.5, 0, 0, 0, 0],
      normals: new Array(15).fill(0),
      indices: [],
    };
    expect(shapePatchForPart(patch, { bend: 0, spherize: 0 })).toBe(patch);
    const bent = shapePatchForPart(patch, { bend: 100, spherize: 0 });
    expect(bent.positions[2]).toBeCloseTo(0.22, 4);
    expect(bent.positions[1 * 3 + 2]).toBeCloseTo(0.22, 4);
    expect(bent.positions[4 * 3 + 2]).toBeCloseTo(0, 6);
    expect(bent.positions[0]).toBeCloseTo(-1, 8);
  });

  it('pulls low-radius vertices outward to the high-radius sphere without shrinking others', () => {
    const rad = [0.5, -0.5, 1, -1, 1.5, -1.5];
    const patch: Patch = {
      positions: rad.flatMap((x) => [x, 0, 0]),
      normals: new Array(18).fill(0),
      indices: [],
    };
    const rounded = shapePatchForPart(patch, { bend: 0, spherize: 100 });
    for (let i = 0; i < 6; i++) {
      expect(Math.abs(rounded.positions[i * 3])).toBeCloseTo(1.5, 5);
    }
    const half = shapePatchForPart(patch, { bend: 0, spherize: 50 });
    expect(Math.abs(half.positions[0])).toBeCloseTo(1.0, 5);
    expect(Math.abs(half.positions[2 * 3])).toBeCloseTo(1.25, 5);
  });
});

describe('straight opening-boundary silhouette', () => {
  it('stretches a pinched open-band row between the outermost top/bottom boundary endpoints', () => {
    // Open cylinder band: top and bottom rings are the only topological boundary
    // loops; its narrow middle ring is an interior silhouette row.
    const ringCols = 8;
    const positions: number[] = [];
    for (let r = 0; r < 3; r++) {
      const radius = r === 1 ? 0.5 : 1;
      for (let c = 0; c < ringCols; c++) {
        const angle = (c / ringCols) * Math.PI * 2;
        positions.push(radius * Math.cos(angle), r * 0.5, radius * Math.sin(angle));
      }
    }
    const indices: number[] = [];
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < ringCols; c++) {
        const a = r * ringCols + c;
        const b = r * ringCols + ((c + 1) % ringCols);
        const d = (r + 1) * ringCols + c;
        const e = (r + 1) * ringCols + ((c + 1) % ringCols);
        indices.push(a, b, e, a, e, d);
      }
    }
    const patch: Patch = { positions, normals: new Array(positions.length).fill(0), indices };
    const cell = 0.05;
    const cols = 41;
    const rows = 21;
    const grid: RegionGrid = {
      cols,
      rows,
      cell,
      minX: -1.025,
      maxX: 1.025,
      minY: -1.025,
      maxY: 1.025,
      silhouette: null as unknown as Uint8Array,
      barriers: new Uint8Array(cols * rows),
      mask: new Uint8Array(cols * rows),
      sdf: new Float32Array(cols * rows),
      seedCol: 20,
      seedRow: 10,
      seedAuto: false,
      areaM2: 0,
      silhouetteCells: cols * rows,
    };
    for (let r = 0; r < rows; r++) {
      const y = grid.maxY - (r + 0.5) * cell;
      const halfWidth = y <= 0.5 ? 1 - y : y;
      for (let c = 0; c < cols; c++) {
        const x = grid.minX + (c + 0.5) * cell;
        if (Math.abs(x) <= halfWidth + 1e-9) grid.mask[r * cols + c] = 1;
      }
    }
    expect(straightenPatchSilhouette(patch, grid, 0)).toBe(patch);
    const leftMiddle = ringCols + 4;
    const rightMiddle = ringCols;
    expect(straightenPatchSilhouette(patch, grid, 50).positions[leftMiddle * 3]).toBeCloseTo(-0.75, 6);
    const straight = straightenPatchSilhouette(patch, grid, 100);
    expect(straight.positions[leftMiddle * 3]).toBeCloseTo(-1, 6);
    expect(straight.positions[rightMiddle * 3]).toBeCloseTo(1, 6);
    expect(straight.positions[leftMiddle * 3 + 1]).toBeCloseTo(0.5, 6);
    expect(straight.positions[(2 * ringCols + 4) * 3]).toBeCloseTo(-1, 6);
  });
});
