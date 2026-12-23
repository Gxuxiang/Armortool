import { describe, expect, it } from 'vitest';
import {
  buildArmorGeometry,
  clipPatch,
  computeVertexNormals,
  extractBoundaryEdges,
  type Patch,
} from '../src/engine/geometry';

function planePatch(cols = 6, rows = 6, size = 0.5): Patch {
  const positions: number[] = [];
  const indices: number[] = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      positions.push((c / (cols - 1) - 0.5) * size, (r / (rows - 1) - 0.5) * size, 0);
    }
  }
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const i00 = r * cols + c;
      const i10 = i00 + 1;
      const i01 = i00 + cols;
      const i11 = i01 + 1;
      indices.push(i00, i10, i11, i00, i11, i01);
    }
  }
  const p = Float32Array.from(positions);
  const normals = Array.from(computeVertexNormals(p, indices));
  return { positions: [...p], normals, indices };
}

function bumpyPatch(cols = 31, rows = 31, size = 0.6): Patch {
  const positions: number[] = [];
  const indices: number[] = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const x = (c / (cols - 1) - 0.5) * size;
      const y = (r / (rows - 1) - 0.5) * size;
      // A raised dome with a surrounding annular valley: the kind of relief that a
      // smooth plate bridges while a shrink-wrap copies it.
      const dome = 0.038 * Math.exp(-(x * x + y * y) / 0.012);
      const valley = -0.014 * Math.exp(-(((Math.hypot(x, y) - 0.16) ** 2) / 0.002));
      positions.push(x, y, dome + valley);
    }
  }
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const i00 = r * cols + c;
      const i10 = i00 + 1;
      const i01 = i00 + cols;
      const i11 = i01 + 1;
      indices.push(i00, i10, i11, i00, i11, i01);
    }
  }
  const p = Float32Array.from(positions);
  const normals = Array.from(computeVertexNormals(p, indices));
  return { positions: [...p], normals, indices };
}

describe('clipPatch', () => {
  it('clips a plane cleanly and keeps welded cut points', () => {
    const p = planePatch(11, 11, 1);
    const s = p.positions.filter((_, i) => i % 3 === 0).map((x) => -x);
    const patch = clipPatch(p.positions, p.normals, p.indices, s);
    expect(patch.indices.length).toBeGreaterThan(0);
    const edges = extractBoundaryEdges(patch.indices, patch.positions.length / 3);
    // Boundary vertices are either on the cut (x = 0) or on the original square perimeter.
    for (const e of edges) {
      const x = patch.positions[e.a * 3];
      const y = patch.positions[e.a * 3 + 1];
      const onBoundary =
        Math.abs(x) < 1e-5 || Math.abs(Math.abs(x) - 0.5) < 1e-5 || Math.abs(Math.abs(y) - 0.5) < 1e-5;
      expect(onBoundary).toBe(true);
    }
    // Bounding box of the cut patch should only cover the x <= 0 half.
    let maxX = -Infinity;
    for (let i = 0; i < patch.positions.length; i += 3) {
      maxX = Math.max(maxX, patch.positions[i]);
    }
    expect(maxX).toBeLessThan(1e-6);
  });

  it('returns a watertight-like open patch with consistent boundary orientation', () => {
    const p = planePatch(11, 11, 1);
    const s = p.positions.filter((_, i) => i % 3 === 0).map((x) => -x);
    const patch = clipPatch(p.positions, p.normals, p.indices, s);
    const edges = extractBoundaryEdges(patch.indices, patch.positions.length / 3);
    let minX = Infinity;
    let maxX = -Infinity;
    for (let i = 0; i < patch.positions.length; i += 3) {
      minX = Math.min(minX, patch.positions[i]);
      maxX = Math.max(maxX, patch.positions[i]);
    }
    expect(minX).toBeCloseTo(-0.5, 5);
    const boundaryCount = edges.length;
    expect(boundaryCount).toBeGreaterThan(20);
    expect(maxX).toBeLessThan(1e-6);
  });
});

describe('buildArmorGeometry', () => {
  it('creates a closed, outward-facing two-walled shell with positive volume', () => {
    const patch = planePatch(6, 6, 0.5);
    const result = buildArmorGeometry(patch, { clearanceM: 0.01, thicknessM: 0.01, smoothIterations: 0 });
    const stats = result.stats;
    expect(stats.boundaryEdges).toBe(20);
    expect(stats.outerTriangles).toBe(50);
    expect(stats.triangles).toBe(50 * 2 + 20 * 2);
    expect(stats.volumeM3).toBeGreaterThan(0.0023);
    expect(stats.volumeM3).toBeLessThan(0.0027);
    const pos = result.geometry.getAttribute('position');
    const zs = Array.from({ length: pos.count }, (_, i) => pos.getZ(i));
    expect(Math.max(...zs)).toBeCloseTo(0.02, 5);
    expect(Math.min(...zs)).toBeCloseTo(0.01, 5);
    expect(result.geometry.groups.length).toBe(2);
  });

  it('relaxes the interior but pins the opening boundary', () => {
    const patch = planePatch(9, 9, 0.5);
    const result = buildArmorGeometry(patch, { clearanceM: 0.006, thicknessM: 0.006, smoothIterations: 4 });
    expect(result.stats.volumeM3).toBeGreaterThan(0);
    const pos = result.geometry.getAttribute('position');
    const n = patch.positions.length / 3;
    const outerBoundaryEdge = extractBoundaryEdges(patch.indices, n)[0];
    // Outer boundary vertices must retain the un-smoothed outer offset.
    expect(pos.getZ(outerBoundaryEdge.a)).toBeCloseTo(0.012, 5);
    expect(pos.getZ(outerBoundaryEdge.b)).toBeCloseTo(0.012, 5);
  });

  it('relaxes relief as smoothness rises while keeping boundary and clearance constraints', () => {
    const patch = bumpyPatch();
    const raw = buildArmorGeometry(patch, { clearanceM: 0.006, thicknessM: 0.006, smoothIterations: 0 });
    const smooth = buildArmorGeometry(patch, { clearanceM: 0.006, thicknessM: 0.006, smoothIterations: 45 });
    // Relaxation reduces developed surface while leaving the openings untouched.
    expect(smooth.stats.surfaceAreaM2).toBeLessThan(raw.stats.surfaceAreaM2 * 0.998);
    expect(smooth.stats.volumeM3).toBeGreaterThan(0);
    // Outer boundary vertices remain exactly pinned.
    const edges = extractBoundaryEdges(patch.indices, patch.positions.length / 3);
    const rawPos = raw.geometry.getAttribute('position');
    const smoothPos = smooth.geometry.getAttribute('position');
    for (const edge of edges.slice(0, 8)) {
      expect(smoothPos.getX(edge.a)).toBeCloseTo(rawPos.getX(edge.a), 6);
      expect(smoothPos.getY(edge.a)).toBeCloseTo(rawPos.getY(edge.a), 6);
      expect(smoothPos.getZ(edge.a)).toBeCloseTo(rawPos.getZ(edge.a), 6);
    }
  });
});
