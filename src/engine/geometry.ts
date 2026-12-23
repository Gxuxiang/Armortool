import * as THREE from 'three';

export interface Patch {
  positions: number[];
  normals: number[];
  indices: number[];
}

export interface ShellGeometryStats {
  triangles: number;
  vertices: number;
  surfaceAreaM2: number;
  volumeM3: number;
  boundaryEdges: number;
  outerTriangles: number;
}

export interface ArmorGeometryResult {
  geometry: THREE.BufferGeometry;
  stats: ShellGeometryStats;
}

/** Area-weighted smooth vertex normals for an indexed mesh. */
export function computeVertexNormals(
  positions: ArrayLike<number>,
  indices: ArrayLike<number>,
): Float32Array {
  const n = positions.length / 3;
  const normals = new Float64Array(n * 3);
  for (let t = 0; t < indices.length; t += 3) {
    const ia = indices[t] * 3;
    const ib = indices[t + 1] * 3;
    const ic = indices[t + 2] * 3;
    const ax = positions[ia];
    const ay = positions[ia + 1];
    const az = positions[ia + 2];
    const e1x = positions[ib] - ax;
    const e1y = positions[ib + 1] - ay;
    const e1z = positions[ib + 2] - az;
    const e2x = positions[ic] - ax;
    const e2y = positions[ic + 1] - ay;
    const e2z = positions[ic + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    normals[ia] += nx;
    normals[ia + 1] += ny;
    normals[ia + 2] += nz;
    normals[ib] += nx;
    normals[ib + 1] += ny;
    normals[ib + 2] += nz;
    normals[ic] += nx;
    normals[ic + 1] += ny;
    normals[ic + 2] += nz;
  }
  for (let i = 0; i < n; i++) {
    const x = normals[i * 3];
    const y = normals[i * 3 + 1];
    const z = normals[i * 3 + 2];
    const len = Math.hypot(x, y, z);
    if (len > 1e-12) {
      normals[i * 3] = x / len;
      normals[i * 3 + 1] = y / len;
      normals[i * 3 + 2] = z / len;
    } else {
      normals[i * 3 + 2] = 1;
    }
  }
  return new Float32Array(normals);
}

/**
 * Clip an indexed, oriented triangle mesh against a per-vertex scalar field (inside >= 0).
 * Edge intersections are cached, so the clipped surface is welded and has a clean single
 * boundary loop instead of a crack along triangle borders.
 */
export function clipPatch(
  positions: ArrayLike<number>,
  normals: ArrayLike<number>,
  indices: ArrayLike<number>,
  scalar: ArrayLike<number>,
): Patch {
  const n = positions.length / 3;
  const outPositions: number[] = [];
  const outNormals: number[] = [];
  const outIndices: number[] = [];
  const origMap = new Map<number, number>();
  const cutMap = new Map<number, number>();

  const getOrig = (i: number): number => {
    let id = origMap.get(i);
    if (id !== undefined) return id;
    id = outPositions.length / 3;
    origMap.set(i, id);
    outPositions.push(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    outNormals.push(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]);
    return id;
  };

  const getCut = (a: number, b: number): number => {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const key = lo * n + hi;
    const cached = cutMap.get(key);
    if (cached !== undefined) return cached;
    const slo = scalar[lo];
    const shi = scalar[hi];
    const denom = slo - shi;
    const t = Math.abs(denom) < 1e-12 ? 0.5 : Math.max(0, Math.min(1, slo / denom));
    const id = outPositions.length / 3;
    cutMap.set(key, id);
    outPositions.push(
      positions[lo * 3] + (positions[hi * 3] - positions[lo * 3]) * t,
      positions[lo * 3 + 1] + (positions[hi * 3 + 1] - positions[lo * 3 + 1]) * t,
      positions[lo * 3 + 2] + (positions[hi * 3 + 2] - positions[lo * 3 + 2]) * t,
    );
    let nx = normals[lo * 3] + (normals[hi * 3] - normals[lo * 3]) * t;
    let ny = normals[lo * 3 + 1] + (normals[hi * 3 + 1] - normals[lo * 3 + 1]) * t;
    let nz = normals[lo * 3 + 2] + (normals[hi * 3 + 2] - normals[lo * 3 + 2]) * t;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12) {
      nx /= len;
      ny /= len;
      nz /= len;
    } else {
      nx = 0;
      ny = 0;
      nz = 1;
    }
    outNormals.push(nx, ny, nz);
    return id;
  };

  const triangleArea2 = (a: number, b: number, c: number): number => {
    const ax = outPositions[a * 3];
    const ay = outPositions[a * 3 + 1];
    const az = outPositions[a * 3 + 2];
    const e1x = outPositions[b * 3] - ax;
    const e1y = outPositions[b * 3 + 1] - ay;
    const e1z = outPositions[b * 3 + 2] - az;
    const e2x = outPositions[c * 3] - ax;
    const e2y = outPositions[c * 3 + 1] - ay;
    const e2z = outPositions[c * 3 + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    return nx * nx + ny * ny + nz * nz;
  };

  const emitTriangle = (a: number, b: number, c: number): void => {
    if (a === b || b === c || a === c) return;
    if (triangleArea2(a, b, c) < 1e-22) return;
    outIndices.push(a, b, c);
  };

  for (let t = 0; t < indices.length; t += 3) {
    const tri = [indices[t], indices[t + 1], indices[t + 2]];
    const poly: number[] = [];
    for (let e = 0; e < 3; e++) {
      const a = tri[e];
      const b = tri[(e + 1) % 3];
      const inA = scalar[a] >= 0;
      const inB = scalar[b] >= 0;
      if (inA) poly.push(getOrig(a));
      if (inA !== inB) poly.push(getCut(a, b));
    }
    if (poly.length < 3) continue;
    for (let k = 1; k + 1 < poly.length; k++) {
      emitTriangle(poly[0], poly[k], poly[k + 1]);
    }
  }

  // Compact away vertices created by zero-valued edge cases that ended in degenerate fans.
  const remap = new Int32Array(outPositions.length / 3).fill(-1);
  const compactPositions: number[] = [];
  const compactNormals: number[] = [];
  const compactIndices: number[] = [];
  for (const old of outIndices) {
    let ni = remap[old];
    if (ni === -1) {
      ni = compactPositions.length / 3;
      remap[old] = ni;
      compactPositions.push(
        outPositions[old * 3],
        outPositions[old * 3 + 1],
        outPositions[old * 3 + 2],
      );
      compactNormals.push(outNormals[old * 3], outNormals[old * 3 + 1], outNormals[old * 3 + 2]);
    }
    compactIndices.push(ni);
  }

  return { positions: compactPositions, normals: compactNormals, indices: compactIndices };
}

export interface BoundaryEdge {
  a: number;
  b: number;
}

/**
 * Return manifold boundary edges in the orientation of the adjacent triangle (a -> b).
 * Closed source meshes do not have boundaries; only the cut contour contributes.
 */
export function extractBoundaryEdges(indices: ArrayLike<number>, vertexCount: number): BoundaryEdge[] {
  const edges = new Map<number, { a: number; b: number; count: number }>();
  const add = (a: number, b: number) => {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const key = lo * vertexCount + hi;
    const found = edges.get(key);
    if (found) found.count++;
    else edges.set(key, { a, b, count: 1 });
  };
  for (let i = 0; i < indices.length; i += 3) {
    add(indices[i], indices[i + 1]);
    add(indices[i + 1], indices[i + 2]);
    add(indices[i + 2], indices[i]);
  }
  const result: BoundaryEdge[] = [];
  for (const e of edges.values()) {
    if (e.count === 1) result.push({ a: e.a, b: e.b });
  }
  return result;
}

interface PatchTopology {
  adjacency: number[][];
  boundaryEdges: BoundaryEdge[];
  boundaryVertices: Uint8Array;
}

function buildTopology(patch: Patch): PatchTopology {
  const n = patch.positions.length / 3;
  const neighborSets: Set<number>[] = Array.from({ length: n }, () => new Set<number>());
  for (let i = 0; i < patch.indices.length; i += 3) {
    const a = patch.indices[i];
    const b = patch.indices[i + 1];
    const c = patch.indices[i + 2];
    neighborSets[a].add(b);
    neighborSets[a].add(c);
    neighborSets[b].add(a);
    neighborSets[b].add(c);
    neighborSets[c].add(a);
    neighborSets[c].add(b);
  }
  const boundaryEdges = extractBoundaryEdges(patch.indices, n);
  const boundaryVertices = new Uint8Array(n);
  for (const e of boundaryEdges) {
    boundaryVertices[e.a] = 1;
    boundaryVertices[e.b] = 1;
  }
  return { adjacency: neighborSets.map((s) => Array.from(s)), boundaryEdges, boundaryVertices };
}

/**
 * Relax the shell surface as an outward-only envelope.
 *
 * A plain Laplacian pass pulls convex bumps inward AND fills concave valleys. The inward
 * motion is then clamped back to the required clearance, so peaks stay at their safe
 * offset while valleys are progressively bridged. Repeating this behaves like stretching
 * a plate over the anatomy: more passes give a calmer breastplate, never a tighter one.
 * Boundary vertices are pinned so the marked opening contour stays crisp.
 */
function relaxEnvelope(
  original: ArrayLike<number>,
  adjacency: number[][],
  boundaryVertices: Uint8Array,
  iterations: number,
  base: ArrayLike<number>,
  normals: ArrayLike<number>,
  floor: number,
  relaxBoundary = false,
): Float64Array<ArrayBufferLike> {
  let positions: Float64Array<ArrayBufferLike> = new Float64Array(original.length);
  positions.set(original);
  if (iterations <= 0) return positions;
  const n = positions.length / 3;
  const lambda = 0.58;

  for (let it = 0; it < iterations; it++) {
    const next: Float64Array<ArrayBufferLike> = new Float64Array(positions.length);
    next.set(positions);
    for (let i = 0; i < n; i++) {
      if (boundaryVertices[i] && !relaxBoundary) continue;
      const neighbors = adjacency[i];
      if (neighbors.length === 0) continue;
      let sx = 0;
      let sy = 0;
      let sz = 0;
      for (let k = 0; k < neighbors.length; k++) {
        const j = neighbors[k] * 3;
        sx += positions[j];
        sy += positions[j + 1];
        sz += positions[j + 2];
      }
      const inv = 1 / neighbors.length;
      const i3 = i * 3;
      next[i3] = positions[i3] + (sx * inv - positions[i3]) * lambda;
      next[i3 + 1] = positions[i3 + 1] + (sy * inv - positions[i3 + 1]) * lambda;
      next[i3 + 2] = positions[i3 + 2] + (sz * inv - positions[i3 + 2]) * lambda;
    }
    // Enforce the clearance obstacle after every pass. A vertex that tried to dip
    // below its safe offset is put back on the body-offset envelope for this iteration.
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const nx = normals[i3];
      const ny = normals[i3 + 1];
      const nz = normals[i3 + 2];
      const dx = next[i3] - base[i3];
      const dy = next[i3 + 1] - base[i3 + 1];
      const dz = next[i3 + 2] - base[i3 + 2];
      const radial = dx * nx + dy * ny + dz * nz;
      if (radial < floor) {
        const delta = floor - radial;
        next[i3] += nx * delta;
        next[i3 + 1] += ny * delta;
        next[i3 + 2] += nz * delta;
      }
    }
    positions = next;
  }
  return positions;
}

export interface ShellOptions {
  /** Gap between body and the inner wall, metres. */
  clearanceM: number;
  /** Wall thickness, metres. */
  thicknessM: number;
  /** Number of Taubin relaxation iterations. */
  smoothIterations: number;
  /** Extra Taubin passes that may also lower high bumps to reach a fully smooth skin. */
  fullSmoothIterations?: number;
  /** False keeps the boundary contour from fullSmooth's loop fairing (boundaryStraight owns it). */
  smoothBoundaryLoops?: boolean;
}

/** Taubin λ/μ smoothing: rounds both peaks and hollows without the volume loss of plain Laplacian. */
function taubinSmoothSurface(
  original: ArrayLike<number>,
  adjacency: number[][],
  iterations: number,
  pinned?: Uint8Array,
): Float64Array<ArrayBufferLike> {
  let current: Float64Array<ArrayBufferLike> = new Float64Array(original);
  let next: Float64Array<ArrayBufferLike> = new Float64Array(current.length);
  if (iterations <= 0) return current;
  const n = current.length / 3;
  for (let iteration = 0; iteration < iterations; iteration++) {
    for (const factor of [0.5, -0.53]) {
      next.set(current);
      for (let i = 0; i < n; i++) {
        if (pinned?.[i]) continue;
        const neighbors = adjacency[i];
        if (neighbors.length === 0) continue;
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (let k = 0; k < neighbors.length; k++) {
          const j = neighbors[k] * 3;
          sx += current[j];
          sy += current[j + 1];
          sz += current[j + 2];
        }
        const inv = 1 / neighbors.length;
        const i3 = i * 3;
        next[i3] = current[i3] + (sx * inv - current[i3]) * factor;
        next[i3 + 1] = current[i3 + 1] + (sy * inv - current[i3 + 1]) * factor;
        next[i3 + 2] = current[i3 + 2] + (sz * inv - current[i3 + 2]) * factor;
      }
      [current, next] = [next, current];
    }
  }
  return current;
}

/**
 * Taubin-smooth each open boundary contour along the contour itself. Unlike the
 * interior fairing this needs a clearance clamp afterwards: loop smoothing can pull
 * a convex edge toward the body, and we never let a boundary vertex drop below the
 * wall's required offset. Concave bays therefore bridge outward first while convex
 * silhouette points stay on the safe envelope.
 */
function taubinSmoothBoundaryLoops(
  points: Float64Array<ArrayBufferLike>,
  boundaryAdjacency: number[][],
  boundaryVertices: Uint8Array,
  iterations: number,
  base: ArrayLike<number>,
  normals: ArrayLike<number>,
  floor: number,
): Float64Array<ArrayBufferLike> {
  let current: Float64Array<ArrayBufferLike> = new Float64Array(points);
  let next: Float64Array<ArrayBufferLike> = new Float64Array(current.length);
  if (iterations <= 0) return current;
  for (let iteration = 0; iteration < iterations; iteration++) {
    for (const factor of [0.5, -0.53]) {
      next.set(current);
      for (let i = 0; i < boundaryVertices.length; i++) {
        if (!boundaryVertices[i]) continue;
        const neighbors = boundaryAdjacency[i];
        if (neighbors.length < 2) continue;
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (let k = 0; k < neighbors.length; k++) {
          const j = neighbors[k] * 3;
          sx += current[j];
          sy += current[j + 1];
          sz += current[j + 2];
        }
        const inv = 1 / neighbors.length;
        const i3 = i * 3;
        next[i3] = current[i3] + (sx * inv - current[i3]) * factor;
        next[i3 + 1] = current[i3 + 1] + (sy * inv - current[i3 + 1]) * factor;
        next[i3 + 2] = current[i3 + 2] + (sz * inv - current[i3 + 2]) * factor;
        const dx = next[i3] - base[i3];
        const dy = next[i3 + 1] - base[i3 + 1];
        const dz = next[i3 + 2] - base[i3 + 2];
        const nx = normals[i3];
        const ny = normals[i3 + 1];
        const nz = normals[i3 + 2];
        const radial = dx * nx + dy * ny + dz * nz;
        if (radial < floor) {
          const delta = floor - radial;
          next[i3] += nx * delta;
          next[i3 + 1] += ny * delta;
          next[i3 + 2] += nz * delta;
        }
      }
      [current, next] = [next, current];
    }
  }
  return current;
}

function buildBoundaryAdjacency(
  boundaryEdges: ArrayLike<{ a: number; b: number }>,
  vertexCount: number,
): number[][] {
  const neighbors: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
  for (let k = 0; k < boundaryEdges.length; k++) {
    const edge = boundaryEdges[k];
    neighbors[edge.a].add(edge.b);
    neighbors[edge.b].add(edge.a);
  }
  return neighbors.map((set) => Array.from(set));
}

/**
 * Turn a clipped body patch into a closed two-walled shell.
 * Outer + rim use material group 0; the dark inner lining uses material group 1.
 */
export function buildArmorGeometry(patch: Patch, options: ShellOptions): ArmorGeometryResult {
  const n = patch.positions.length / 3;
  const topology = buildTopology(patch);
  const outerRadial = options.clearanceM + options.thicknessM;
  const innerRadial = options.clearanceM;
  const outer = new Float64Array(n * 3);
  const inner = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const nx = patch.normals[i3];
    const ny = patch.normals[i3 + 1];
    const nz = patch.normals[i3 + 2];
    outer[i3] = patch.positions[i3] + nx * outerRadial;
    outer[i3 + 1] = patch.positions[i3 + 1] + ny * outerRadial;
    outer[i3 + 2] = patch.positions[i3 + 2] + nz * outerRadial;
    inner[i3] = patch.positions[i3] + nx * innerRadial;
    inner[i3 + 1] = patch.positions[i3 + 1] + ny * innerRadial;
    inner[i3 + 2] = patch.positions[i3 + 2] + nz * innerRadial;
  }

  let outerSmoothed: Float64Array<ArrayBufferLike> = outer;
  let innerSmoothed: Float64Array<ArrayBufferLike> = inner;
  if (options.smoothIterations > 0) {
    outerSmoothed = relaxEnvelope(
      outer,
      topology.adjacency,
      topology.boundaryVertices,
      options.smoothIterations,
      patch.positions,
      patch.normals,
      outerRadial,
    );
    innerSmoothed = relaxEnvelope(
      inner,
      topology.adjacency,
      topology.boundaryVertices,
      options.smoothIterations,
      patch.positions,
      patch.normals,
      innerRadial,
    );
  }
  const fullSmoothIterations = options.fullSmoothIterations ?? 0;
  if (fullSmoothIterations > 0) {
    // Unlike the pinned cut contour used by the normal smoothness pass, "full smooth"
    // also Taubin-smooths each open boundary loop along itself (with the clearance
    // floor shown above). The silhouette then bridges concave bays and loses its
    // high-frequency scalp instead of tracing every bump of the anatomy.
    if (options.smoothBoundaryLoops !== false) {
      const boundaryAdjacency = buildBoundaryAdjacency(topology.boundaryEdges, n);
      outerSmoothed = taubinSmoothBoundaryLoops(
        outerSmoothed,
        boundaryAdjacency,
        topology.boundaryVertices,
        fullSmoothIterations,
        patch.positions,
        patch.normals,
        outerRadial,
      );
      innerSmoothed = taubinSmoothBoundaryLoops(
        innerSmoothed,
        boundaryAdjacency,
        topology.boundaryVertices,
        fullSmoothIterations,
        patch.positions,
        patch.normals,
        innerRadial,
      );
    }
    outerSmoothed = taubinSmoothSurface(
      outerSmoothed,
      topology.adjacency,
      fullSmoothIterations,
      topology.boundaryVertices,
    );
    innerSmoothed = taubinSmoothSurface(
      innerSmoothed,
      topology.adjacency,
      fullSmoothIterations,
      topology.boundaryVertices,
    );
  }

  const boundary = topology.boundaryEdges;
  const rimVertexCount = boundary.length * 4;
  const totalVertices = n * 2 + rimVertexCount;
  const positions = new Float32Array(totalVertices * 3);
  positions.set(outerSmoothed, 0);
  positions.set(innerSmoothed, n * 3);

  const outerIndices = patch.indices.slice();
  const innerIndices: number[] = [];
  for (let i = 0; i < patch.indices.length; i += 3) {
    innerIndices.push(patch.indices[i] + n, patch.indices[i + 2] + n, patch.indices[i + 1] + n);
  }

  const rimIndices: number[] = [];
  for (let k = 0; k < boundary.length; k++) {
    const edge = boundary[k];
    const base = n * 2 + k * 4;
    const a = edge.a;
    const b = edge.b;
    // outer a, inner a, inner b, outer b
    positions.set(outerSmoothed.subarray(a * 3, a * 3 + 3), base * 3);
    positions.set(innerSmoothed.subarray(a * 3, a * 3 + 3), (base + 1) * 3);
    positions.set(innerSmoothed.subarray(b * 3, b * 3 + 3), (base + 2) * 3);
    positions.set(outerSmoothed.subarray(b * 3, b * 3 + 3), (base + 3) * 3);
    rimIndices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  // Index layout: [outer tris | rim tris | inner tris], matching the two material groups.
  const indices = new Uint32Array(outerIndices.length + rimIndices.length + innerIndices.length);
  indices.set(outerIndices, 0);
  indices.set(rimIndices, outerIndices.length);
  indices.set(innerIndices, outerIndices.length + rimIndices.length);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.addGroup(0, outerIndices.length + rimIndices.length, 0);
  geometry.addGroup(outerIndices.length + rimIndices.length, innerIndices.length, 1);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  let area = 0;
  let signedVolume = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3;
    const b = indices[i + 1] * 3;
    const c = indices[i + 2] * 3;
    const ax = positions[a];
    const ay = positions[a + 1];
    const az = positions[a + 2];
    const bx = positions[b];
    const by = positions[b + 1];
    const bz = positions[b + 2];
    const cx = positions[c];
    const cy = positions[c + 1];
    const cz = positions[c + 2];
    const e1x = bx - ax;
    const e1y = by - ay;
    const e1z = bz - az;
    const e2x = cx - ax;
    const e2y = cy - ay;
    const e2z = cz - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    area += 0.5 * Math.hypot(nx, ny, nz);
    signedVolume += (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6;
  }

  return {
    geometry,
    stats: {
      triangles: indices.length / 3,
      vertices: totalVertices,
      surfaceAreaM2: area,
      volumeM3: signedVolume,
      boundaryEdges: boundary.length,
      outerTriangles: outerIndices.length / 3,
    },
  };
}
