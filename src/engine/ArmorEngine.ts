import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import type {
  ArmorPart,
  ArmorPartStats,
  ArmorResult,
  ArmorStats,
  ArmorMaterialKey,
  BezierSegment2D,
  ModelInfo,
  Opening,
  SeedPoint,
  TargetInfo,
  Vec2,
  Vec3,
  ViewName,
} from '../types';
import {
  bezierSegmentsFromPen,
  isSelfMirroredBezier,
  mirrorBezierSegments,
  type PenAnchor,
  sampleBezierSegments,
} from './cutting';
import {
  clipPatch,
  buildArmorGeometry,
  computeVertexNormals,
  extractBoundaryEdges,
  type Patch,
} from './geometry';
import { sampleGridBilinear, signedDistanceField, solveRegion, type RegionGrid } from './region';
import { createArmorMaterials, createClayMaterials, type ClaySet } from './materials';

const NORMALIZED_HEIGHT = 1.8;
export const STROKE_WIDTH_M = 0.008;
const STROKE_RADIUS_M = STROKE_WIDTH_M * 0.5;
/** CC0 MakeHuman target mix used for the built-in neutral, athletic mannequin. */
const SAMPLE_MORPH_PRESET: Record<string, number> = {
  bodyMasculine: 1,
  bodyMuscular: 0.4,
  bodyThinner: 0.08,
  chestWider: 0.2,
  chestDeeper: 0.2,
  chestVShape: 0.32,
  chestPectorals: 0.5,
  bustSmaller: 0.72,
  shouldersWider: 0.48,
  torsoLatsWider: 0.38,
  waistNarrower: 0.22,
  bellyToned: 0.42,
  armsMuscular: 0.4,
  neckThicker: 0.1,
  thighsMuscular: 0.2,
  calvesMuscular: 0.16,
};

interface WeldedTarget {
  positions: Float32Array;
  indices: Uint32Array;
  normals: Float32Array;
  bbox: THREE.Box3;
}

interface TargetUnit {
  id: string;
  name: string;
  mesh: THREE.Mesh;
  triangles: number;
  weld: WeldedTarget;
}

interface EngineCallbacks {
  /** One entry for the drawn curve, plus one mirrored curve when symmetry is on. */
  onStrokeEnd?: (strokes: BezierSegment2D[][]) => void;
  onSeedPick?: (seed: SeedPoint) => void;
  onViewChange?: (view: ViewName) => void;
  onExitPaint?: () => void;
}

function disposeMaterial(material: THREE.Material): void {
  const anyMat = material as unknown as Record<string, unknown>;
  for (const key of Object.keys(anyMat)) {
    const value = anyMat[key];
    if (value && typeof value === 'object' && (value as THREE.Texture).isTexture) {
      (value as THREE.Texture).dispose();
    }
  }
  material.dispose();
}

function disposeObject(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh) {
      mesh.geometry?.dispose();
      const material = mesh.material;
      if (Array.isArray(material)) material.forEach(disposeMaterial);
      else if (material) disposeMaterial(material);
    }
  });
}

function weldGeometry(mesh: THREE.Mesh): WeldedTarget {
  const posAttr = mesh.geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
  if (!posAttr || posAttr.count === 0) throw new Error('网格没有顶点');
  const posOnly = new THREE.BufferGeometry();
  const densePositions = new Float32Array(posAttr.count * 3);
  for (let i = 0; i < posAttr.count; i++) {
    densePositions[i * 3] = posAttr.getX(i);
    densePositions[i * 3 + 1] = posAttr.getY(i);
    densePositions[i * 3 + 2] = posAttr.getZ(i);
  }
  posOnly.setAttribute('position', new THREE.BufferAttribute(densePositions, 3));
  if (mesh.geometry.index) posOnly.setIndex(mesh.geometry.index.clone());
  const merged = mergeVertices(posOnly, 1e-5);
  const positions = new Float32Array(merged.getAttribute('position').array as ArrayLike<number>);
  let indices: Uint32Array;
  if (merged.index) {
    indices = Uint32Array.from(merged.index.array as ArrayLike<number>);
  } else {
    indices = new Uint32Array(positions.length / 3);
    for (let i = 0; i < indices.length; i++) indices[i] = i;
  }
  const normals = computeVertexNormals(positions, indices);
  const bbox = new THREE.Box3();
  for (let i = 0; i < positions.length; i += 3) {
    bbox.expandByPoint(new THREE.Vector3(positions[i], positions[i + 1], positions[i + 2]));
  }
  posOnly.dispose();
  merged.dispose();
  return { positions, indices, normals, bbox };
}

/**
 * Lift a part along the body normals over the projected footprint of the other
 * parts. Inside the overlap the weight is 1; moving outwards from its boundary it
 * eases back to 0 across `transitionM` (smoothstep ramp). The ramp lives outside
 * the covered footprint so the covering shell clears the lower plate right to
 * the overlap edge, then settles to its normal level.
 */
export function liftPatchOverOtherParts(
  patch: Patch,
  grid: RegionGrid,
  otherMask: Uint8Array,
  liftM: number,
  transitionM: number,
): Patch {
  if (liftM <= 0) return patch;
  const field = signedDistanceField(otherMask, grid.cols, grid.rows);
  const fieldGrid: RegionGrid = { ...grid, sdf: field };
  const transitionCells = Math.max(0.001, transitionM / grid.cell);
  const positions = patch.positions.slice();
  for (let i = 0; i < positions.length / 3; i++) {
    const i3 = i * 3;
    const sd = sampleGridBilinear(fieldGrid, positions[i3], positions[i3 + 1]);
    let weight = 1;
    if (sd < 0) {
      // Outside the covered footprint: ease from full lift at the boundary down
      // to zero over the transition width. The covered side (sd >= 0) stays at 1,
      // including the silhouette/cut boundary, so normal lifting also expands the
      // shoulders and flanks sideways and upwards, not only the front/back depth.
      const t = 1 + sd / transitionCells;
      if (t <= 0) continue;
      weight = t * t * (3 - 2 * t);
    }
    const shift = liftM * weight;
    positions[i3] += patch.normals[i3] * shift;
    positions[i3 + 1] += patch.normals[i3 + 1] * shift;
    positions[i3 + 2] += patch.normals[i3 + 2] * shift;
  }
  return { ...patch, positions };
}

/**
 * Optional sculpt-style morphs for one part, applied to the clipped body patch
 * before thickness is added.
 *  - bend: bow the whole plate forward/backward along its widest axis;
 *  - spherize: push lower-radius vertices out toward a common spherical radius;
 *  - straighten is handled as extra envelope fairing in the shell builder.
 */
export function shapePatchForPart(
  patch: Patch,
  shape: Pick<ArmorPart, 'bend' | 'spherize'>,
): Patch {
  const bend = Math.max(-100, Math.min(100, Number.isFinite(shape.bend) ? shape.bend : 0));
  const spherize = Math.max(0, Math.min(100, Number.isFinite(shape.spherize) ? shape.spherize : 0));
  if (bend === 0 && spherize === 0) return patch;
  const count = patch.positions.length / 3;
  if (count === 0) return patch;
  const positions = patch.positions.slice();
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < count; i++) {
    for (let axis = 0; axis < 3; axis++) {
      const value = positions[i * 3 + axis];
      if (value < min[axis]) min[axis] = value;
      if (value > max[axis]) max[axis] = value;
    }
  }
  const center = [0, 1, 2].map((axis) => (min[axis] + max[axis]) * 0.5);

  if (bend !== 0) {
    const extents = [0, 1, 2].map((axis) => max[axis] - min[axis]);
    // Depth is the thinnest axis; bow across the widest of the remaining two.
    let depthAxis = 0;
    for (let axis = 1; axis < 3; axis++) if (extents[axis] < extents[depthAxis]) depthAxis = axis;
    let widthAxis = -1;
    for (let axis = 0; axis < 3; axis++) {
      if (axis === depthAxis) continue;
      if (widthAxis < 0 || extents[axis] > extents[widthAxis]) widthAxis = axis;
    }
    const halfWidth = extents[widthAxis] * 0.5;
    if (halfWidth > 1e-9) {
      const amplitude = (bend / 100) * 0.22 * halfWidth;
      for (let i = 0; i < count; i++) {
        const u = (positions[i * 3 + widthAxis] - center[widthAxis]) / halfWidth;
        positions[i * 3 + depthAxis] += amplitude * u * u;
      }
    }
  }

  if (spherize > 0) {
    const radii = new Float64Array(count);
    const sorted = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      const dx = positions[i * 3] - center[0];
      const dy = positions[i * 3 + 1] - center[1];
      const dz = positions[i * 3 + 2] - center[2];
      const r = Math.hypot(dx, dy, dz);
      radii[i] = r;
      sorted[i] = r;
    }
    sorted.sort();
    // A high-radius percentile is the target: low-radius dents move outwards to it
    // while already-round regions keep their shape. This never pushes a part inward
    // into the body, which a mean-radius target would do at the outer vertices.
    const target = sorted[Math.max(0, Math.floor((count - 1) * 0.9))];
    const t = spherize / 100;
    for (let i = 0; i < count; i++) {
      const r = radii[i];
      if (r <= 1e-9 || r >= target) continue;
      const scale = (r + (target - r) * t) / r;
      positions[i * 3] = center[0] + (positions[i * 3] - center[0]) * scale;
      positions[i * 3 + 1] = center[1] + (positions[i * 3 + 1] - center[1]) * scale;
      positions[i * 3 + 2] = center[2] + (positions[i * 3 + 2] - center[2]) * scale;
    }
  }

  const normals = Array.from(computeVertexNormals(positions, patch.indices));
  return { ...patch, positions, normals };
}

function cross2D(
  origin: [number, number],
  a: [number, number],
  b: [number, number],
): number {
  return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0]);
}

function convexHull2D(points: [number, number][]): [number, number][] {
  const sorted = points
    .slice()
    .sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]))
    .filter((point, index, list) => index === 0 || point[0] !== list[index - 1][0] || point[1] !== list[index - 1][1]);
  if (sorted.length < 3) return sorted;
  const lower: [number, number][] = [];
  for (const point of sorted) {
    while (lower.length >= 2 && cross2D(lower[lower.length - 2], lower[lower.length - 1], point) <= 0) {
      lower.pop();
    }
    lower.push(point);
  }
  const upper: [number, number][] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const point = sorted[i];
    while (upper.length >= 2 && cross2D(upper[upper.length - 2], upper[upper.length - 1], point) <= 0) {
      upper.pop();
    }
    upper.push(point);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function hullSpanAtY(hull: [number, number][], y: number): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  let touches = false;
  for (let k = 0; k < hull.length; k++) {
    const a = hull[k];
    const b = hull[(k + 1) % hull.length];
    if ((a[1] <= y && b[1] > y) || (b[1] <= y && a[1] > y)) {
      const t = (y - a[1]) / (b[1] - a[1]);
      const x = a[0] + (b[0] - a[0]) * t;
      if (x < lo) lo = x;
      if (x > hi) hi = x;
      touches = true;
    } else if (a[1] === y) {
      if (a[0] < lo) lo = a[0];
      if (a[0] > hi) hi = a[0];
      touches = true;
    }
  }
  if (!touches || !Number.isFinite(lo) || !Number.isFinite(hi) || hi - lo < 1e-9) return null;
  return [lo, hi];
}

/**
 * "Straight side from the opening boundary": for a band between at least two open
 * boundary loops, take the outermost left/right points of the upper and lower
 * boundary halves and connect each pair with a chord. A part with a single loop
 * falls back to the convex hull of its boundary vertices. Only current silhouette
 * vertices (never the opening boundary rings themselves) are pushed to the target;
 * the interior follows through a harmonic displacement field. This stays stable
 * on coarse or irregular parts where scaling every row would fold the geometry.
 */
export function straightenPatchSilhouette(patch: Patch, grid: RegionGrid, strength: number): Patch {
  const t = Math.max(0, Math.min(100, Number.isFinite(strength) ? strength : 0)) / 100;
  if (t <= 0) return patch;
  const count = patch.positions.length / 3;
  const edges = extractBoundaryEdges(patch.indices, count);
  if (edges.length < 3) return patch;
  const boundary = new Set<number>();
  for (const edge of edges) {
    boundary.add(edge.a);
    boundary.add(edge.b);
  }
  if (boundary.size < 3) return patch;
  const isBoundaryVertex = new Uint8Array(count);
  for (const i of boundary) isBoundaryVertex[i] = 1;
  const boundaryAdjacency: Set<number>[] = Array.from({ length: count }, () => new Set<number>());
  for (const edge of edges) {
    boundaryAdjacency[edge.a].add(edge.b);
    boundaryAdjacency[edge.b].add(edge.a);
  }
  const boundaryVisited = new Uint8Array(count);
  let boundaryLoopCount = 0;
  for (const start of boundary) {
    if (boundaryVisited[start]) continue;
    boundaryLoopCount++;
    const stack = [start];
    boundaryVisited[start] = 1;
    while (stack.length > 0) {
      const current = stack.pop()!;
      for (const next of boundaryAdjacency[current]) {
        if (boundaryVisited[next]) continue;
        boundaryVisited[next] = 1;
        stack.push(next);
      }
    }
  }
  let boundaryMinY = Infinity;
  let boundaryMaxY = -Infinity;
  for (const i of boundary) {
    const y = patch.positions[i * 3 + 1];
    if (y < boundaryMinY) boundaryMinY = y;
    if (y > boundaryMaxY) boundaryMaxY = y;
  }
  const boundaryMidY = (boundaryMinY + boundaryMaxY) * 0.5;
  const anchorsForAxis = (axis: 0 | 2) => {
    let topMin: [number, number] | null = null;
    let topMax: [number, number] | null = null;
    let bottomMin: [number, number] | null = null;
    let bottomMax: [number, number] | null = null;
    for (const i of boundary) {
      const value = patch.positions[i * 3 + axis];
      const y = patch.positions[i * 3 + 1];
      if (y >= boundaryMidY) {
        if (!topMin || value < topMin[0]) topMin = [value, y];
        if (!topMax || value > topMax[0]) topMax = [value, y];
      } else {
        if (!bottomMin || value < bottomMin[0]) bottomMin = [value, y];
        if (!bottomMax || value > bottomMax[0]) bottomMax = [value, y];
      }
    }
    return { topMin, topMax, bottomMin, bottomMax };
  };
  type AxisAnchors = ReturnType<typeof anchorsForAxis>;
  const hasAnchorLines = (anchors: AxisAnchors): boolean => {
    const { topMin, topMax, bottomMin, bottomMax } = anchors;
    return (
      topMin !== null &&
      topMax !== null &&
      bottomMin !== null &&
      bottomMax !== null &&
      topMin[1] - bottomMin[1] > (boundaryMaxY - boundaryMinY) * 0.2 &&
      topMax[1] - bottomMax[1] > (boundaryMaxY - boundaryMinY) * 0.2
    );
  };
  const anchorSpanAtY = (anchors: AxisAnchors, y: number): [number, number] | null => {
    const { topMin, topMax, bottomMin, bottomMax } = anchors;
    if (!topMin || !bottomMin || !topMax || !bottomMax) return null;
    const atMin = (y - bottomMin[1]) / (topMin[1] - bottomMin[1]);
    const atMax = (y - bottomMax[1]) / (topMax[1] - bottomMax[1]);
    if (atMin < 0 || atMin > 1 || atMax < 0 || atMax > 1) return null;
    const min = bottomMin[0] + (topMin[0] - bottomMin[0]) * atMin;
    const max = bottomMax[0] + (topMax[0] - bottomMax[0]) * atMax;
    if (max - min < 1e-8) return null;
    return [min, max];
  };
  const xAnchors = anchorsForAxis(0);
  const zAnchors = anchorsForAxis(2);
  const hullX = convexHull2D(
    Array.from({ length: count }, (_, i) => [patch.positions[i * 3], patch.positions[i * 3 + 1]] as [number, number]),
  );
  const hullZ = convexHull2D(
    Array.from({ length: count }, (_, i) => [patch.positions[i * 3 + 2], patch.positions[i * 3 + 1]] as [number, number]),
  );
  if (hullX.length < 3 || hullZ.length < 3) return patch;

  // Use the continuous row span of the filled region mask. Sampling only nearby
  // vertices is unreliable on a coarsely tessellated shoulder cap: a y-level can
  // contain only a handful of vertices, which would misclassify most of the
  // surface as "silhouette" and tear it sideways.
  const rowLeft = new Float64Array(grid.rows).fill(Infinity);
  const rowRight = new Float64Array(grid.rows).fill(-Infinity);
  for (let r = 0; r < grid.rows; r++) {
    const base = r * grid.cols;
    for (let c = 0; c < grid.cols; c++) {
      if (!grid.mask[base + c]) continue;
      const x = grid.minX + (c + 0.5) * grid.cell;
      if (x < rowLeft[r]) rowLeft[r] = x;
      if (x > rowRight[r]) rowRight[r] = x;
    }
  }
  const currentSpanAtY = (y: number): [number, number] | null => {
    const continuousRow = (grid.maxY - y) / grid.cell - 0.5;
    const r0 = Math.floor(continuousRow);
    const r1 = r0 + 1;
    const frac = continuousRow - r0;
    const samples: { l: number; r: number; w: number }[] = [];
    if (r0 >= 0 && r0 < grid.rows && Number.isFinite(rowLeft[r0])) {
      samples.push({ l: rowLeft[r0], r: rowRight[r0], w: 1 - frac });
    }
    if (r1 >= 0 && r1 < grid.rows && Number.isFinite(rowLeft[r1])) {
      samples.push({ l: rowLeft[r1], r: rowRight[r1], w: frac });
    }
    if (samples.length === 0) return null;
    let lo = 0;
    let hi = 0;
    let weight = 0;
    for (const sample of samples) {
      lo += sample.l * sample.w;
      hi += sample.r * sample.w;
      weight += sample.w;
    }
    if (weight <= 1e-6 || hi - lo < 1e-8) return null;
    lo /= weight;
    hi /= weight;
    return [lo, hi];
  };

  // Depth (Z) has no front-view mask to sample, so intersect the patch triangles
  // with horizontal planes. Binning this once keeps the later per-vertex lookup
  // cheap and, unlike nearby-vertex sampling, never misclassifies a sparse mesh.
  let patchMinY = Infinity;
  let patchMaxY = -Infinity;
  for (let i = 0; i < count; i++) {
    const y = patch.positions[i * 3 + 1];
    if (y < patchMinY) patchMinY = y;
    if (y > patchMaxY) patchMaxY = y;
  }
  if (!(patchMaxY - patchMinY > 1e-9)) return patch;
  const Z_BINS = 256;
  const zLow = new Float64Array(Z_BINS).fill(Infinity);
  const zHigh = new Float64Array(Z_BINS).fill(-Infinity);
  const positions = patch.positions;
  for (let bin = 0; bin < Z_BINS; bin++) {
    const planeY = patchMinY + ((bin + 0.5) / Z_BINS) * (patchMaxY - patchMinY);
    let low = Infinity;
    let high = -Infinity;
    for (let tri = 0; tri < patch.indices.length; tri += 3) {
      const ia = patch.indices[tri] * 3;
      const ib = patch.indices[tri + 1] * 3;
      const ic = patch.indices[tri + 2] * 3;
      const ya = positions[ia + 1];
      const yb = positions[ib + 1];
      const yc = positions[ic + 1];
      const edges: [number, number][] = [
        [ia, ib],
        [ib, ic],
        [ic, ia],
      ];
      for (const [a, b] of edges) {
        const ay = positions[a + 1];
        const by = positions[b + 1];
        if ((ay <= planeY && by > planeY) || (by <= planeY && ay > planeY)) {
          const z = positions[a + 2] + ((planeY - ay) / (by - ay)) * (positions[b + 2] - positions[a + 2]);
          if (z < low) low = z;
          if (z > high) high = z;
        } else if (ay === planeY) {
          const z = positions[a + 2];
          if (z < low) low = z;
          if (z > high) high = z;
        }
      }
    }
    if (Number.isFinite(low) && Number.isFinite(high)) {
      zLow[bin] = low;
      zHigh[bin] = high;
    }
  }
  for (let bin = 1; bin < Z_BINS; bin++) {
    if (!Number.isFinite(zLow[bin]) && Number.isFinite(zLow[bin - 1])) {
      zLow[bin] = zLow[bin - 1];
      zHigh[bin] = zHigh[bin - 1];
    }
  }
  for (let bin = Z_BINS - 2; bin >= 0; bin--) {
    if (!Number.isFinite(zLow[bin]) && Number.isFinite(zLow[bin + 1])) {
      zLow[bin] = zLow[bin + 1];
      zHigh[bin] = zHigh[bin + 1];
    }
  }
  const currentZSpanAtY = (y: number): [number, number] | null => {
    const f = ((y - patchMinY) / (patchMaxY - patchMinY)) * Z_BINS - 0.5;
    const r0 = Math.floor(f);
    const frac = f - r0;
    const samples: { l: number; r: number; w: number }[] = [];
    if (r0 >= 0 && r0 < Z_BINS && Number.isFinite(zLow[r0])) {
      samples.push({ l: zLow[r0], r: zHigh[r0], w: 1 - frac });
    }
    if (r0 + 1 >= 0 && r0 + 1 < Z_BINS && Number.isFinite(zLow[r0 + 1])) {
      samples.push({ l: zLow[r0 + 1], r: zHigh[r0 + 1], w: frac });
    }
    if (samples.length === 0) return null;
    let lo = 0;
    let hi = 0;
    let weight = 0;
    for (const sample of samples) {
      lo += sample.l * sample.w;
      hi += sample.r * sample.w;
      weight += sample.w;
    }
    if (weight <= 1e-6 || hi - lo < 1e-8) return null;
    return [lo / weight, hi / weight];
  };

  // The anchor chord may pass inside a convex belly/chest, which would bury the
  // armor in the body and visually just erase it. Shift the whole chord outwards
  // (parallel) by the smallest amount that clears every current silhouette row,
  // so the result is a straight outer envelope rather than a cut through the body.
  const enclosingAnchorSpan = (
    anchors: AxisAnchors,
    currentSpan: (y: number) => [number, number] | null,
  ): ((y: number) => [number, number] | null) => {
    let minShift = 0;
    let maxShift = 0;
    for (let n = 0; n <= 128; n++) {
      const y = boundaryMinY + ((boundaryMaxY - boundaryMinY) * n) / 128;
      const baseSpan = anchorSpanAtY(anchors, y);
      const current = currentSpan(y);
      if (!baseSpan || !current) continue;
      if (current[0] - baseSpan[0] < minShift) minShift = current[0] - baseSpan[0];
      if (current[1] - baseSpan[1] > maxShift) maxShift = current[1] - baseSpan[1];
    }
    return (y: number): [number, number] | null => {
      const baseSpan = anchorSpanAtY(anchors, y);
      if (!baseSpan) return null;
      const lo = baseSpan[0] + minShift;
      const hi = baseSpan[1] + maxShift;
      return hi - lo > 1e-8 ? [lo, hi] : null;
    };
  };
  const anchorTargetX = hasAnchorLines(xAnchors) ? enclosingAnchorSpan(xAnchors, currentSpanAtY) : null;
  const anchorTargetZ = hasAnchorLines(zAnchors) ? enclosingAnchorSpan(zAnchors, currentZSpanAtY) : null;
  const targetXAtY = (y: number): [number, number] | null =>
    anchorTargetX ? anchorTargetX(y) : hullSpanAtY(hullX, y);
  const targetZAtY = (y: number): [number, number] | null =>
    anchorTargetZ ? anchorTargetZ(y) : hullSpanAtY(hullZ, y);

  // Prescribe horizontal displacement only on the CURRENT silhouette vertices,
  // then let the interior follow by a harmonic (Laplacian) solve. Scaling every
  // row independently is brittle on irregular parts (e.g. a shoulder cap): tiny
  // changes in the sampled row span can create folds. A harmonic displacement
  // field distributes the same silhouette change smoothly through the whole part.
  const adjacency: Set<number>[] = Array.from({ length: count }, () => new Set<number>());
  for (let i = 0; i < patch.indices.length; i += 3) {
    const a = patch.indices[i];
    const b = patch.indices[i + 1];
    const c = patch.indices[i + 2];
    adjacency[a].add(b);
    adjacency[a].add(c);
    adjacency[b].add(a);
    adjacency[b].add(c);
    adjacency[c].add(a);
    adjacency[c].add(b);
  }
  const displacementForAxis = (
    axis: 0 | 2,
    currentSpan: (y: number) => [number, number] | null,
    targetSpan: (y: number) => [number, number] | null,
  ): Float64Array => {
    const fixed = new Uint8Array(count);
    const delta = new Float64Array(count);
    let moved = false;
    for (let i = 0; i < count; i++) {
      // A single closed boundary usually IS the visible silhouette (a front-only
      // plate). In that case those boundary points must be allowed to move. With
      // multiple loops the side silhouette is interior geometry, so keep the
      // actual opening rings pinned. Non-fixed boundary vertices stay at zero
      // displacement in the harmonic solve below.
      if (isBoundaryVertex[i] && boundaryLoopCount !== 1) continue;
      const i3 = i * 3;
      const value = patch.positions[i3 + axis];
      const y = patch.positions[i3 + 1];
      const current = currentSpan(y);
      if (!current) continue;
      const span = targetSpan(y);
      if (!span) continue;
      const eps = Math.max(1e-4, (current[1] - current[0]) * 0.01);
      const onMin = value <= current[0] + eps;
      const onMax = value >= current[1] - eps;
      if (!onMin && !onMax) continue;
      const target = onMin ? span[0] : span[1];
      fixed[i] = 1;
      delta[i] = target - value;
      if (Math.abs(delta[i]) > 1e-9) moved = true;
    }
    if (!moved) return new Float64Array(count);
    let current = delta;
    let next = new Float64Array(count);
    for (let iteration = 0; iteration < 6000; iteration++) {
      next.set(current);
      let maxChange = 0;
      for (let i = 0; i < count; i++) {
        if (fixed[i] || isBoundaryVertex[i]) continue;
        const neighbors = adjacency[i];
        if (neighbors.size === 0) continue;
        let total = 0;
        for (const j of neighbors) total += current[j];
        const value = total / neighbors.size;
        const change = Math.abs(value - current[i]);
        if (change > maxChange) maxChange = change;
        next[i] = value;
      }
      [current, next] = [next, current];
      if (maxChange < 1e-7) break;
    }
    return current;
  };
  const displacementX = displacementForAxis(0, currentSpanAtY, targetXAtY);
  // For depth we remap the whole row (not just the outermost vertex): the side
  // silhouette then becomes straight without leaving a ridge along the centre of
  // the chest/back. Boundary-ring vertices are still pinned.
  const displacementZ = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    if (isBoundaryVertex[i]) continue;
    const i3 = i * 3;
    const y = patch.positions[i3 + 1];
    const current = currentZSpanAtY(y);
    const target = targetZAtY(y);
    if (!current || !target) continue;
    const u = (patch.positions[i3 + 2] - current[0]) / (current[1] - current[0]);
    displacementZ[i] = target[0] + u * (target[1] - target[0]) - patch.positions[i3 + 2];
  }
  const nextPositions = patch.positions.slice();
  let moved = false;
  for (let i = 0; i < count; i++) {
    if (displacementX[i] !== 0) {
      nextPositions[i * 3] += displacementX[i] * t;
      moved = true;
    }
    if (displacementZ[i] !== 0) {
      nextPositions[i * 3 + 2] += displacementZ[i] * t;
      moved = true;
    }
  }
  if (!moved) return patch;
  const normals = Array.from(computeVertexNormals(nextPositions, patch.indices));
  return { ...patch, positions: nextPositions, normals };
}

function fileBaseName(name: string): string {
  return name.replace(/\.[^.]+$/, '');
}

function extOf(name: string): string {
  const idx = name.lastIndexOf('.');
  return idx === -1 ? '' : name.slice(idx + 1).toLowerCase();
}

export class ArmorEngine {
  private container: HTMLElement;
  private scene = new THREE.Scene();
  private camera: THREE.OrthographicCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  private callbacks: EngineCallbacks;

  private view: ViewName = 'front';
  private aspect = 1;
  private frame = { centerX: 0, centerY: 0.95, centerZ: 0, width: 1, height: 1.9, depth: 0.4 };
  private isPaintMode = false;
  private disposed = false;
  private raf = 0;

  private modelGroup = new THREE.Group();
  private targets: TargetUnit[] = [];
  private activeTarget: TargetUnit | null = null;
  private proxyMesh: THREE.Mesh | null = null;
  private clay: ClaySet | null = null;
  private pedestal: THREE.Group | null = null;

  private marksGroup = new THREE.Group();
  private armorMeshes: THREE.Mesh[] = [];
  private armorVisible = true;
  private armorMaterials: [THREE.MeshStandardMaterial, THREE.MeshStandardMaterial] | null = null;

  private raycaster = new THREE.Raycaster();
  private penAnchors: PenAnchor[] = [];
  private penPointerId: number | null = null;
  private penHover: Vec2 | null = null;
  private penOverlay = new THREE.Group();
  private previewTube: THREE.Mesh | null = null;
  private previewMirrorTube: THREE.Mesh | null = null;
  private symmetryX = false;
  private brushCursor: HTMLDivElement;
  private seedMarker!: THREE.Group;
  private hasSeedMarker = false;

  private resizeObserver: ResizeObserver;

  constructor(container: HTMLElement, callbacks: EngineCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;
    if (getComputedStyle(container).position === 'static') {
      container.style.position = 'relative';
    }

    const rect = container.getBoundingClientRect();
    this.aspect = Math.max(0.1, rect.width / Math.max(1, rect.height));

    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 60);
    this.camera.position.set(0, 0.95, 5);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.domElement.className = 'viewport-canvas';
    this.renderer.domElement.setAttribute('aria-label', '三维铠甲工作视图');
    container.appendChild(this.renderer.domElement);

    this.brushCursor = document.createElement('div');
    this.brushCursor.className = 'brush-cursor';
    this.brushCursor.innerHTML = '<span></span>';
    container.appendChild(this.brushCursor);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.085;
    this.controls.screenSpacePanning = true;
    this.controls.rotateSpeed = 0.8;
    this.controls.zoomSpeed = 0.95;
    this.controls.panSpeed = 0.78;
    this.controls.minZoom = 0.45;
    this.controls.maxZoom = 5.5;
    this.controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.PAN,
    };
    this.controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };
    this.controls.addEventListener('change', this.onControlsChange);

    this.scene.add(this.modelGroup);
    this.scene.add(this.marksGroup);
    this.marksGroup.name = 'opening_marks';
    this.penOverlay.name = 'pen_tool_overlay';
    this.scene.add(this.penOverlay);
    this.setupEnvironment();
    this.setupLights();
    this.setupSeedMarker();

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    this.handleResize();
    this.bindPointerEvents();
    this.tick();
  }

  // ---------------------------------------------------------------------------
  // Scene setup
  // ---------------------------------------------------------------------------

  private setupEnvironment(): void {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const envScene = new RoomEnvironment();
    this.scene.environment = pmrem.fromScene(envScene, 0.04).texture;
    this.scene.environmentIntensity = 0.52;
    pmrem.dispose();
  }

  private setupLights(): void {
    const hemi = new THREE.HemisphereLight(0xfff2de, 0x27231f, 0.34);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffefd9, 1.55);
    key.position.set(2.5, 3.7, 3.2);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.left = -2.2;
    key.shadow.camera.right = 2.2;
    key.shadow.camera.top = 3.1;
    key.shadow.camera.bottom = -0.6;
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 10;
    key.shadow.bias = -0.00035;
    key.shadow.normalBias = 0.012;
    key.shadow.radius = 3.5;
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xb7d3ff, 0.82);
    rim.position.set(-3.0, 2.0, -2.6);
    this.scene.add(rim);

    const face = new THREE.DirectionalLight(0xffe1be, 0.3);
    face.position.set(-1.2, 1.1, 3.0);
    this.scene.add(face);
  }

  private setupSeedMarker(): void {
    const group = new THREE.Group();
    const material = new THREE.MeshBasicMaterial({
      color: 0xffc56a,
      transparent: true,
      opacity: 0.94,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    const outer = new THREE.Mesh(new THREE.RingGeometry(0.020, 0.0255, 40), material);
    const inner = new THREE.Mesh(new THREE.RingGeometry(0.0055, 0.0085, 28), material);
    group.add(outer, inner);
    group.renderOrder = 30;
    outer.renderOrder = 30;
    inner.renderOrder = 30;
    const crossMat = new THREE.LineBasicMaterial({
      color: 0xffc56a,
      transparent: true,
      opacity: 0.9,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });
    const points = [
      new THREE.Vector3(-0.032, 0, 0),
      new THREE.Vector3(-0.015, 0, 0),
      new THREE.Vector3(0.015, 0, 0),
      new THREE.Vector3(0.032, 0, 0),
      new THREE.Vector3(0, -0.032, 0),
      new THREE.Vector3(0, -0.015, 0),
      new THREE.Vector3(0, 0.015, 0),
      new THREE.Vector3(0, 0.032, 0),
    ];
    const crossGeo = new THREE.BufferGeometry().setFromPoints(points);
    const cross = new THREE.LineSegments(crossGeo, crossMat);
    cross.renderOrder = 30;
    group.add(cross);
    group.visible = false;
    this.seedMarker = group;
    this.scene.add(group);
  }

  private buildPedestal(width: number, depth: number): void {
    if (this.pedestal) {
      this.scene.remove(this.pedestal);
      disposeObject(this.pedestal);
      this.pedestal = null;
    }
    const radius = Math.max(0.58, Math.min(1.35, Math.max(width, depth) * 0.56));
    const group = new THREE.Group();
    const plate = new THREE.Mesh(
      new THREE.CylinderGeometry(radius, radius * 1.015, 0.036, 96, 1, false),
      new THREE.MeshStandardMaterial({ color: 0x17191d, metalness: 0.38, roughness: 0.62 }),
    );
    plate.position.y = -0.018;
    plate.receiveShadow = true;
    plate.castShadow = true;
    group.add(plate);

    const rim = new THREE.Mesh(
      new THREE.TorusGeometry(radius * 0.955, 0.0028, 8, 144),
      new THREE.MeshBasicMaterial({ color: 0xa9804f, toneMapped: false }),
    );
    rim.rotation.x = Math.PI / 2;
    rim.position.y = 0.0008;
    group.add(rim);

    const innerRing = new THREE.Mesh(
      new THREE.TorusGeometry(radius * 0.82, 0.0012, 6, 128),
      new THREE.MeshBasicMaterial({ color: 0x5c5144, toneMapped: false, transparent: true, opacity: 0.55 }),
    );
    innerRing.rotation.x = Math.PI / 2;
    innerRing.position.y = 0.0008;
    group.add(innerRing);

    this.pedestal = group;
    this.scene.add(group);
  }

  // ---------------------------------------------------------------------------
  // Model loading and normalization
  // ---------------------------------------------------------------------------

  private makeGLTFLoader(urlMap?: Map<string, string>): { loader: GLTFLoader; cleanup: () => void } {
    const manager = new THREE.LoadingManager();
    if (urlMap) {
      manager.setURLModifier((url) => {
        const clean = decodeURIComponent(url.split('?')[0]);
        const name = clean.split('/').pop() || clean;
        return urlMap.get(clean) || urlMap.get(name) || url;
      });
    }
    const draco = new DRACOLoader(manager);
    draco.setDecoderPath('/draco/');
    const loader = new GLTFLoader(manager);
    loader.setDRACOLoader(draco);
    loader.setMeshoptDecoder(MeshoptDecoder);
    return { loader, cleanup: () => draco.dispose() };
  }

  private async parseFileSet(files: File[]): Promise<THREE.Object3D> {
    if (files.length === 0) throw new Error('没有选择文件');
    const main = files.find((f) => ['glb', 'gltf', 'obj', 'stl', 'fbx'].includes(extOf(f.name)));
    if (!main) throw new Error('暂不支持这个格式，请使用 GLB、GLTF、OBJ、STL 或 FBX。');
    const ext = extOf(main.name);
    const urlMap = new Map<string, string>();
    const urls: string[] = [];
    for (const f of files) {
      if (f === main && (ext === 'glb' || ext === 'obj' || ext === 'stl' || ext === 'fbx')) continue;
      const u = URL.createObjectURL(f);
      urlMap.set(f.name, u);
      urls.push(u);
    }
    try {
      if (ext === 'glb' || ext === 'gltf') {
        if (ext === 'glb') {
          const buffer = await main.arrayBuffer();
          const { loader, cleanup } = this.makeGLTFLoader();
          try {
            const gltf = await loader.parseAsync(buffer, '');
            return gltf.scene;
          } finally {
            cleanup();
          }
        }
        const text = await main.text();
        const { loader, cleanup } = this.makeGLTFLoader(urlMap);
        try {
          const gltf = await loader.parseAsync(text, '');
          return gltf.scene;
        } finally {
          cleanup();
        }
      }
      if (ext === 'obj') {
        return new OBJLoader().parse(await main.text());
      }
      if (ext === 'stl') {
        const geometry = new STLLoader().parse(await main.arrayBuffer());
        geometry.computeVertexNormals();
        const mesh = new THREE.Mesh(
          geometry,
          new THREE.MeshStandardMaterial({ color: 0xbbb4aa, roughness: 0.76, metalness: 0.02 }),
        );
        return new THREE.Group().add(mesh);
      }
      if (ext === 'fbx') {
        const manager = new THREE.LoadingManager();
        manager.setURLModifier((url) => {
          const clean = decodeURIComponent(url.split('?')[0]);
          const name = clean.split('/').pop() || clean;
          return urlMap.get(clean) || urlMap.get(name) || url;
        });
        const loader = new FBXLoader(manager);
        const fbx = loader.parse(await main.arrayBuffer(), '');
        return fbx;
      }
      throw new Error('暂不支持这个格式，请使用 GLB、GLTF、OBJ、STL 或 FBX。');
    } finally {
      for (const u of urls) URL.revokeObjectURL(u);
    }
  }

  async loadFiles(files: File[]): Promise<ModelInfo> {
    const main = files.find((f) => ['glb', 'gltf', 'obj', 'stl', 'fbx'].includes(extOf(f.name)));
    if (!main) throw new Error('暂不支持这个格式，请使用 GLB、GLTF、OBJ、STL 或 FBX。');
    const root = await this.parseFileSet(files);
    return this.installModel(root, false, fileBaseName(main.name), main.name);
  }

  async loadSample(): Promise<ModelInfo> {
    const { loader, cleanup } = this.makeGLTFLoader();
    try {
      const gltf = await loader.loadAsync('/sample/human-base.glb');
      return this.installModel(gltf.scene, true, '人体素模', 'human-base.glb');
    } finally {
      cleanup();
    }
  }

  private clearModel(): void {
    this.modelGroup.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.isMesh) {
        mesh.geometry?.dispose();
        const material = mesh.material;
        if (Array.isArray(material)) material.forEach(disposeMaterial);
        else if (material) disposeMaterial(material);
      }
    });
    this.modelGroup.clear();
    this.targets = [];
    this.activeTarget = null;
    if (this.proxyMesh) {
      this.proxyMesh.geometry.dispose();
      this.proxyMesh = null;
    }
    if (this.clay) {
      this.clay.body.dispose();
      this.clay.dark.dispose();
      this.clay.bone.dispose();
      this.clay = null;
    }
    this.clearArmor();
    this.cancelDrawing();
    this.clearMarks();
    this.setSeedMarker(null);
  }

  private installModel(
    root: THREE.Object3D,
    isSample: boolean,
    displayName: string,
    sourceName: string,
  ): ModelInfo {
    root.updateMatrixWorld(true);
    const collected: { source: THREE.Mesh; geometry: THREE.BufferGeometry; material: THREE.Material | THREE.Material[]; name: string }[] = [];
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.geometry) return;
      const posAttr = mesh.geometry.getAttribute('position');
      if (!posAttr || posAttr.count === 0) return;
      const g = mesh.geometry.clone();
      // A static snapshot is all this tool needs. Dropping 300+ avatar morph targets
      // before cloning keeps raycasting and drawing responsive.
      if (isSample && mesh.morphTargetDictionary) {
        const pos = g.getAttribute('position') as THREE.BufferAttribute;
        const morphs = g.morphAttributes.position;
        for (const [name, influence] of Object.entries(SAMPLE_MORPH_PRESET)) {
          const idx = mesh.morphTargetDictionary[name];
          if (idx === undefined || !morphs || !morphs[idx] || influence === 0) continue;
          const delta = morphs[idx];
          for (let i = 0; i < pos.count; i++) {
            pos.setXYZ(
              i,
              pos.getX(i) + delta.getX(i) * influence,
              pos.getY(i) + delta.getY(i) * influence,
              pos.getZ(i) + delta.getZ(i) * influence,
            );
          }
        }
      }
      g.morphAttributes = {};
      g.applyMatrix4(mesh.matrixWorld);
      // A negative-scale node mirrors the geometry and flips its triangles' winding.
      // Flip them back before welding so the normal offset still grows outward.
      if (mesh.matrixWorld.determinant() < 0) {
        if (!g.index) {
          const ids = new Uint32Array(g.getAttribute('position').count);
          for (let i = 0; i < ids.length; i++) ids[i] = i;
          g.setIndex(new THREE.BufferAttribute(ids, 1));
        }
        const indexArray = g.index!.array as unknown as { [n: number]: number };
        for (let t = 0; t < g.index!.count; t += 3) {
          const swap = indexArray[t + 1];
          indexArray[t + 1] = indexArray[t + 2];
          indexArray[t + 2] = swap;
        }
        g.index!.needsUpdate = true;
      }
      g.computeBoundingBox();
      g.computeBoundingSphere();
      collected.push({
        source: mesh,
        geometry: g,
        material: mesh.material,
        name: mesh.name || 'Mesh',
      });
    });
    if (collected.length === 0) {
      throw new Error('这个文件里没有可用的网格。');
    }

    const union = new THREE.Box3();
    for (const item of collected) union.union(item.geometry.boundingBox as THREE.Box3);
    const size = union.getSize(new THREE.Vector3());
    if (!(size.y > 1e-6)) throw new Error('模型高度为零，无法作为制作对象。');

    const scale = NORMALIZED_HEIGHT / size.y;
    const cx = (union.min.x + union.max.x) * 0.5;
    const cz = (union.min.z + union.max.z) * 0.5;
    const minY = union.min.y;

    this.clearModel();

    this.clay = isSample ? createClayMaterials() : null;
    const unitCandidates: TargetUnit[] = [];
    const usedNames = new Map<string, number>();

    for (const item of collected) {
      const g = item.geometry;
      g.translate(-cx, -minY, -cz);
      g.scale(scale, scale, scale);
      g.computeBoundingBox();
      g.computeBoundingSphere();

      const baseName = item.name || 'Mesh';
      const seen = usedNames.get(baseName) ?? 0;
      usedNames.set(baseName, seen + 1);
      const uniqueName = seen === 0 ? baseName : `${baseName} ${seen + 1}`;

      let material: THREE.Material | THREE.Material[];
      if (isSample && this.clay) {
        const lower = baseName.toLowerCase();
        if (lower.includes('eye')) material = this.clay.dark;
        else if (lower.includes('teeth') || lower.includes('tooth')) material = this.clay.bone;
        else material = this.clay.body;
      } else if (Array.isArray(item.material)) {
        material = item.material.map((m) => m.clone());
      } else {
        material = item.material.clone();
      }

      const mesh = new THREE.Mesh(g, material);
      mesh.name = uniqueName;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.modelGroup.add(mesh);

      let weld: WeldedTarget;
      try {
        weld = weldGeometry(mesh);
      } catch (err) {
        console.warn('Skipping mesh that could not be welded', uniqueName, err);
        continue;
      }
      const triangles = (g.index ? g.index.count : g.getAttribute('position').count) / 3;
      unitCandidates.push({
        id: `mesh-${unitCandidates.length}`,
        name: uniqueName,
        mesh,
        triangles: Math.round(triangles),
        weld,
      });
    }
    this.targets = unitCandidates;

    const modelBounds = new THREE.Box3().setFromObject(this.modelGroup);
    const modelSize = modelBounds.getSize(new THREE.Vector3());
    const modelCenter = modelBounds.getCenter(new THREE.Vector3());
    this.frame = {
      centerX: modelCenter.x,
      centerY: modelCenter.y,
      centerZ: modelCenter.z,
      width: modelSize.x,
      height: modelSize.y,
      depth: modelSize.z,
    };
    this.buildPedestal(modelSize.x, modelSize.z);

    let defaultTarget: TargetUnit | null = null;
    for (const unit of this.targets) {
      if (!defaultTarget) {
        defaultTarget = unit;
        continue;
      }
      const a = defaultTarget.weld.bbox.getSize(new THREE.Vector3());
      const b = unit.weld.bbox.getSize(new THREE.Vector3());
      const volA = a.x * a.y * a.z;
      const volB = b.x * b.y * b.z;
      if (volB > volA) defaultTarget = unit;
    }
    const body = this.targets.find((t) => t.name.toLowerCase() === 'body');
    if (body) defaultTarget = body;
    if (!defaultTarget) throw new Error('没有找到可用作制作对象的网格。');

    this.selectTarget(defaultTarget.id);
    this.view = 'front';
    this.positionCamera('front');

    return {
      name: displayName,
      sourceName,
      meshes: this.targets.map((t) => ({ id: t.id, name: t.name, triangles: t.triangles })),
      defaultTargetId: defaultTarget.id,
      isSample,
      heightMeters: NORMALIZED_HEIGHT,
    };
  }

  selectTarget(id: string): TargetInfo | null {
    const unit = this.targets.find((t) => t.id === id);
    if (!unit) return null;
    this.activeTarget = unit;
    if (this.proxyMesh) {
      this.proxyMesh.geometry.dispose();
      this.proxyMesh = null;
    }
    const proxyGeo = new THREE.BufferGeometry();
    proxyGeo.setAttribute('position', new THREE.BufferAttribute(unit.weld.positions, 3));
    proxyGeo.setIndex(new THREE.BufferAttribute(unit.weld.indices, 1));
    this.proxyMesh = new THREE.Mesh(
      proxyGeo,
      new THREE.MeshBasicMaterial({ visible: false, side: THREE.DoubleSide }),
    );
    this.proxyMesh.updateMatrixWorld(true);
    this.clearArmor();
    this.cancelDrawing();
    return { id: unit.id, name: unit.name, triangles: unit.triangles };
  }

  hasActiveTarget(): boolean {
    return !!this.activeTarget;
  }

  // ---------------------------------------------------------------------------
  // Camera and view
  // ---------------------------------------------------------------------------

  private handleResize(): void {
    const rect = this.container.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    this.aspect = width / height;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
    this.camera.left = -1;
    this.camera.right = 1;
    this.camera.top = 1;
    this.camera.bottom = -1;
    this.positionCamera(this.isPaintMode ? 'front' : this.view);
  }

  private positionCamera(view: ViewName): void {
    const halfHeight = Math.max(this.frame.height * 0.5, this.frame.width * 0.5 / this.aspect) * 1.15;
    this.camera.left = -halfHeight * this.aspect;
    this.camera.right = halfHeight * this.aspect;
    this.camera.top = halfHeight;
    this.camera.bottom = -halfHeight;
    this.camera.zoom = 1;
    this.camera.updateProjectionMatrix();

    const target = new THREE.Vector3(this.frame.centerX, this.frame.centerY, this.frame.centerZ);
    const dist = 6;
    let offset: THREE.Vector3;
    if (view === 'front') offset = new THREE.Vector3(0, 0, dist);
    else if (view === 'back') offset = new THREE.Vector3(0, 0, -dist);
    else if (view === 'side') offset = new THREE.Vector3(dist, 0, 0);
    else offset = new THREE.Vector3(2.35, 0.88, 5.1).normalize().multiplyScalar(dist);

    this.camera.up.set(0, 1, 0);
    this.camera.position.copy(target).add(offset);
    this.controls.target.copy(target);
    this.camera.lookAt(target);
    this.controls.update();
    this.updateSeedVisibility();
  }

  private refreshArmorVisibility(): void {
    for (const mesh of this.armorMeshes) {
      mesh.visible = this.armorVisible && !this.isPaintMode;
    }
    // Under the finished plate the red drafting marks would read as a glowing rim.
    // Hide them whenever armour is on; they come back with the clay comparison view.
    this.marksGroup.visible = !this.armorMeshes.some((mesh) => mesh.visible);
    this.updateSeedVisibility();
  }

  setView(view: ViewName): void {
    if (this.isPaintMode) {
      view = 'front';
    }
    this.view = view;
    this.positionCamera(view);
    this.callbacks.onViewChange?.(view);
  }

  private onControlsChange = (): void => {
    if (this.isPaintMode) return;
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    let next: ViewName = 'free';
    if (dir.z > 0.998) next = 'front';
    else if (dir.z < -0.998) next = 'back';
    else if (dir.x > 0.998) next = 'side';
    if (next !== this.view) {
      this.view = next;
      this.callbacks.onViewChange?.(next);
    }
  };

  // ---------------------------------------------------------------------------
  // Paint mode and brush input
  // ---------------------------------------------------------------------------

  setPaintMode(active: boolean): void {
    if (this.isPaintMode === active) return;
    this.isPaintMode = active;
    this.controls.enableRotate = !active;
    this.controls.mouseButtons = {
      LEFT: active ? null : THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: active ? null : THREE.MOUSE.PAN,
    };
    this.controls.touches = active
      ? { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN }
      : { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };
    this.cancelDrawing();
    if (active) {
      this.view = 'front';
      this.positionCamera('front');
      this.callbacks.onViewChange?.('front');
      this.updateCursorVisibility(false);
    } else {
      this.brushCursor.classList.remove('is-visible', 'is-drawing');
    }
    this.refreshArmorVisibility();
  }

  setSymmetryX(active: boolean): void {
    if (this.symmetryX === active) return;
    this.symmetryX = active;
    if (this.isPaintMode) this.rebuildPenPreview();
  }

  private updateCursorVisibility(visible: boolean): void {
    this.brushCursor.classList.toggle('is-visible', visible && this.isPaintMode);
  }

  private pointerNdc(clientX: number, clientY: number): THREE.Vector2 {
    const rect = this.renderer.domElement.getBoundingClientRect();
    return new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
  }

  /** Project a pointer event onto the front-view XY drafting plane (no surface hit needed). */
  private frontPlanePoint(clientX: number, clientY: number): THREE.Vector2 | null {
    const ndc = this.pointerNdc(clientX, clientY);
    this.raycaster.setFromCamera(ndc, this.camera);
    const ray = this.raycaster.ray;
    if (Math.abs(ray.direction.z) < 1e-8) return null;
    const t = -ray.origin.z / ray.direction.z;
    if (t < 0) return null;
    const point = ray.origin.clone().addScaledVector(ray.direction, t);
    return new THREE.Vector2(point.x, point.y);
  }

  /** Front/back depth at which the cutting-plane outline is shown in the 3D scene. */
  private cutPlaneDepth(): { front: number; back: number } {
    const box = this.activeTarget?.weld.bbox;
    if (!box) return { front: 0.24, back: -0.24 };
    const margin = Math.max(0.18, (box.max.z - box.min.z) * 0.22 + 0.06);
    return { front: box.max.z + margin, back: box.min.z - margin };
  }

  private clearPreviewTubes(): void {
    for (const tube of [this.previewTube, this.previewMirrorTube]) {
      if (!tube) continue;
      this.scene.remove(tube);
      tube.geometry.dispose();
      (tube.material as THREE.Material).dispose();
    }
    this.previewTube = null;
    this.previewMirrorTube = null;
    for (const child of [...this.penOverlay.children]) {
      this.penOverlay.remove(child);
      const mesh = child as THREE.Mesh;
      mesh.geometry?.dispose();
      const material = mesh.material;
      if (Array.isArray(material)) material.forEach((item) => item.dispose());
      else if (material) material.dispose();
    }
  }

  /** Convert a screen-pixel distance to world units at the current ortho zoom. */
  private penPixelWorld(pixels: number): number {
    const width = Math.max(1, this.renderer.domElement.getBoundingClientRect().width);
    return (((this.camera.right - this.camera.left) / this.camera.zoom) * pixels) / width;
  }

  private updatePenHandle(anchor: PenAnchor, p: THREE.Vector2): void {
    const dx = p.x - anchor.pos[0];
    const dy = p.y - anchor.pos[1];
    if (Math.hypot(dx, dy) > this.penPixelWorld(1.6)) {
      anchor.handleOut = [p.x, p.y];
      anchor.handleIn = [anchor.pos[0] - dx, anchor.pos[1] - dy];
    } else {
      anchor.handleOut = undefined;
      anchor.handleIn = undefined;
    }
  }

  private penPreviewSegments(): BezierSegment2D[] {
    const segments = bezierSegmentsFromPen(this.penAnchors, false);
    if (this.penPointerId === null && this.penHover && this.penAnchors.length > 0) {
      const last = this.penAnchors[this.penAnchors.length - 1];
      if (Math.hypot(this.penHover[0] - last.pos[0], this.penHover[1] - last.pos[1]) > 0.003) {
        segments.push(...bezierSegmentsFromPen([last, { pos: this.penHover }], false));
      }
    }
    return segments;
  }

  private addPenMarker(point: Vec2, z: number): void {
    const geometry = new THREE.SphereGeometry(Math.max(0.0045, this.penPixelWorld(3.8)), 12, 8);
    const material = new THREE.MeshBasicMaterial({
      color: 0xffe7bc,
      depthTest: false,
      depthWrite: false,
      transparent: true,
      opacity: 0.98,
      toneMapped: false,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(point[0], point[1], z);
    mesh.renderOrder = 30;
    this.penOverlay.add(mesh);
  }

  private rebuildPenPreview(): void {
    this.clearPreviewTubes();
    if (!this.isPaintMode) return;
    const z = this.cutPlaneDepth().front;
    const segments = this.penPreviewSegments();
    if (segments.length > 0) {
      const make = (parts: BezierSegment2D[]): THREE.Mesh | null => {
        const pts = sampleBezierSegments(parts, 14).map(([x, y]) => new THREE.Vector3(x, y, z));
        return this.makeTube(pts, '#ff7b64', 0.98, STROKE_RADIUS_M * 0.9);
      };
      this.previewTube = make(segments);
      if (this.previewTube) this.scene.add(this.previewTube);
      if (this.symmetryX && !isSelfMirroredBezier(segments)) {
        this.previewMirrorTube = make(mirrorBezierSegments(segments));
        if (this.previewMirrorTube) this.scene.add(this.previewMirrorTube);
      }
    }
    // PS-style handles: a thin tangent line with its handle end beside the active anchor.
    const active = this.penAnchors[this.penAnchors.length - 1];
    if (active) {
      for (const handle of [active.handleIn, active.handleOut]) {
        if (!handle) continue;
        const tube = this.makeTube(
          [
            new THREE.Vector3(active.pos[0], active.pos[1], z),
            new THREE.Vector3(handle[0], handle[1], z),
          ],
          '#ffd086',
          0.84,
          STROKE_RADIUS_M * 0.32,
        );
        if (tube) this.penOverlay.add(tube);
      }
      if (active.handleIn) this.addPenMarker(active.handleIn, z);
      if (active.handleOut) this.addPenMarker(active.handleOut, z);
    }
    for (const anchor of this.penAnchors) this.addPenMarker(anchor.pos, z);
  }

  private cancelDrawing(): void {
    this.clearPreviewTubes();
    this.penAnchors = [];
    this.penPointerId = null;
    this.penHover = null;
    this.brushCursor.classList.remove('is-drawing');
  }

  /** Enter / double-click: keep the current anchors as an open cut curve. */
  finishPenDraft(): boolean {
    if (!this.isPaintMode || this.penAnchors.length < 2) return false;
    this.completePen(false);
    return true;
  }

  /** Escape in pen mode: discard only the in-progress curve first, not the mode. */
  cancelPenDraft(): boolean {
    if (!this.isPaintMode || this.penAnchors.length === 0) return false;
    this.cancelDrawing();
    return true;
  }

  removeLastPenAnchor(): boolean {
    if (!this.isPaintMode || this.penAnchors.length === 0) return false;
    this.penAnchors.pop();
    this.penPointerId = null;
    this.rebuildPenPreview();
    return true;
  }

  private completePen(closed: boolean): void {
    const segments = bezierSegmentsFromPen(this.penAnchors, closed);
    this.cancelDrawing();
    if (segments.length === 0) return;
    const strokes: BezierSegment2D[][] = [segments];
    if (this.symmetryX && !isSelfMirroredBezier(segments)) {
      strokes.push(mirrorBezierSegments(segments));
    }
    this.callbacks.onStrokeEnd?.(strokes);
  }

  private onPointerDown = (event: PointerEvent): void => {
    if (!this.isPaintMode || !this.activeTarget) return;
    if (event.button !== 0) return;
    const p = this.frontPlanePoint(event.clientX, event.clientY);
    if (!p) return;
    if (event.shiftKey) {
      this.callbacks.onSeedPick?.({ x: p.x, y: p.y, z: this.cutPlaneDepth().front });
      event.preventDefault();
      return;
    }
    event.preventDefault();
    if (this.penPointerId !== null) return;
    // Clicking the first anchor closes the Bézier path (Photoshop pen behaviour).
    if (
      this.penAnchors.length >= 2 &&
      Math.hypot(p.x - this.penAnchors[0].pos[0], p.y - this.penAnchors[0].pos[1]) <=
        this.penPixelWorld(10)
    ) {
      this.completePen(true);
      return;
    }
    const last = this.penAnchors[this.penAnchors.length - 1];
    if (last && Math.hypot(p.x - last.pos[0], p.y - last.pos[1]) <= 0.0035) return;
    this.penAnchors.push({ pos: [p.x, p.y] });
    this.penPointerId = event.pointerId;
    this.penHover = null;
    this.brushCursor.classList.add('is-drawing');
    this.rebuildPenPreview();
    try {
      this.renderer.domElement.setPointerCapture(event.pointerId);
    } catch {
      /* pointer capture can be unavailable for synthetic events */
    }
  };

  private onPointerMove = (event: PointerEvent): void => {
    if (!this.isPaintMode || !this.activeTarget) {
      this.updateCursorVisibility(false);
      return;
    }
    const rect = this.container.getBoundingClientRect();
    this.brushCursor.style.transform = `translate(${event.clientX - rect.left}px, ${event.clientY - rect.top}px)`;
    const p = this.frontPlanePoint(event.clientX, event.clientY);
    this.updateCursorVisibility(!!p);
    if (!p) return;
    if (this.penPointerId === event.pointerId) {
      if ((event.buttons & 1) === 0) return;
      const last = this.penAnchors[this.penAnchors.length - 1];
      if (!last) return;
      this.updatePenHandle(last, p);
      this.rebuildPenPreview();
      return;
    }
    if (this.penAnchors.length > 0 && this.penPointerId === null) {
      this.penHover = [p.x, p.y];
      this.rebuildPenPreview();
    }
  };

  private onPointerUp = (event: PointerEvent): void => {
    if (this.penPointerId !== event.pointerId) return;
    try {
      this.renderer.domElement.releasePointerCapture(event.pointerId);
    } catch {
      /* noop */
    }
    const p = this.frontPlanePoint(event.clientX, event.clientY);
    const last = this.penAnchors[this.penAnchors.length - 1];
    if (p && last) this.updatePenHandle(last, p);
    this.penPointerId = null;
    this.penHover = null;
    this.brushCursor.classList.remove('is-drawing');
    this.rebuildPenPreview();
  };

  private onDoubleClick = (event: MouseEvent): void => {
    if (!this.isPaintMode || this.penAnchors.length < 2) return;
    event.preventDefault();
    this.finishPenDraft();
  };

  private onPointerCancel = (): void => {
    if (this.penPointerId !== null) {
      this.penAnchors.pop();
      this.penPointerId = null;
      this.penHover = null;
      this.brushCursor.classList.remove('is-drawing');
      this.rebuildPenPreview();
    }
  };

  private onPointerLeave = (): void => {
    if (this.penPointerId !== null) return;
    this.updateCursorVisibility(false);
    if (this.penHover) {
      this.penHover = null;
      this.rebuildPenPreview();
    }
  };

  private onContextMenu = (event: MouseEvent): void => {
    if (!this.isPaintMode) return;
    event.preventDefault();
    this.callbacks.onExitPaint?.();
  };

  private bindPointerEvents(): void {
    const el = this.renderer.domElement;
    el.addEventListener('pointerdown', this.onPointerDown);
    el.addEventListener('pointermove', this.onPointerMove);
    el.addEventListener('pointerup', this.onPointerUp);
    el.addEventListener('pointercancel', this.onPointerCancel);
    el.addEventListener('pointerleave', this.onPointerLeave);
    el.addEventListener('dblclick', this.onDoubleClick);
    el.addEventListener('contextmenu', this.onContextMenu);
  }

  // ---------------------------------------------------------------------------
  // Opening marks, region solving, armour generation
  // ---------------------------------------------------------------------------

  private clearMarks(): void {
    while (this.marksGroup.children.length > 0) {
      const child = this.marksGroup.children.pop() as THREE.Mesh;
      child.geometry?.dispose();
      const mat = child.material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else mat?.dispose();
    }
  }

  private makeTube(
    points: THREE.Vector3[],
    color: string,
    opacity: number,
    radius = STROKE_RADIUS_M,
  ): THREE.Mesh | null {
    if (points.length < 2) return null;
    const curve = new THREE.CatmullRomCurve3(points, false, 'centripetal', 0.5);
    const segments = Math.min(1600, Math.max(16, Math.round(points.length * 4)));
    const geometry = new THREE.TubeGeometry(curve, segments, radius, 7, false);
    const material = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color),
      transparent: opacity < 1,
      opacity,
      depthTest: true,
      depthWrite: false,
      toneMapped: false,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.renderOrder = 8;
    return mesh;
  }

  syncOpenings(openings: Opening[]): void {
    this.clearMarks();
    const depth = this.cutPlaneDepth();
    for (const opening of openings) {
      if (!opening.enabled) continue;
      if (opening.bezier && opening.bezier.length > 0) {
        const xy = sampleBezierSegments(opening.bezier, 8);
        const front = xy.map(([x, y]) => new THREE.Vector3(x, y, depth.front));
        const back = xy.map(([x, y]) => new THREE.Vector3(x, y, depth.back));
        const frontTube = this.makeTube(front, opening.color, 0.96, STROKE_RADIUS_M * 0.95);
        const backTube = this.makeTube(back, opening.color, 0.62, STROKE_RADIUS_M * 0.62);
        if (frontTube) this.marksGroup.add(frontTube);
        if (backTube) this.marksGroup.add(backTube);
        // Front/back edge connectors make the visible cut outline read as a cutting sheet.
        for (const i of [0, xy.length - 1]) {
          const connector = this.makeTube(
            [front[i], back[i]],
            opening.color,
            0.52,
            STROKE_RADIUS_M * 0.45,
          );
          if (connector) this.marksGroup.add(connector);
        }
      } else {
        // Compatibility for Opening data created before the cut-plane brush existed.
        const frontPts = opening.points.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
        const frontTube = this.makeTube(frontPts, opening.color, 0.96);
        if (frontTube) this.marksGroup.add(frontTube);
        if (opening.backPoints && opening.backPoints.length >= 2) {
          const backPts = opening.backPoints.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
          const backTube = this.makeTube(backPts, opening.color, 0.78);
          if (backTube) this.marksGroup.add(backTube);
        }
      }
    }
  }

  setSeedMarker(seed: SeedPoint | null): void {
    if (!seed) {
      this.hasSeedMarker = false;
      this.seedMarker.visible = false;
      return;
    }
    this.hasSeedMarker = true;
    this.seedMarker.position.set(seed.x, seed.y, seed.z);
    this.seedMarker.quaternion.copy(this.camera.quaternion);
    this.updateSeedVisibility();
  }

  private updateSeedVisibility(): void {
    this.seedMarker.visible =
      this.hasSeedMarker &&
      (!this.armorMeshes.some((mesh) => mesh.visible) || this.isPaintMode);
  }

  clearArmor(): void {
    for (const mesh of this.armorMeshes) {
      this.scene.remove(mesh);
      mesh.geometry.dispose();
    }
    this.armorMeshes = [];
    if (this.armorMaterials) {
      this.armorMaterials.forEach((m) => m.dispose());
      this.armorMaterials = null;
    }
    this.refreshArmorVisibility();
  }

  setArmorVisible(visible: boolean): void {
    this.armorVisible = visible;
    this.refreshArmorVisibility();
  }

  getArmorMesh(): THREE.Mesh | null {
    return this.armorMeshes[0] ?? null;
  }

  getArmorMeshes(): THREE.Mesh[] {
    return [...this.armorMeshes];
  }

  generateArmor(
    parts: readonly ArmorPart[],
    material: ArmorMaterialKey,
    options: { autoExtend?: boolean } = {},
  ): ArmorResult {
    const start = performance.now();
    if (!this.activeTarget) {
      return { ok: false, error: { code: 'empty', message: '请先选择制作对象。' } };
    }
    const target = this.activeTarget.weld;
    // Every explicit part is solved independently from its own child cut lines and seed.
    // Line colours are only visual identifiers inside a part, not the grouping key.
    const tasks = parts
      .map((part) => ({
        part,
        openings: part.openings.filter((opening) => opening.enabled && opening.points.length >= 2),
      }))
      .filter((task) => task.openings.length > 0);
    if (tasks.length === 0) {
      this.clearArmor();
      return {
        ok: false,
        error: { code: 'no-marks', message: '先创建部件并给它添加至少一条切割线，再生成铠甲。' },
      };
    }
    const solved: {
      part: ArmorPart;
      openings: Opening[];
      region: Extract<ReturnType<typeof solveRegion>, { ok: true }>;
      patch: Patch;
      clearanceM: number;
      thicknessM: number;
      smoothIterations: number;
      fullSmoothIterations: number;
    }[] = [];
    for (const task of tasks) {
      const name = task.part.name;
      const region = solveRegion({
        positions: target.positions,
        indices: target.indices,
        openings: task.openings,
        seed: task.part.seed ? { x: task.part.seed.x, y: task.part.seed.y } : null,
        strokeWidthM: STROKE_WIDTH_M,
        autoExtend: options.autoExtend !== false,
      });
      if (!region.ok) {
        this.clearArmor();
        return {
          ok: false,
          error: { ...region.error, message: `部件「${name}」：${region.error.message}` },
        };
      }
      let patch = clipPatch(target.positions, target.normals, target.indices, region.scalar);
      if (patch.indices.length === 0) {
        this.clearArmor();
        return {
          ok: false,
          error: {
            code: 'empty',
            message: `部件「${name}」：没有甲面落在填充区域里。请调整开口或重新设置起点。`,
          },
        };
      }
      patch = straightenPatchSilhouette(patch, region.grid, task.part.boundaryStraight);
      patch = shapePatchForPart(patch, task.part);
      const flatT = Math.max(0, Math.min(100, task.part.straighten)) / 100;
      const clearanceM = 0.0025 + (1 - Math.max(0, Math.min(100, task.part.fit)) / 100) * 0.0265;
      const thicknessM = Math.max(0.001, task.part.thicknessMm / 1000);
      const smoothT = Math.max(0, Math.min(100, task.part.smoothness)) / 100;
      const smoothIterations = Math.round(smoothT * smoothT * 140 + flatT * 110);
      const fullSmoothIterations = Math.round(
        (Math.max(0, Math.min(100, task.part.fullSmooth)) / 100) * 140,
      );
      solved.push({
        part: task.part,
        openings: task.openings,
        region,
        patch,
        clearanceM,
        thicknessM,
        smoothIterations,
        fullSmoothIterations,
      });
    }

    const built: {
      part: ArmorPart;
      openings: Opening[];
      region: Extract<ReturnType<typeof solveRegion>, { ok: true }>;
      shell: ReturnType<typeof buildArmorGeometry>;
      clearanceM: number;
      thicknessM: number;
    }[] = [];
    for (let index = 0; index < solved.length; index++) {
      const { part, openings, region, clearanceM, thicknessM, smoothIterations, fullSmoothIterations } =
        solved[index];
      let patch = solved[index].patch;
      if (part.cover) {
        // A cover layer rides over the projected footprint of every other part.
        const otherMask = new Uint8Array(region.grid.mask.length);
        let hasOverlap = false;
        for (let other = 0; other < solved.length; other++) {
          if (other === index) continue;
          const otherRegions = solved[other].region.grid;
          for (let cell = 0; cell < otherMask.length; cell++) {
            if (otherRegions.mask[cell]) {
              otherMask[cell] = 1;
              hasOverlap = true;
            }
          }
        }
        if (hasOverlap) {
          const requestedLiftM = Math.max(0.0001, part.coverLiftMm / 1000);
          // Always leave at least the lower wall's thickness plus 1 mm of air.
          const liftM = Math.max(requestedLiftM, thicknessM + 0.001);
          patch = liftPatchOverOtherParts(
            patch,
            region.grid,
            otherMask,
            liftM,
            Math.max(0.0001, part.coverTransitionMm / 1000),
          );
        }
      }
      const shell = buildArmorGeometry(patch, {
        clearanceM,
        thicknessM,
        smoothIterations,
        fullSmoothIterations,
        // boundaryStraight is applied before the shell is built; fullSmooth's
        // boundary-loop fairing would immediately round those straight edges away.
        smoothBoundaryLoops: part.boundaryStraight <= 0,
      });
      if (!(shell.stats.outerTriangles > 0)) {
        this.clearArmor();
        return {
          ok: false,
          error: { code: 'empty', message: `部件「${part.name}」的甲片生成失败，请尝试重新标记开口。` },
        };
      }
      built.push({ part, openings, region, shell, clearanceM, thicknessM });
    }

    this.clearArmor();
    const materials = createArmorMaterials(material);
    this.armorMaterials = materials;
    const partStats: ArmorPartStats[] = [];
    const singlePart = built.length === 1;
    for (let index = 0; index < built.length; index++) {
      const { part, openings, region, shell, clearanceM, thicknessM } = built[index];
      const coverLiftMm = part.cover ? Math.max(part.coverLiftMm, part.thicknessMm + 1) : 0;
      const coverTransitionMm = part.cover ? part.coverTransitionMm : 0;
      const mesh = new THREE.Mesh(shell.geometry, materials);
      mesh.name = singlePart
        ? 'Cuirass_Armor'
        : `ArmorPart_${String(index + 1).padStart(2, '0')}`;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.visible = this.armorVisible && !this.isPaintMode;
      mesh.userData = {
        generator: 'ARMORFORM',
        parameters: {
          thicknessMm: part.thicknessMm,
          fit: part.fit,
          smoothness: part.smoothness,
          material,
          bend: part.bend,
          straighten: part.straighten,
          spherize: part.spherize,
          fullSmooth: part.fullSmooth,
          boundaryStraight: part.boundaryStraight,
        },
        clearanceMm: clearanceM * 1000,
        part: {
          id: part.id,
          name: part.name,
          index: index + 1,
          openingCount: openings.length,
          colors: openings.map((opening) => opening.color),
          cover: part.cover,
          coverLiftMm,
          coverTransitionMm,
        },
      };
      this.armorMeshes.push(mesh);
      this.scene.add(mesh);
      const g = region.grid;
      const seedWorldX = g.minX + (g.seedCol + 0.5) * g.cell;
      const seedWorldY = g.maxY - (g.seedRow + 0.5) * g.cell;
      partStats.push({
        id: part.id,
        name: part.name,
        colors: openings.map((opening) => opening.color),
        openingCount: openings.length,
        triangles: shell.stats.triangles,
        vertices: shell.stats.vertices,
        regionAreaCm2: g.areaM2 * 1e4,
        surfaceAreaCm2: shell.stats.surfaceAreaM2 * 1e4,
        shellVolumeCm3: Math.abs(shell.stats.volumeM3) * 1e6,
        cover: part.cover,
        coverLiftMm,
        coverTransitionMm,
        thicknessMm: part.thicknessMm,
        clearanceMm: clearanceM * 1000,
        smoothness: part.smoothness,
        seed: { x: seedWorldX, y: seedWorldY },
        seedAuto: g.seedAuto,
      });
    }
    this.refreshArmorVisibility();
    const totalTriangles = partStats.reduce((sum, part) => sum + part.triangles, 0);
    const totalVertices = partStats.reduce((sum, part) => sum + part.vertices, 0);
    const totalSurface = partStats.reduce((sum, part) => sum + part.surfaceAreaCm2, 0);
    const totalVolume = partStats.reduce((sum, part) => sum + part.shellVolumeCm3, 0);
    const totalRegion = partStats.reduce((sum, part) => sum + part.regionAreaCm2, 0);
    const stats: ArmorStats = {
      triangles: totalTriangles,
      vertices: totalVertices,
      generationMs: performance.now() - start,
      surfaceAreaCm2: totalSurface,
      shellVolumeCm3: totalVolume,
      clearanceMm: partStats[0].clearanceMm,
      thicknessMm: partStats[0].thicknessMm,
      regionAreaCm2: totalRegion,
      seed: partStats[0].seed,
      seedAuto: partStats[0].seedAuto,
      parts: partStats,
    };
    return { ok: true, stats };
  }

  async exportGLB(): Promise<ArrayBuffer> {
    if (this.armorMeshes.length === 0) throw new Error('还没有生成可导出的甲片。');
    const exporter = new GLTFExporter();
    const bytes = await exporter.parseAsync(this.armorMeshes, {
      binary: true,
      onlyVisible: false,
      trs: false,
    });
    if (!(bytes instanceof ArrayBuffer)) throw new Error('导出失败');
    return bytes;
  }

  // ---------------------------------------------------------------------------
  // Loop and cleanup
  // ---------------------------------------------------------------------------

  private tick = (): void => {
    if (this.disposed) return;
    this.raf = requestAnimationFrame(this.tick);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.cancelDrawing();
    this.clearModel();
    if (this.pedestal) {
      this.scene.remove(this.pedestal);
      disposeObject(this.pedestal);
    }
    this.controls.removeEventListener('change', this.onControlsChange);
    const el = this.renderer.domElement;
    el.removeEventListener('pointerdown', this.onPointerDown);
    el.removeEventListener('pointermove', this.onPointerMove);
    el.removeEventListener('pointerup', this.onPointerUp);
    el.removeEventListener('pointercancel', this.onPointerCancel);
    el.removeEventListener('pointerleave', this.onPointerLeave);
    el.removeEventListener('dblclick', this.onDoubleClick);
    el.removeEventListener('contextmenu', this.onContextMenu);
    this.brushCursor.remove();
    this.scene.environment?.dispose();
    this.renderer.dispose();
    el.remove();
  }
}
