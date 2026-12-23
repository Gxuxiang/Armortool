export type Vec3 = [number, number, number];
export type Vec2 = [number, number];
/** A cubic Bézier segment: start, control 1, control 2, end (in the drafting XY plane). */
export type BezierSegment2D = [Vec2, Vec2, Vec2, Vec2];

export type ViewName = 'front' | 'back' | 'side' | 'free';
export type AppMode = 'browse' | 'paint';
export type ArmorMaterialKey = 'bronze' | 'steel' | 'obsidian';

export interface Opening {
  id: string;
  /** Optional semantic name for seeded example openings. */
  label?: string;
  color: string;
  /** Dense XY polyline (sampled from bezier when available) used by the region solver. */
  points: Vec3[];
  /** Cubic Bézier controls for the cutting curve, in normalised metres (front view XY). */
  bezier?: BezierSegment2D[];
  /** Legacy surface-painted completion; unused by the cut-plane brush. Kept for old data. */
  backPoints?: Vec3[];
  /** Flip the kept fill side of this cut while keeping its curve position unchanged. */
  flip?: boolean;
  enabled: boolean;
}

/** An armour component. Its cut lines are children; colours only identify the cuts. */
export interface ArmorPart {
  id: string;
  name: string;
  openings: Opening[];
  seed: SeedPoint | null;
  /** Lift this whole shell over other parts where their projected regions overlap. */
  cover: boolean;
  /** Requested lift above the normal shell level, millimetres. */
  coverLiftMm: number;
  /** Width of the smooth ramp back to normal level outside the covered overlap. */
  coverTransitionMm: number;
  /** Per-part forging parameters (material remains a scene-wide choice). */
  thicknessMm: number;
  fit: number;
  smoothness: number;
  /** Signed bow of the whole plate, -100 (backwards) .. 100 (forwards). */
  bend: number;
  /** Extra fairing that flattens local ridges and hollows, 0..100. */
  straighten: number;
  /** Pushes lower-radius vertices outward toward a common spherical radius, 0..100. */
  spherize: number;
  /** Strong Taubin smoothing that can also lower high bumps, 0..100. */
  fullSmooth: number;
  /** Straightens lateral silhouette rows toward the convex hull of the open cut boundaries, 0..100. */
  boundaryStraight: number;
}

export interface ArmorParams {
  thicknessMm: number;
  /** 0 = loose, 100 = close to the body. */
  fit: number;
  /** 0 = follows the source topology, 100 = strongest relaxation. */
  smoothness: number;
  material: ArmorMaterialKey;
  bend: number;
  straighten: number;
  spherize: number;
  fullSmooth: number;
  boundaryStraight: number;
}

export interface SeedPoint {
  x: number;
  y: number;
  z: number;
}

export interface TargetInfo {
  id: string;
  name: string;
  triangles: number;
}

export interface ModelInfo {
  name: string;
  sourceName: string;
  meshes: TargetInfo[];
  defaultTargetId: string;
  isSample: boolean;
  heightMeters: number;
}

export interface ArmorStats {
  triangles: number;
  vertices: number;
  generationMs: number;
  surfaceAreaCm2: number;
  shellVolumeCm3: number;
  clearanceMm: number;
  thicknessMm: number;
  regionAreaCm2: number;
  seed: { x: number; y: number };
  seedAuto: boolean;
  /** One entry per part that produced an armour component. */
  parts: ArmorPartStats[];
}

export interface ArmorPartStats {
  id: string;
  name: string;
  colors: string[];
  openingCount: number;
  triangles: number;
  vertices: number;
  regionAreaCm2: number;
  surfaceAreaCm2: number;
  shellVolumeCm3: number;
  cover: boolean;
  coverLiftMm: number;
  coverTransitionMm: number;
  thicknessMm: number;
  clearanceMm: number;
  smoothness: number;
  seed: { x: number; y: number };
  seedAuto: boolean;
}

export interface RegionError {
  code: 'no-marks' | 'no-seed' | 'empty';
  message: string;
}

export type ArmorResult =
  | { ok: true; stats: ArmorStats }
  | { ok: false; error: RegionError };
