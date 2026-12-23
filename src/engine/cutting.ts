import type { BezierSegment2D, Opening, Vec2, Vec3 } from '../types';

/** A pen-tool anchor. Handles are absolute XY positions, as in Photoshop. */
export interface PenAnchor {
  pos: Vec2;
  handleIn?: Vec2;
  handleOut?: Vec2;
}

/**
 * Convert pen anchors to cubic Bézier segments. Corner anchors (no handles) get
 * one-third line controls; a dragged anchor contributes its two symmetric handles.
 */
export function bezierSegmentsFromPen(
  anchors: readonly PenAnchor[],
  closed = false,
): BezierSegment2D[] {
  if (anchors.length < 2) return [];
  const out: BezierSegment2D[] = [];
  const count = closed ? anchors.length : anchors.length - 1;
  for (let k = 0; k < count; k++) {
    const a = anchors[k];
    const b = anchors[(k + 1) % anchors.length];
    const ax = a.pos[0];
    const ay = a.pos[1];
    const bx = b.pos[0];
    const by = b.pos[1];
    if (Math.hypot(bx - ax, by - ay) < 1e-9) continue;
    const c1: Vec2 = a.handleOut ? [a.handleOut[0], a.handleOut[1]] : [ax + (bx - ax) / 3, ay + (by - ay) / 3];
    const c2: Vec2 = b.handleIn ? [b.handleIn[0], b.handleIn[1]] : [bx - (bx - ax) / 3, by - (by - ay) / 3];
    out.push([
      [ax, ay],
      c1,
      c2,
      [bx, by],
    ]);
  }
  return out;
}

/**
 * Fit an interpolating chain of cubic Bézier segments to a freehand stroke.
 *
 * This mirrors the array contract in the Blender add-on (core.fit_bezier_curve):
 * the stroke is arc-length resampled to a handful of knots, interpolated with a
 * Catmull-Rom / Hermite tangent rule, and returned as [start, control1, control2,
 * end] per segment. A straight two-point stroke becomes a straight cubic Bézier;
 * a curved pen stroke is reduced to only a few editable segments.
 */
export function fitBezierCurve(points: readonly Vec2[], maxSegments = 12): BezierSegment2D[] {
  if (points.length < 2) return [];
  const pts: Vec2[] = [];
  for (const [x, y] of points) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    const last = pts[pts.length - 1];
    if (last && Math.hypot(x - last[0], y - last[1]) <= 1e-7) continue;
    pts.push([x, y]);
  }
  if (pts.length < 2) return [];

  const s: number[] = [0];
  for (let i = 1; i < pts.length; i++) {
    s.push(s[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  }
  const total = s[s.length - 1];
  if (!(total > 1e-6)) return [];

  const nSegments = Math.max(1, Math.min(maxSegments, Math.ceil(total / 0.07)));
  const knotS: number[] = [];
  for (let i = 0; i <= nSegments; i++) knotS.push((total * i) / nSegments);

  // Arc-length parameter -> position, using the raw pen samples as a table.
  const at = (distance: number): Vec2 => {
    let hi = 1;
    while (hi < s.length - 1 && s[hi] < distance) hi++;
    const lo = hi - 1;
    const span = s[hi] - s[lo];
    const t = span > 1e-12 ? (distance - s[lo]) / span : 0;
    return [
      pts[lo][0] + (pts[hi][0] - pts[lo][0]) * t,
      pts[lo][1] + (pts[hi][1] - pts[lo][1]) * t,
    ];
  };
  const knots: Vec2[] = knotS.map(at);
  const h = total / nSegments;
  const tangents: Vec2[] = new Array(nSegments + 1);
  tangents[0] = [
    (knots[1][0] - knots[0][0]) / h,
    (knots[1][1] - knots[0][1]) / h,
  ];
  tangents[nSegments] = [
    (knots[nSegments][0] - knots[nSegments - 1][0]) / h,
    (knots[nSegments][1] - knots[nSegments - 1][1]) / h,
  ];
  for (let i = 1; i < nSegments; i++) {
    tangents[i] = [
      (knots[i + 1][0] - knots[i - 1][0]) / (2 * h),
      (knots[i + 1][1] - knots[i - 1][1]) / (2 * h),
    ];
  }

  const segments: BezierSegment2D[] = [];
  for (let k = 0; k < nSegments; k++) {
    const p0 = knots[k];
    const p3 = knots[k + 1];
    segments.push([
      [p0[0], p0[1]],
      [p0[0] + tangents[k][0] * (h / 3), p0[1] + tangents[k][1] * (h / 3)],
      [p3[0] - tangents[k + 1][0] * (h / 3), p3[1] - tangents[k + 1][1] * (h / 3)],
      [p3[0], p3[1]],
    ]);
  }
  return segments;
}

/** Evaluate cubic Bézier segments into a dense polyline (end point inclusive). */
export function sampleBezierSegments(
  segments: readonly BezierSegment2D[],
  samplesPerSegment = 6,
): Vec2[] {
  if (segments.length === 0) return [];
  const n = Math.max(2, Math.round(samplesPerSegment));
  const out: Vec2[] = [];
  for (let k = 0; k < segments.length; k++) {
    const [p0, p1, p2, p3] = segments[k];
    for (let j = 0; j < n; j++) {
      const t = j / n;
      const u = 1 - t;
      out.push([
        u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
        u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1],
      ]);
    }
  }
  const last = segments[segments.length - 1];
  out.push([last[3][0], last[3][1]]);
  return out;
}

/** Mirror all cubic controls across the normalised X = 0 symmetry plane. */
export function mirrorBezierSegments(segments: readonly BezierSegment2D[]): BezierSegment2D[] {
  return segments.map(
    (seg) =>
      seg.map(([x, y]) => [-x, y] as Vec2) as BezierSegment2D,
  );
}

/**
 * A mirror is redundant when the stroke itself is already centred on X = 0.
 * Compare control points rather than sampled points so slightly asymmetric
 * pen wobble is still mirrored rather than silently discarded.
 */
export function isSelfMirroredBezier(segments: readonly BezierSegment2D[]): boolean {
  return segments.every((seg) =>
    seg.every(([x, y]) => Math.abs(x) < 1e-5 && Number.isFinite(y)),
  );
}

export function bezierPolyline(segments: readonly BezierSegment2D[], samplesPerSegment = 6): Vec3[] {
  return sampleBezierSegments(segments, samplesPerSegment).map(([x, y]) => [x, y, 0]);
}

/** Build the serialisable opening record used by the UI, solver and scene marks. */
export function openingFromBezierSegments(
  segments: BezierSegment2D[],
  color: string,
  id: string,
  label?: string,
): Opening {
  return {
    id,
    label,
    color,
    points: bezierPolyline(segments),
    bezier: segments,
    enabled: true,
  };
}
