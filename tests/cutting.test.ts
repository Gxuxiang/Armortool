import { describe, expect, it } from 'vitest';
import {
  bezierSegmentsFromPen,
  fitBezierCurve,
  isSelfMirroredBezier,
  mirrorBezierSegments,
  openingFromBezierSegments,
  sampleBezierSegments,
} from '../src/engine/cutting';

describe('Bezier cutting curves', () => {
  it('fits a straight two-point stroke as one exact straight cubic segment', () => {
    const segments = fitBezierCurve([
      [-0.03, 1.2],
      [0.03, 1.2],
    ]);
    expect(segments).toHaveLength(1);
    expect(segments[0][0]).toEqual([-0.03, 1.2]);
    expect(segments[0][3]).toEqual([0.03, 1.2]);
    expect(segments[0][1][0]).toBeCloseTo(-0.01, 6);
    expect(segments[0][2][0]).toBeCloseTo(0.01, 6);
    expect(segments[0][1][1]).toBeCloseTo(1.2, 6);
    expect(segments[0][2][1]).toBeCloseTo(1.2, 6);
  });

  it('keeps a curved freehand stroke close while reducing it to a few cubic segments', () => {
    const raw: [number, number][] = [];
    for (let i = 0; i <= 80; i++) {
      const x = -0.2 + (0.4 * i) / 80;
      raw.push([x, 1.3 + 0.04 * Math.sin((x / 0.2) * Math.PI)]);
    }
    const segments = fitBezierCurve(raw);
    expect(segments.length).toBeGreaterThan(1);
    expect(segments.length).toBeLessThanOrEqual(12);
    const samples = sampleBezierSegments(segments, 12);
    expect(samples[0][0]).toBeCloseTo(raw[0][0], 6);
    expect(samples[samples.length - 1][0]).toBeCloseTo(raw[raw.length - 1][0], 6);
    for (const [x, y] of raw) {
      let nearest = Infinity;
      for (const [sx, sy] of samples) nearest = Math.min(nearest, Math.hypot(sx - x, sy - y));
      expect(nearest).toBeLessThan(0.012);
    }
  });

  it('mirrors controls across X=0, flags centered strokes, and builds opening metadata', () => {
    const segments = fitBezierCurve([
      [0.24, 1.42],
      [0.21, 1.36],
      [0.18, 1.31],
    ]);
    const mirrored = mirrorBezierSegments(segments);
    expect(mirrored[0][0][0]).toBeCloseTo(-segments[0][0][0], 8);
    expect(mirrored[0][0][1]).toBeCloseTo(segments[0][0][1], 8);
    expect(isSelfMirroredBezier(segments)).toBe(false);
    expect(isSelfMirroredBezier(fitBezierCurve([[-0.1, 1.2], [0.1, 1.2]]))).toBe(false);
    const centered = fitBezierCurve([[0, 1.2], [0, 1.4]]);
    expect(isSelfMirroredBezier(centered)).toBe(true);
    const opening = openingFromBezierSegments(segments, '#f00', 'opening-1');
    expect(opening.bezier).toBe(segments);
    expect(opening.points.length).toBeGreaterThan(10);
    expect(opening.points[0][2]).toBe(0);
    expect(opening.backPoints).toBeUndefined();
  });

  it('builds Photoshop-style pen anchors with dragged handles and optional closure', () => {
    const anchors = [
      { pos: [0, 1] as [number, number], handleIn: [-0.05, 0.95] as [number, number], handleOut: [0.05, 1.05] as [number, number] },
      { pos: [0.2, 1] as [number, number] },
    ];
    const open = bezierSegmentsFromPen(anchors, false);
    expect(open).toHaveLength(1);
    expect(open[0][0]).toEqual([0, 1]);
    expect(open[0][1]).toEqual([0.05, 1.05]);
    expect(open[0][2][0]).toBeCloseTo(0.133333, 5);
    expect(open[0][2][1]).toBeCloseTo(1, 8);
    expect(open[0][3]).toEqual([0.2, 1]);
    const closed = bezierSegmentsFromPen(anchors, true);
    expect(closed).toHaveLength(2);
    expect(closed[1][3]).toEqual([0, 1]);
    expect(closed[1][2]).toEqual([-0.05, 0.95]);
    expect(bezierSegmentsFromPen([anchors[0]], true)).toHaveLength(0);
  });
});
