import type { Opening } from './types';
import { fitBezierCurve, openingFromBezierSegments } from './engine/cutting';
import { BRUSH_PALETTE } from './brushPalette';

type XY = [number, number];

function cubicBezier(p0: XY, p1: XY, p2: XY, p3: XY, steps: number): XY[] {
  const out: XY[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const u = 1 - t;
    out.push([
      u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
      u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1],
    ]);
  }
  return out;
}

/**
 * Front-elevation drafting paths for the built-in CC0 mannequin, in normalized metres.
 * They mirror the four cuts in the brief: a scooped neckline, two armholes, and a curved waist.
 * The armhole ends deliberately meet the body/arm silhouette gaps.
 */
export function getSamplePaths(): { label: string; path: XY[] }[] {
  const neck: XY[] = [];
  for (let i = 0; i <= 24; i++) {
    const x = -0.084 + (0.168 * i) / 24;
    neck.push([x, 1.533 + 0.007 * Math.pow(x / 0.084, 2)]);
  }

  const waist: XY[] = [];
  for (let i = 0; i <= 28; i++) {
    const x = -0.134 + (0.268 * i) / 28;
    waist.push([x, 1.074 - 0.005 * (1 - Math.pow(x / 0.134, 2))]);
  }

  const rightArmhole = cubicBezier([0.264, 1.466], [0.267, 1.415], [0.226, 1.365], [0.199, 1.351], 24);
  const leftArmhole = rightArmhole.map(([x, y]) => [-x, y] as XY);

  return [
    { label: '领口', path: neck },
    { label: '左袖窿', path: leftArmhole },
    { label: '右袖窿', path: rightArmhole },
    { label: '腰线', path: waist },
  ];
}

export function createSampleOpenings(): Opening[] {
  return getSamplePaths().map((item, index) => {
    const segments = fitBezierCurve(item.path);
    return openingFromBezierSegments(
      segments,
      BRUSH_PALETTE[index % BRUSH_PALETTE.length].color,
      `sample-${index + 1}`,
      item.label,
    );
  });
}
