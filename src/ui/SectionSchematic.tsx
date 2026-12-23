import type { ArmorParams } from '../types';

interface Props {
  params: ArmorParams;
}

function makeCurve(
  amplitude: number,
  lift: number,
  ripple: number,
  phase = 0,
): { d: string; points: { x: number; y: number }[] } {
  const pts: { x: number; y: number }[] = [];
  const x0 = 16;
  const x1 = 188;
  const steps = 56;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const x = x0 + (x1 - x0) * t;
    const dome = Math.sin(Math.PI * t) * 17;
    const wave = Math.sin(Math.PI * 4 * t + phase) * Math.sin(Math.PI * t) * ripple;
    const y = 91 - dome * amplitude + wave + lift;
    pts.push({ x, y });
  }
  return {
    d: pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' '),
    points: pts,
  };
}

function yAt(points: { x: number; y: number }[], t: number): number {
  const idx = Math.round(t * (points.length - 1));
  return points[idx].y;
}

function Dimension({
  x,
  y1,
  y2,
  color,
}: {
  x: number;
  y1: number;
  y2: number;
  color: string;
}) {
  const top = Math.min(y1, y2);
  const bottom = Math.max(y1, y2);
  return (
    <g stroke={color} strokeWidth="0.85" fill="none" opacity="0.85">
      <path d={`M ${x} ${top} V ${bottom}`} />
      <path d={`M ${x - 2.4} ${top} h 4.8 M ${x - 2.4} ${bottom} h 4.8`} />
    </g>
  );
}

/**
 * A deliberately exaggerated A–A section. It makes the three numeric parameters legible:
 * fit = gap between clay and inner wall, thickness = wall separation, smoothness = ripple.
 */
export function SectionSchematic({ params }: Props) {
  const fitT = Math.max(0, Math.min(100, params.fit)) / 100;
  const smoothT = Math.max(0, Math.min(100, params.smoothness)) / 100;
  const gapPx = 4 + (1 - fitT) * 12;
  const thickPx = 3.4 + (Math.max(1, Math.min(20, params.thicknessMm)) / 20) * 7.4;
  const ripple = (1 - smoothT) * 3.1;

  const bodyPhase = 0.3;
  const layerPhase = 0.55;
  const body = makeCurve(1, 0, ripple * 0.8, bodyPhase);
  const inner = makeCurve(0.94, -gapPx, ripple, layerPhase);
  const outer = makeCurve(0.9, -gapPx - thickPx, ripple * 0.9, layerPhase);

  const labelOuter = yAt(outer.points, 0.5);
  const labelInner = yAt(inner.points, 0.5);
  const labelBody = yAt(body.points, 0.5);
  const dimX = 54;
  const dimGapX = 152;
  const tDim = 0.2;
  const gapTop = yAt(inner.points, tDim);
  const gapBottom = yAt(body.points, tDim);
  const thickTop = yAt(outer.points, tDim);
  const thickBottom = yAt(inner.points, tDim);

  return (
    <div className="schematic" aria-label="甲片剖面参数示意">
      <div className="schematic-meta">
        <span>SECTION A—A</span>
        <span>剖面示意</span>
      </div>
      <svg viewBox="0 40 272 67" role="img" aria-hidden="true">
        <path
          d={body.d + ` L 188 102 L 16 102 Z`}
          fill="rgba(140, 139, 132, 0.07)"
          stroke="none"
        />
        <path
          d={inner.d}
          fill="none"
          stroke="#b37f4b"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d={outer.d}
          fill="none"
          stroke="#ecc182"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d={body.d}
          fill="none"
          stroke="#7d807d"
          strokeWidth="1.35"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <Dimension x={dimX} y1={thickTop} y2={thickBottom} color="#d7a76c" />
        <Dimension x={dimGapX} y1={gapTop} y2={gapBottom} color="#7f8b8f" />

        <g fontFamily='ui-monospace, "Cascadia Mono", Consolas, monospace' fontSize="8.5">
          <circle cx="216" cy={labelOuter} r="1.7" fill="#ecc182" />
          <text x="222" y={labelOuter + 3} fill="#d8c8b0">
            外壁
          </text>
          <circle cx="216" cy={labelInner} r="1.7" fill="#b37f4b" />
          <text x="222" y={labelInner + 3} fill="#bda889">
            内壁
          </text>
          <circle cx="216" cy={labelBody} r="1.7" fill="#7d807d" />
          <text x="222" y={labelBody + 3} fill="#8f9391">
            素模
          </text>
        </g>
      </svg>
    </div>
  );
}
