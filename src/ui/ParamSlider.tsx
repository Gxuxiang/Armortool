import { useEffect, useId, useState } from 'react';

interface Props {
  label: string;
  hint: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit: string;
  decimals?: number;
  leftEnd: string;
  rightEnd: string;
  onChange: (value: number) => void;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function ParamSlider({
  label,
  hint,
  value,
  min,
  max,
  step,
  unit,
  decimals = 0,
  leftEnd,
  rightEnd,
  onChange,
}: Props) {
  const id = useId();
  const format = (v: number) => v.toFixed(decimals);
  const [draft, setDraft] = useState(format(value));

  useEffect(() => {
    setDraft(format(value));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, decimals]);

  const pct = ((clamp(value, min, max) - min) / (max - min)) * 100;

  const commitDraft = () => {
    const parsed = Number(draft);
    if (draft.trim() === '' || !Number.isFinite(parsed)) {
      setDraft(format(value));
      return;
    }
    const rounded = Math.round(clamp(parsed, min, max) / step) * step;
    const next = clamp(rounded, min, max);
    onChange(next);
    setDraft(format(next));
  };

  return (
    <div className="param-control">
      <div className="param-head">
        <div className="param-copy">
          <label htmlFor={`${id}-range`} className="param-label">
            {label}
          </label>
          <p className="param-hint">{hint}</p>
        </div>
        <div className="param-value">
          <input
            type="number"
            aria-label={`${label}数值`}
            value={draft}
            min={min}
            max={max}
            step={step}
            onChange={(event) => {
              const raw = event.target.value;
              setDraft(raw);
              const parsed = Number(raw);
              if (raw.trim() !== '' && Number.isFinite(parsed)) {
                const snapped = Math.round(clamp(parsed, min, max) / step) * step;
                onChange(clamp(snapped, min, max));
              }
            }}
            onBlur={commitDraft}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.currentTarget.blur();
              }
            }}
          />
          <span className="param-unit">{unit}</span>
        </div>
      </div>
      <input
        id={`${id}-range`}
        className="param-range"
        type="range"
        min={min}
        max={max}
        step={step}
        value={clamp(value, min, max)}
        style={{ ['--fill' as string]: `${pct}%` }}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <div className="param-ends" aria-hidden="true">
        <span>{leftEnd}</span>
        <span>{rightEnd}</span>
      </div>
    </div>
  );
}
