import { useEffect, useRef, useState } from 'react';
import type { SurvivalCiPoint, SurvivalPoint } from '../api/types';

const L = 48, R = 16, T = 16, B = 40;

/** Tracks an element's width so SVG text stays at its CSS size instead of shrinking with the viewBox. */
function useWidth<T extends HTMLElement>(fallback: number) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(([entry]) => entry && setWidth(Math.round(entry.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

/**
 * Straight segments between the predicted points. The API returns model curves sampled at given months
 * (not Kaplan–Meier estimates), so they are drawn like the CI band, which is interpolated the same way.
 */
function linePath(points: { x: number; y: number }[]) {
  return points.map((p, i) => `${i ? 'L' : 'M'}${p.x},${p.y}`).join(' ');
}

export function SurvivalChart({
  curve,
  ci,
  baseline,
  medianMonths,
  observed,
}: {
  curve: SurvivalPoint[];
  ci: SurvivalCiPoint[];
  baseline: SurvivalPoint[];
  medianMonths: number | null;
  observed?: { months: number; deceased: boolean | null } | null;
}) {
  const [figRef, measured] = useWidth<HTMLElement>(560);
  const W = Math.max(300, measured || 560);
  const H = W < 480 ? 240 : 300;
  const maxMonth = Math.max(12, ...curve.map((p) => p.month), ...baseline.map((p) => p.month), observed?.months ?? 0);
  const xMax = Math.ceil(maxMonth / 12) * 12;
  const x = (m: number) => L + (m / xMax) * (W - L - R);
  const y = (s: number) => T + (1 - s) * (H - T - B);
  const sorted = [...ci].sort((a, b) => a.month - b.month);
  const band =
    sorted.length > 1
      ? `M${sorted.map((p) => `${x(p.month)},${y(p.high)}`).join(' L')} L${[...sorted].reverse().map((p) => `${x(p.month)},${y(p.low)}`).join(' L')} Z`
      : '';
  const xticks = Array.from({ length: xMax / 12 + 1 }, (_, i) => i * 12);
  const yticks = [0, 0.25, 0.5, 0.75, 1];
  const summary = `Predicted survival curve${band ? ' with confidence band' : ''} and an age/sex-only baseline curve. ${
    medianMonths != null ? `Predicted median ${medianMonths} months.` : ''
  }`;

  return (
    <figure className="chart" ref={figRef}>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label={summary}>
        {yticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="chart__grid" />
            <text x={L - 8} y={y(t) + 4} textAnchor="end" className="chart__tick">
              {Math.round(t * 100)}%
            </text>
          </g>
        ))}
        {xticks.map((t) => (
          <text key={t} x={x(t)} y={H - B + 18} textAnchor="middle" className="chart__tick">
            {t}
          </text>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle" className="chart__axis-label">
          Months from diagnosis
        </text>
        {band && <path d={band} className="chart__band" />}
        <path d={linePath(baseline.map((p) => ({ x: x(p.month), y: y(p.survival) })))} className="chart__baseline" />
        <path d={linePath(curve.map((p) => ({ x: x(p.month), y: y(p.survival) })))} className="chart__model" />
        {medianMonths != null && (
          <g>
            <line x1={x(medianMonths)} x2={x(medianMonths)} y1={y(0.5)} y2={y(0)} className="chart__median" />
            <text x={x(medianMonths) + 4} y={y(0.5) - 6} className="chart__tick">
              median {medianMonths} mo
            </text>
          </g>
        )}
        {observed && (
          <g>
            <line x1={x(observed.months)} x2={x(observed.months)} y1={T} y2={H - B} className="chart__observed" />
            <text x={x(observed.months) + 4} y={T + 12} className="chart__tick chart__tick--strong">
              observed: {observed.months} mo {observed.deceased ? '(deceased)' : observed.deceased === false ? '(censored)' : ''}
            </text>
          </g>
        )}
      </svg>
      <figcaption className="legend">
        <span><span className="legend__line legend__line--model" aria-hidden="true" /> Model prediction</span>
        {band && <span><span className="legend__band" aria-hidden="true" /> Confidence band</span>}
        <span><span className="legend__line legend__line--baseline" aria-hidden="true" /> Age/sex-only baseline</span>
        {observed && <span><span className="legend__line legend__line--observed" aria-hidden="true" /> Ground truth</span>}
      </figcaption>
    </figure>
  );
}

export function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const rowTotals = matrix.map((r) => r.reduce((a, b) => a + b, 0));
  return (
    <div className="table-wrap">
      <table className="confusion">
        <caption className="small muted">Rows: true class. Columns: predicted class. Shading: share of the true class.</caption>
        <thead>
          <tr>
            <th scope="col">True \ Predicted</th>
            {labels.map((l) => (
              <th scope="col" key={l}>
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i] ?? i}>
              <th scope="row">{labels[i]}</th>
              {row.map((v, j) => {
                const share = rowTotals[i] ? v / rowTotals[i]! : 0;
                return (
                  <td
                    key={j}
                    className={`num confusion__cell ${i === j ? 'is-diag' : ''} ${share > 0.5 ? 'is-strong' : ''}`}
                    style={{ ['--share' as string]: share.toFixed(3) }}
                  >
                    {v}
                    <span className="confusion__share">{Math.round(share * 100)}%</span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function HBar({ label, value, max = 100, unit = '%', tone = 'accent' }: { label: string; value: number; max?: number; unit?: string; tone?: 'accent' | 'danger' | 'abstain' }) {
  return (
    <div className="hbar">
      <div className="hbar__head">
        <span>{label}</span>
        <span className="num">
          {value}
          {unit}
        </span>
      </div>
      <div className="bar" role="meter" aria-valuemin={0} aria-valuemax={max} aria-valuenow={value} aria-label={label}>
        <div className={`bar__fill bar__fill--${tone}`} style={{ width: `${Math.max(0.6, (value / max) * 100)}%` }} />
      </div>
    </div>
  );
}
