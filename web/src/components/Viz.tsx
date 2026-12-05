import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { Histogram, MetricCI } from '../api/types';
import { classColor } from '../lib/classes';
import { pct } from '../lib/format';

// ---------------------------------------------------------------------------------------------- helpers
function useWidth<T extends HTMLElement>(fallback: number) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(([e]) => e && setW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

interface Tip {
  x: number;
  y: number;
  body: ReactNode;
}

function ChartFrame({ title, caption, children, tip, height, figRef }: { title: string; caption?: ReactNode; children: ReactNode; tip: Tip | null; height: number; figRef: React.RefObject<HTMLElement | null> }) {
  return (
    <figure className="chart" ref={figRef as React.RefObject<HTMLElement>} style={{ minHeight: height }}>
      {children}
      {tip && (
        <div className="chart-tip" style={{ left: tip.x, top: tip.y }} role="status">
          {tip.body}
        </div>
      )}
      {caption && <figcaption className="legend">{caption}</figcaption>}
      <span className="visually-hidden">{title}</span>
    </figure>
  );
}

// ------------------------------------------------------------------------------------------------ CI bar
/** A value with its bootstrap CI on a [lo, hi] scale; optional target marker. */
export function CiBar({ m, lo = 0, hi = 1, target, label }: { m: MetricCI; lo?: number; hi?: number; target?: number; label: string }) {
  const x = (v: number) => `${((Math.min(Math.max(v, lo), hi) - lo) / (hi - lo)) * 100}%`;
  const ci = m.ci_low != null && m.ci_high != null;
  return (
    <div className="cibar" role="img" aria-label={`${label}: ${pct(m.value)}${ci ? `, 95% CI ${pct(m.ci_low!)} to ${pct(m.ci_high!)}` : ''}${target != null ? `, target ${pct(target, 0)}` : ''}`}>
      <div className="cibar__track" />
      {ci && <div className="cibar__range" style={{ left: x(m.ci_low!), width: `calc(${x(m.ci_high!)} - ${x(m.ci_low!)})` }} />}
      {target != null && <div className="cibar__target" style={{ left: x(target) }} title={`target ${pct(target, 0)}`} />}
      <div className="cibar__dot" style={{ left: x(m.value) }} />
    </div>
  );
}

// ------------------------------------------------------------------------------------------- forest plot
export interface ForestRow {
  label: string;
  m: MetricCI;
  target?: number;
  asPct?: boolean;
}
export function ForestPlot({ rows, lo = 0.5, hi = 1 }: { rows: ForestRow[]; lo?: number; hi?: number }) {
  return (
    <div className="forest">
      {rows.map((r) => {
        const f = (v: number) => (r.asPct === false ? v.toFixed(3) : pct(v));
        return (
          <div key={r.label} className="forest__row">
            <span>{r.label}</span>
            <CiBar m={r.m} lo={lo} hi={hi} target={r.target} label={r.label} />
            <span className="forest__val">
              {f(r.m.value)}
              {r.m.ci_low != null && r.m.ci_high != null && (
                <span className="faint">
                  {' '}
                  [{f(r.m.ci_low)}–{f(r.m.ci_high)}]
                </span>
              )}
            </span>
          </div>
        );
      })}
      <p className="small faint" style={{ marginTop: 8 }}>
        Dot: measured on the held-out test set. Bar: patient-level bootstrap 95% CI. Amber tick: the target the threshold was fitted for.
      </p>
    </div>
  );
}

// -------------------------------------------------------------------------------------- reliability diagram
const PAD = { l: 44, r: 12, t: 12, b: 36 };

export function ReliabilityDiagram({ bins }: { bins: { lo: number; hi: number; n: number; confidence: number; accuracy: number }[] }) {
  const [ref, w] = useWidth<HTMLElement>(420);
  const [tip, setTip] = useState<Tip | null>(null);
  const W = Math.max(280, w), H = 280;
  const lo = 0.3;
  const x = (v: number) => PAD.l + ((v - lo) / (1 - lo)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - v) * (H - PAD.t - PAD.b);
  const ticks = [0.4, 0.6, 0.8, 1];
  return (
    <ChartFrame
      title="Reliability diagram"
      tip={tip}
      height={H}
      figRef={ref}
      caption={
        <>
          <span><span className="swatch" style={{ background: 'var(--accent)' }} aria-hidden="true" /> Observed accuracy per confidence bin</span>
          <span><span className="legend__line legend__line--baseline" aria-hidden="true" /> Perfect calibration</span>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label="Reliability diagram: observed accuracy against predicted confidence, per bin" onMouseLeave={() => setTip(null)}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="chart__grid" />
            <text x={PAD.l - 8} y={y(t) + 4} textAnchor="end" className="chart__tick">{Math.round(t * 100)}%</text>
          </g>
        ))}
        {ticks.map((t) => (
          <text key={t} x={x(t)} y={H - PAD.b + 18} textAnchor="middle" className="chart__tick">{Math.round(t * 100)}%</text>
        ))}
        <text x={(PAD.l + W - PAD.r) / 2} y={H - 2} textAnchor="middle" className="chart__axis-label">Model confidence (top class, after temperature scaling)</text>
        <line x1={x(lo)} y1={y(lo)} x2={x(1)} y2={y(1)} className="chart__baseline" />
        {bins.map((b) => {
          const x0 = x(Math.max(lo, b.lo)) + 1, x1 = x(b.hi) - 1;
          const gapTop = Math.min(y(b.accuracy), y(b.confidence)), gapH = Math.abs(y(b.accuracy) - y(b.confidence));
          return (
            <g key={b.lo}>
              <rect x={x0} y={y(b.accuracy)} width={Math.max(1, x1 - x0)} height={y(0) - y(b.accuracy)} rx={4} className="chart__bar" opacity={0.25 + 0.75 * Math.min(1, b.n / 60)} />
              {gapH > 1 && <rect x={x0} y={gapTop} width={Math.max(1, x1 - x0)} height={gapH} className="chart__gap" />}
              <rect
                x={x0}
                y={PAD.t}
                width={Math.max(1, x1 - x0)}
                height={y(0) - PAD.t}
                className="chart__hit"
                onMouseMove={() =>
                  setTip({
                    x: (x0 + x1) / 2,
                    y: y(b.accuracy),
                    body: (
                      <>
                        <strong>{pct(b.lo, 0)}–{pct(b.hi, 0)} confidence</strong>
                        {b.n} slices · mean confidence {pct(b.confidence)}
                        <br />
                        observed accuracy {pct(b.accuracy)}
                      </>
                    ),
                  })
                }
              />
            </g>
          );
        })}
      </svg>
    </ChartFrame>
  );
}

// ------------------------------------------------------------------------------------------- risk-coverage
export function RiskCoverage({ curve, operating, target }: { curve: { coverage: number; accuracy: number; threshold: number }[]; operating: { coverage: number; accuracy: number | null }; target: number }) {
  const [ref, w] = useWidth<HTMLElement>(420);
  const [tip, setTip] = useState<Tip | null>(null);
  const W = Math.max(280, w), H = 280;
  const yLo = 0.85;
  const x = (v: number) => PAD.l + v * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - (Math.max(v, yLo) - yLo) / (1 - yLo)) * (H - PAD.t - PAD.b);
  const d = curve.map((p, i) => `${i ? 'L' : 'M'}${x(p.coverage)},${y(p.accuracy)}`).join(' ');
  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const box = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    const cov = ((e.clientX - box.left) * (W / box.width) - PAD.l) / (W - PAD.l - PAD.r);
    const p = curve.reduce((best, q) => (Math.abs(q.coverage - cov) < Math.abs(best.coverage - cov) ? q : best), curve[0]!);
    setTip({
      x: x(p.coverage),
      y: y(p.accuracy),
      body: (
        <>
          <strong>answer {pct(p.coverage, 0)} of slices</strong>
          accuracy on those {pct(p.accuracy)}
          <br />
          confidence ≥ {pct(p.threshold)}
        </>
      ),
    });
  };
  return (
    <ChartFrame
      title="Risk-coverage curve"
      tip={tip}
      height={H}
      figRef={ref}
      caption={
        <>
          <span><span className="legend__line legend__line--model" aria-hidden="true" /> Answer only the most confident slices</span>
          <span><span className="swatch" style={{ background: 'var(--abstain-fg)', borderRadius: '50%' }} aria-hidden="true" /> Deployed rule (confidence + single-class set + OOD)</span>
          <span><span className="legend__line legend__line--observed" aria-hidden="true" /> {pct(target, 0)} target</span>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label={`Risk-coverage curve. Deployed rule answers ${pct(operating.coverage)} of slices at ${operating.accuracy != null ? pct(operating.accuracy) : 'n/a'} accuracy.`} onMouseLeave={() => setTip(null)}>
        {[0.85, 0.9, 0.95, 1].map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="chart__grid" />
            <text x={PAD.l - 8} y={y(t) + 4} textAnchor="end" className="chart__tick">{Math.round(t * 100)}%</text>
          </g>
        ))}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <text key={t} x={x(t)} y={H - PAD.b + 18} textAnchor="middle" className="chart__tick">{Math.round(t * 100)}%</text>
        ))}
        <text x={(PAD.l + W - PAD.r) / 2} y={H - 2} textAnchor="middle" className="chart__axis-label">Share of test slices answered (coverage)</text>
        <line x1={PAD.l} x2={W - PAD.r} y1={y(target)} y2={y(target)} className="chart__target" strokeDasharray="4 3" />
        <path d={d} className="chart__model" />
        {operating.accuracy != null && <circle cx={x(operating.coverage)} cy={y(operating.accuracy)} r={6} className="chart__point chart__point--op" />}
        {tip && <circle cx={tip.x} cy={tip.y} r={4} className="chart__point" />}
        <rect x={PAD.l} y={PAD.t} width={W - PAD.l - PAD.r} height={H - PAD.t - PAD.b} className="chart__hit" onMouseMove={onMove} />
      </svg>
    </ChartFrame>
  );
}

// --------------------------------------------------------------------------------------------- histogram
export function HistogramChart({ hist, title, xLabel, format, marker }: { hist: Histogram; title: string; xLabel: string; format: (v: number) => string; marker?: { value: number; label: string } }) {
  const [ref, w] = useWidth<HTMLElement>(420);
  const [tip, setTip] = useState<Tip | null>(null);
  const W = Math.max(280, w), H = 220;
  const lo = hist.edges[0]!, hi = hist.edges[hist.edges.length - 1]!;
  const max = Math.max(1, ...hist.counts);
  const x = (v: number) => PAD.l + ((v - lo) / (hi - lo)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - v / max) * (H - PAD.t - PAD.b);
  const yt = [0, Math.round(max / 2), max];
  return (
    <ChartFrame title={title} tip={tip} height={H} figRef={ref}>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="img" aria-label={title} onMouseLeave={() => setTip(null)}>
        {yt.map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} className="chart__grid" />
            <text x={PAD.l - 8} y={y(t) + 4} textAnchor="end" className="chart__tick">{t}</text>
          </g>
        ))}
        {[hist.edges[0]!, hist.edges[Math.floor(hist.edges.length / 2)]!, hi].map((t) => (
          <text key={t} x={x(t)} y={H - PAD.b + 18} textAnchor="middle" className="chart__tick">{format(t)}</text>
        ))}
        <text x={(PAD.l + W - PAD.r) / 2} y={H - 2} textAnchor="middle" className="chart__axis-label">{xLabel}</text>
        {hist.counts.map((c, i) => {
          const a = hist.edges[i]!, b = hist.edges[i + 1]!;
          const x0 = x(a) + 1, x1 = x(b) - 1;
          return (
            <g key={i}>
              <rect x={x0} y={y(c)} width={Math.max(1, x1 - x0)} height={y(0) - y(c)} rx={c ? 3 : 0} className={marker && a >= marker.value ? 'chart__bar chart__bar--muted' : 'chart__bar'} />
              <rect
                x={x0}
                y={PAD.t}
                width={Math.max(1, x1 - x0)}
                height={y(0) - PAD.t}
                className="chart__hit"
                onMouseMove={() => setTip({ x: (x0 + x1) / 2, y: y(c), body: <><strong>{format(a)}–{format(b)}</strong>{c} slices</> })}
              />
            </g>
          );
        })}
        {marker && (
          <g>
            <line x1={x(marker.value)} x2={x(marker.value)} y1={PAD.t} y2={y(0)} className="chart__threshold" />
            <text x={x(marker.value) - 6} y={PAD.t + 10} textAnchor="end" className="chart__tick chart__tick--strong">{marker.label}</text>
          </g>
        )}
      </svg>
    </ChartFrame>
  );
}

// ---------------------------------------------------------------------------------------- per-class bars
export function PerClassCoverage({ rows, target }: { rows: { name: string; coverage: number; n: number; recall: number; dice: number }[]; target: number }) {
  return (
    <div className="stack" style={{ gap: 14 }}>
      {rows.map((r) => {
        const short = r.coverage < target;
        return (
          <div key={r.name}>
            <div className="prob__head">
              <span className="prob__name">
                <span className="class-dot" style={{ background: classColor(r.name) }} aria-hidden="true" /> {r.name}
                <span className="faint small">n = {r.n}</span>
              </span>
              <span className="num">
                {pct(r.coverage)} {short && <span className="tag tag--abstain">below target</span>}
              </span>
            </div>
            <div className="bar" style={{ position: 'relative', height: 10 }} role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(r.coverage * 100)} aria-label={`${r.name} conformal coverage`}>
              <div className={`bar__fill ${short ? 'bar__fill--abstain' : 'bar__fill--accent'}`} style={{ width: `${r.coverage * 100}%` }} />
              <div style={{ position: 'absolute', top: -3, bottom: -3, width: 2, left: `${target * 100}%`, background: 'var(--text)' }} title={`target ${pct(target, 0)}`} />
            </div>
            <p className="small faint" style={{ margin: '4px 0 0' }}>
              recall {pct(r.recall)} · mean Dice {r.dice.toFixed(2)}
            </p>
          </div>
        );
      })}
    </div>
  );
}

// ------------------------------------------------------------------------------------------ OOD dumbbell
export function Dumbbell({ rows }: { rows: { name: string; before: number; after: number; n: number }[] }) {
  return (
    <div className="forest">
      {rows.map((r) => (
        <div key={r.name} className="forest__row">
          <span>
            {r.name.replace(/_/g, ' ')} <span className="faint small">n = {r.n}</span>
          </span>
          <div className="cibar" role="img" aria-label={`${r.name}: detection ${pct(r.before, 0)} before, ${pct(r.after, 0)} now`}>
            <div className="cibar__track" />
            <div className="cibar__range" style={{ left: `${Math.min(r.before, r.after) * 100}%`, width: `${Math.abs(r.after - r.before) * 100}%` }} />
            <div className="cibar__dot" style={{ left: `${r.before * 100}%`, background: 'var(--text-faint)' }} />
            <div className="cibar__dot" style={{ left: `${r.after * 100}%` }} />
          </div>
          <span className="forest__val">
            <span className="faint">{pct(r.before, 0)}</span> → {pct(r.after, 0)}
          </span>
        </div>
      ))}
      <p className="legend">
        <span><span className="swatch" style={{ background: 'var(--text-faint)', borderRadius: '50%' }} aria-hidden="true" /> Logit-energy check (before)</span>
        <span><span className="swatch" style={{ background: 'var(--accent)', borderRadius: '50%' }} aria-hidden="true" /> Mahalanobis check (deployed)</span>
      </p>
    </div>
  );
}
