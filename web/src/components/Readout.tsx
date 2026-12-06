import { classColor } from '../lib/classes';

/** Uncalibrated probabilities recovered from calibrated ones: softmax(z / T) = p  =>  softmax(z) ∝ p^T. */
export function uncalibrate(probs: Record<string, number>, temperature: number): Record<string, number> {
  const entries = Object.entries(probs).map(([k, p]) => [k, Math.pow(Math.max(p, 1e-12), temperature)] as const);
  const total = entries.reduce((s, [, v]) => s + v, 0);
  return Object.fromEntries(entries.map(([k, v]) => [k, v / total]));
}

/** Class c joins the conformal set when 1 - p_c <= q_hat_c, i.e. p_c >= 1 - q_hat_c. */
export const setThreshold = (qhat: Record<string, number> | number | undefined, c: string) =>
  qhat === undefined ? undefined : 1 - (typeof qhat === 'number' ? qhat : (qhat[c] ?? NaN));

interface ProbBarsProps {
  probs: Record<string, number>;
  classes: string[];
  qhat?: Record<string, number> | number;
  conformalSet?: string[];
  compact?: boolean;
}

export function ProbBars({ probs, classes, qhat, conformalSet, compact }: ProbBarsProps) {
  return (
    <ul className={`probbars ${compact ? 'probbars--compact' : ''}`} aria-label="Calibrated class probabilities">
      {classes.map((c) => {
        const p = probs[c] ?? 0;
        const thr = setThreshold(qhat, c);
        const inSet = conformalSet?.includes(c);
        return (
          <li key={c} className={inSet ? 'is-in' : ''}>
            <span className="probbars__name">
              <i style={{ background: classColor(c) }} aria-hidden="true" />
              {c}
              {inSet && <span className="probbars__set">in set</span>}
            </span>
            <span className="probbars__track">
              <span className="probbars__fill" style={{ width: `${(p * 100).toFixed(1)}%`, background: classColor(c) }} />
              {thr !== undefined && Number.isFinite(thr) && (
                <span className="probbars__thr" style={{ left: `${Math.max(0, Math.min(1, thr)) * 100}%` }} title={`joins the set at p ≥ ${thr.toFixed(2)}`} />
              )}
            </span>
            <span className="probbars__val num">{(p * 100).toFixed(1)}%</span>
          </li>
        );
      })}
    </ul>
  );
}

/** Distance to the training distribution on a square-root scale, with the rejection threshold marked. */
export function OodGauge({ score, threshold }: { score: number; threshold: number }) {
  const max = Math.max(threshold * 3, score * 1.1);
  const pos = (v: number) => `${(Math.sqrt(v / max) * 100).toFixed(1)}%`;
  const flagged = score > threshold;
  return (
    <div className={`oodgauge ${flagged ? 'is-flagged' : ''}`}>
      <div className="oodgauge__track" role="img" aria-label={`Distance ${score.toFixed(0)}, rejection threshold ${threshold.toFixed(0)}`}>
        <span className="oodgauge__safe" style={{ width: pos(threshold) }} />
        <span className="oodgauge__thr" style={{ left: pos(threshold) }} />
        <span className="oodgauge__dot" style={{ left: pos(score) }} />
      </div>
      <div className="oodgauge__legend small">
        <span className="num">{score.toFixed(0)}</span>
        <span className="muted">{flagged ? 'outside the training distribution' : `familiar · rejects above ${threshold.toFixed(0)}`}</span>
      </div>
    </div>
  );
}

export function DecisionLine({ accepted, label, reasons }: { accepted: boolean; label: string; reasons: string[] }) {
  return accepted ? (
    <p className="decision-line decision-line--ok">
      <span className="decision-line__k">Answer</span>
      <span className="decision-line__v">{label}</span>
    </p>
  ) : (
    <p className="decision-line decision-line--abstain">
      <span className="decision-line__k">Abstains</span>
      <span className="decision-line__v">Human review</span>
      <span className="decision-line__why">{reasons.join(' · ')}</span>
    </p>
  );
}
