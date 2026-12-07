import type { ModelHistoryEntry } from '../api/types';
import { pct } from '../lib/format';

type Row = {
  key: keyof ModelHistoryEntry['test'];
  label: string;
  /** 'pct' (default), 'dice' (2 decimals) or 'ece' (3 decimals). */
  kind?: 'pct' | 'dice' | 'ece';
  /** For error rates: a fall is the improvement. */
  lowerIsBetter?: boolean;
};

const ROWS: Row[] = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'balanced_accuracy', label: 'Balanced accuracy' },
  { key: 'recall_meningioma', label: 'Meningioma recall' },
  { key: 'dice_mean', label: 'Segmentation Dice', kind: 'dice' },
  { key: 'selective_accuracy', label: 'Accuracy when it answers' },
  { key: 'conformal_coverage', label: 'Set coverage (target 95%)' },
  { key: 'conformal_coverage_meningioma', label: 'Meningioma set coverage' },
  { key: 'ece', label: 'Calibration error (ECE)', kind: 'ece', lowerIsBetter: true },
  { key: 'ood_false_rejection', label: 'Real scans rejected as unfamiliar', lowerIsBetter: true },
];

function fmt(v: number, kind: Row['kind']) {
  if (kind === 'dice') return v.toFixed(2);
  if (kind === 'ece') return v.toFixed(3);
  return pct(v, 1);
}

function fmtDelta(d: number, kind: Row['kind']) {
  const sign = d >= 0 ? '+' : '−';
  if (kind === 'dice') return `${sign}${Math.abs(d).toFixed(2)}`;
  if (kind === 'ece') return `${sign}${Math.abs(d).toFixed(3)}`;
  return `${sign}${(Math.abs(d) * 100).toFixed(1)} pts`;
}

/** Every deployed model on the same untouched test split; the change column compares the first and the last. */
export function Progress({ history }: { history: ModelHistoryEntry[] }) {
  const first = history[0]!;
  const last = history[history.length - 1]!;
  return (
    <div className="progress">
      <div className="progress__head">
        <span className="progress__model">
          <b>{first.label}</b>
          <span className="small muted">{first.summary}</span>
        </span>
        <span className="progress__arrow" aria-hidden="true">→</span>
        <span className="progress__model progress__model--new">
          <b>{last.label}</b>
          <span className="small muted">{last.summary}</span>
        </span>
      </div>
      {history.length > 2 && (
        <ul className="progress__steps small muted">
          {history.slice(1, -1).map((h) => (
            <li key={h.label}>
              <b>{h.label}</b>: {h.summary}
            </li>
          ))}
        </ul>
      )}
      <div className="progress__scroll">
      <table className="progress__table">
        <caption className="visually-hidden">Test-split metrics for each model version</caption>
        <thead>
          <tr>
            <th scope="col">Metric</th>
            {history.map((h) => (
              <th scope="col" key={h.label}>{h.label}</th>
            ))}
            <th scope="col">Change</th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map(({ key, label, kind, lowerIsBetter }) => {
            const a = first.test[key];
            const b = last.test[key];
            if (a == null || b == null) return null;
            const delta = b - a;
            const better = lowerIsBetter ? delta <= 0 : delta >= 0;
            const scale = kind === 'dice' ? 100 : kind === 'ece' ? 1000 : 300;
            return (
              <tr key={key}>
                <th scope="row">{label}</th>
                {history.map((h, i) => {
                  const v = h.test[key];
                  return (
                    <td key={h.label} className={`num${i === history.length - 1 ? ' progress__new' : ''}`}>
                      {v == null ? '—' : fmt(v, kind)}
                    </td>
                  );
                })}
                <td className={`num ${better ? 'up' : 'down'}`}>
                  <span className="progress__bar" style={{ width: `${Math.min(100, Math.abs(delta) * scale)}%` }} aria-hidden="true" />
                  {fmtDelta(delta, kind)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      </div>
    </div>
  );
}
