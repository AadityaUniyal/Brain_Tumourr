import type { ModelHistoryEntry } from '../api/types';
import { pct } from '../lib/format';

/** v2 → v3: the same network, before and after the training rework, on the same untouched test split. */
export function Progress({ history }: { history: ModelHistoryEntry[] }) {
  const [before, after] = [history[0]!, history[history.length - 1]!];
  const rows: { key: keyof ModelHistoryEntry['test']; label: string; digits?: number }[] = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'balanced_accuracy', label: 'Balanced accuracy' },
    { key: 'recall_meningioma', label: 'Meningioma recall' },
    { key: 'conformal_coverage_meningioma', label: 'Meningioma set coverage' },
    { key: 'selective_accuracy', label: 'Accuracy when it answers' },
    { key: 'dice_mean', label: 'Segmentation Dice', digits: 2 },
  ];
  return (
    <div className="progress">
      <div className="progress__head">
        <span className="progress__model">
          <b>{before.label}</b>
          <span className="small muted">{before.summary}</span>
        </span>
        <span className="progress__arrow" aria-hidden="true">→</span>
        <span className="progress__model progress__model--new">
          <b>{after.label}</b>
          <span className="small muted">{after.summary}</span>
        </span>
      </div>
      <table className="progress__table">
        <caption className="visually-hidden">Test-split metrics before and after retraining</caption>
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col">{before.label}</th>
            <th scope="col">{after.label}</th>
            <th scope="col">Change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ key, label, digits }) => {
            const a = before.test[key];
            const b = after.test[key];
            if (a == null || b == null) return null;
            const dice = digits === 2;
            const fmt = (v: number) => (dice ? v.toFixed(2) : pct(v, 1));
            const delta = b - a;
            return (
              <tr key={key}>
                <th scope="row">{label}</th>
                <td className="num">{fmt(a)}</td>
                <td className="num progress__new">{fmt(b)}</td>
                <td className={`num ${delta >= 0 ? 'up' : 'down'}`}>
                  <span className="progress__bar" style={{ width: `${Math.min(100, Math.abs(delta) * (dice ? 100 : 300))}%` }} aria-hidden="true" />
                  {delta >= 0 ? '+' : '−'}
                  {dice ? Math.abs(delta).toFixed(2) : `${(Math.abs(delta) * 100).toFixed(1)} pts`}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
