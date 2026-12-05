import { useMemo, useState } from 'react';
import { useNavigate } from 'react-router';
import { API_BASE } from '../api/client';
import type { Explorer, ExplorerRecord } from '../api/types';
import { pct } from '../lib/format';

export type Outcome = 'correct' | 'abstained' | 'wrong';
export const outcomeOf = (r: ExplorerRecord): Outcome => (!r.accepted ? 'abstained' : r.correct ? 'correct' : 'wrong');

const LEGEND: { key: Outcome; label: string; swatch: string }[] = [
  { key: 'correct', label: 'Answered, correct', swatch: 'var(--accent)' },
  { key: 'abstained', label: 'Abstained (sent to a human)', swatch: 'repeating-linear-gradient(135deg, var(--abstain-fg) 0 2px, transparent 2px 4px)' },
  { key: 'wrong', label: 'Answered, wrong', swatch: 'var(--danger-fg)' },
];

/** Every held-out test slice as one cell, coloured by what the deployed decision rule did with it. */
export function Mosaic({ explorer }: { explorer: Explorer }) {
  const navigate = useNavigate();
  const [focus, setFocus] = useState<ExplorerRecord | null>(null);
  const [only, setOnly] = useState<Outcome | null>(null);
  const counts = useMemo(() => {
    const c: Record<Outcome, number> = { correct: 0, abstained: 0, wrong: 0 };
    for (const r of explorer.records) c[outcomeOf(r)]++;
    return c;
  }, [explorer]);
  // Group by outcome so the proportions read like a waffle chart.
  const ordered = useMemo(() => {
    const rank: Record<Outcome, number> = { correct: 0, abstained: 1, wrong: 2 };
    return [...explorer.records].sort((a, b) => rank[outcomeOf(a)] - rank[outcomeOf(b)] || b.confidence - a.confidence);
  }, [explorer]);
  const n = explorer.records.length;

  return (
    <div className="mosaic-wrap">
      <div className="mosaic" role="list" aria-label={`${n} held-out test slices`}>
        {ordered.map((r) => {
          const o = outcomeOf(r);
          return (
            <button
              key={r.id}
              type="button"
              role="listitem"
              className={`mosaic__cell mosaic__cell--${o} ${only && only !== o ? 'mosaic__cell--dim' : ''}`}
              aria-label={`Slice ${r.id}: true ${r.truth}, ${o === 'abstained' ? 'abstained' : `predicted ${r.pred}`}`}
              onMouseEnter={() => setFocus(r)}
              onFocus={() => setFocus(r)}
              onClick={() => navigate(`/explorer?slice=${r.id}`)}
            />
          );
        })}
      </div>
      <div className="panel">
        <h3>{n} slices · {explorer.summary.patients} patients</h3>
        <ul className="legend-list">
          {LEGEND.map((l) => (
            <li key={l.key}>
              <span className="swatch" style={{ background: l.swatch }} aria-hidden="true" />
              <button type="button" className="btn btn--ghost btn--small" style={{ justifyContent: 'flex-start', padding: 0, minHeight: 0 }} aria-pressed={only === l.key} onClick={() => setOnly(only === l.key ? null : l.key)}>
                {l.label}
              </button>
              <span className="num">
                {counts[l.key]} · {pct(counts[l.key] / n, 0)}
              </span>
            </li>
          ))}
        </ul>
        <div className="mosaic-peek" aria-live="polite">
          {focus ? (
            <>
              <img src={`${API_BASE}/explorer/${focus.id}/image.png`} alt="" width={96} height={96} />
              <div>
                <p className="mono" style={{ margin: 0 }}>
                  #{focus.id} · {focus.patient}
                </p>
                <p style={{ margin: '4px 0' }}>
                  Truth <strong>{focus.truth}</strong>
                </p>
                <p style={{ margin: 0 }} className="muted">
                  {focus.accepted ? (
                    <>
                      Model: {focus.pred} ({pct(focus.confidence)})
                    </>
                  ) : (
                    <>Model abstained: {focus.reasons.join('; ')}</>
                  )}
                </p>
              </div>
            </>
          ) : (
            <p className="muted small" style={{ gridColumn: '1 / -1', margin: 0 }}>
              Hover a cell to preview the slice; click to open it in the explorer.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
