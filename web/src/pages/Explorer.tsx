import { useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router';
import { api, API_BASE } from '../api/client';
import type { Explorer as ExplorerT, ExplorerRecord, SliceAnalysis } from '../api/types';
import { outcomeOf, type Outcome } from '../components/ContactSheet';
import { SliceResult } from '../components/SliceResult';
import { ErrorBlock, Loading } from '../components/Status';
import { HistogramChart, PerClassCoverage, ReliabilityDiagram, RiskCoverage } from '../components/Viz';
import { classColor } from '../lib/classes';
import { pct } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { useTitle } from '../lib/useTitle';

type Filter = 'all' | Outcome | 'ood' | 'ambiguous';
type Sort = 'confidence_asc' | 'confidence_desc' | 'dice_asc' | 'dice_desc' | 'id';
const PAGE = 48;

const FILTERS: { key: Filter; label: string; test: (r: ExplorerRecord) => boolean }[] = [
  { key: 'all', label: 'All', test: () => true },
  { key: 'correct', label: 'Correct', test: (r) => outcomeOf(r) === 'correct' },
  { key: 'wrong', label: 'Wrong answers', test: (r) => outcomeOf(r) === 'wrong' },
  { key: 'abstained', label: 'Abstained', test: (r) => outcomeOf(r) === 'abstained' },
  { key: 'ambiguous', label: 'Multi-class set', test: (r) => r.conformal_set.length > 1 },
  { key: 'ood', label: 'Flagged OOD', test: (r) => r.is_ood },
];

const SORTS: Record<Sort, { label: string; fn: (a: ExplorerRecord, b: ExplorerRecord) => number }> = {
  confidence_asc: { label: 'Least confident first', fn: (a, b) => a.confidence - b.confidence },
  confidence_desc: { label: 'Most confident first', fn: (a, b) => b.confidence - a.confidence },
  dice_asc: { label: 'Worst segmentation first', fn: (a, b) => a.dice - b.dice },
  dice_desc: { label: 'Best segmentation first', fn: (a, b) => b.dice - a.dice },
  id: { label: 'Slice id', fn: (a, b) => a.id - b.id },
};

function Badge({ r }: { r: ExplorerRecord }) {
  const o = outcomeOf(r);
  if (o === 'abstained') return <span className="tag tag--abstain">abstained</span>;
  if (o === 'wrong') return <span className="tag tag--danger">wrong</span>;
  return <span className="tag tag--accent">correct</span>;
}

function Detail({ record, onClose }: { record: ExplorerRecord | null; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [result, setResult] = useState<SliceAnalysis | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (record && !d.open) d.showModal?.();
    if (!record && d.open) d.close();
  }, [record]);

  useEffect(() => {
    if (!record) return;
    let cancelled = false;
    setResult(null);
    setError(null);
    api.analyzeExplorerSlice(record.id).then(
      (r) => !cancelled && setResult(r),
      (e: unknown) => !cancelled && setError(e),
    );
    return () => {
      cancelled = true;
    };
  }, [record]);

  return (
    <dialog ref={ref} className="drawer" aria-labelledby="drawer-title" onClose={onClose} onCancel={onClose}>
      {record && (
        <>
          <div className="drawer__head">
            <h2 id="drawer-title">
              Test slice <span className="mono">#{record.id}</span> <span className="faint small mono">· {record.patient}</span>
            </h2>
            <button type="button" className="btn btn--ghost btn--small" onClick={onClose} aria-label="Close slice details">
              ✕
            </button>
          </div>
          <div className="drawer__body">
            <div className="compare">
              <div className="compare__cell">
                <span>Ground truth</span>
                <strong>
                  <span className="class-dot" style={{ background: classColor(record.truth), marginRight: 8 }} aria-hidden="true" />
                  {record.truth}
                </strong>
              </div>
              <div className="compare__cell">
                <span>Deployed decision</span>
                <strong>{record.accepted ? record.pred : 'Abstained'}</strong> <Badge r={record} />
              </div>
              <div className="compare__cell">
                <span>Expert-mask Dice</span>
                <strong className="num">{record.dice.toFixed(3)}</strong>
              </div>
              <div className="compare__cell">
                <span>Truth inside conformal set</span>
                <strong>{record.covered ? 'Yes' : 'No'}</strong>
              </div>
            </div>
            <p className="small muted" style={{ margin: 0 }}>
              Re-running this slice through the live model now. The cyan outline is the expert segmentation; the lime fill is the model’s mask.
            </p>
            {error != null && <ErrorBlock error={error} />}
            {!result && error == null && <Loading label="Running the live model…" />}
            {result && <SliceResult result={result} truthMaskUrl={`${API_BASE}/explorer/${record.id}/mask.png?v=${result.model.sha256.slice(0, 8)}`} />}
          </div>
        </>
      )}
    </dialog>
  );
}

function Analysis({ ex }: { ex: ExplorerT }) {
  const a = ex.analysis;
  const target = ex.thresholds.coverage_target;
  const perClass = Object.entries(a.per_class).map(([name, v]) => ({ name, coverage: v.conformal_coverage, n: v.n, recall: v.recall, dice: v.mean_dice }));
  const worst = perClass.reduce((m, r) => (r.coverage < m.coverage ? r : m), perClass[0]!);
  const op = a.risk_coverage.operating_point;
  const same = a.risk_coverage.curve.reduce((b, q) => (Math.abs(q.coverage - op.coverage) < Math.abs(b.coverage - op.coverage) ? q : b), a.risk_coverage.curve[0]!);
  return (
    <section aria-labelledby="analysis-title">
      <div className="section-title">
        <h2 id="analysis-title">What the test set says</h2>
        <span className="small faint">Computed from the {ex.summary.n} records above</span>
      </div>
      {worst && worst.coverage < target && (
        <div className="callout callout--abstain">
          <p className="callout__title">Finding: the coverage guarantee is uneven across classes</p>
          <p>
            Overall the conformal set contains the true class {pct(ex.summary.conformal_coverage)} of the time, but for {worst.name.toLowerCase()}{' '}
            it is only {pct(worst.coverage)}. A single marginal threshold lets the easy classes subsidise the hard one. Class-conditional
            (Mondrian) conformal calibration, one threshold per class, is the fix being evaluated next.
          </p>
        </div>
      )}
      <div className="chart-grid" style={{ marginTop: 16 }}>
        <div className="panel">
          <h3>Reliability</h3>
          <ReliabilityDiagram bins={a.reliability} />
          <p className="small faint">Bars below the diagonal are overconfident bins; shaded gaps show the miscalibration. Most slices sit in the top bin.</p>
        </div>
        <div className="panel">
          <h3>Risk–coverage</h3>
          <RiskCoverage curve={a.risk_coverage.curve} operating={a.risk_coverage.operating_point} target={0.95} />
          <p className="small faint">
            Answering fewer slices buys accuracy. The amber dot is the deployed three-part rule
            {same && op.accuracy != null && same.accuracy > op.accuracy && (
              <>
                : at the same coverage a plain confidence threshold reaches {pct(same.accuracy)} versus {pct(op.accuracy)}, so the set-size
                and OOD gates turn away some correct answers in exchange for catching unfamiliar inputs
              </>
            )}
            .
          </p>
        </div>
        <div className="panel">
          <h3>Conformal coverage by class</h3>
          <PerClassCoverage rows={perClass} target={target} />
        </div>
        <div className="panel">
          <h3>Segmentation quality</h3>
          <HistogramChart hist={a.dice_histogram} title="Distribution of per-slice Dice against the expert mask" xLabel="Dice (predicted vs expert mask)" format={(v) => v.toFixed(1)} />
          <p className="small faint">Mean Dice {ex.summary.mean_dice.toFixed(2)}. Masks are rough: treat mm measurements as estimates.</p>
        </div>
        <div className="panel">
          <h3>Familiarity of genuine test slices</h3>
          <HistogramChart
            hist={a.ood_histogram}
            title="Distribution of Mahalanobis distance for genuine test slices"
            xLabel="Mahalanobis distance (capped at 2× threshold)"
            format={(v) => v.toFixed(0)}
            marker={{ value: ex.thresholds.ood, label: 'threshold' }}
          />
          <p className="small faint">Slices right of the threshold are rejected as unfamiliar even though they are real MRI.</p>
        </div>
      </div>
    </section>
  );
}

export default function Explorer() {
  useTitle('Test-set explorer');
  const state = useAsync((s) => api.explorer(s), []);
  const [params, setParams] = useSearchParams();
  const [filter, setFilter] = useState<Filter>('all');
  const [cls, setCls] = useState('all');
  const [sort, setSort] = useState<Sort>('confidence_asc');
  const [limit, setLimit] = useState(PAGE);

  const ex = state.status === 'ok' ? state.data : null;
  const selectedId = params.get('slice');
  const selected = ex && selectedId != null ? ex.records[Number(selectedId)] ?? null : null;

  const counts = useMemo(() => {
    const c: Partial<Record<Filter, number>> = {};
    if (ex) for (const f of FILTERS) c[f.key] = ex.records.filter((r) => f.test(r) && (cls === 'all' || r.truth === cls)).length;
    return c;
  }, [ex, cls]);

  const rows = useMemo(() => {
    if (!ex) return [];
    const f = FILTERS.find((x) => x.key === filter)!;
    return ex.records.filter((r) => f.test(r) && (cls === 'all' || r.truth === cls)).sort(SORTS[sort].fn);
  }, [ex, filter, cls, sort]);

  useEffect(() => setLimit(PAGE), [filter, cls, sort]);

  const open = (id: number) => setParams({ slice: String(id) }, { replace: false });
  const close = () => {
    params.delete('slice');
    setParams(params, { replace: true });
  };

  return (
    <div className="page">
      <header className="page-head">
        <p className="eyebrow">Held-out test split</p>
        <h1>Test-set explorer</h1>
        <p className="lede">
          Every slice the model was evaluated on, with what the deployed rule decided and how its mask compares with the expert’s. Mistakes
          and abstentions are first-class citizens here: sort by least confident or worst segmentation to see where it struggles.
        </p>
      </header>

      {state.status === 'loading' && <Loading label="Loading the test set…" />}
      {state.status === 'error' && <ErrorBlock error={state.error} onRetry={state.reload} />}

      {ex && (
        <>
          <div className="stat-row">
            <div className="metric">
              <span className="metric__label">Slices · patients</span>
              <span className="metric__value">
                {ex.summary.n}
                <small>· {ex.summary.patients}</small>
              </span>
            </div>
            <div className="metric">
              <span className="metric__label">Accuracy, all slices</span>
              <span className="metric__value">{pct(ex.summary.accuracy)}</span>
            </div>
            <div className="metric">
              <span className="metric__label">Answered</span>
              <span className="metric__value">{pct(ex.summary.answered)}</span>
            </div>
            <div className="metric">
              <span className="metric__label">Accuracy when answered</span>
              <span className="metric__value">{ex.summary.accuracy_when_answered != null ? pct(ex.summary.accuracy_when_answered) : '—'}</span>
            </div>
            <div className="metric">
              <span className="metric__label">Mean Dice</span>
              <span className="metric__value">{ex.summary.mean_dice.toFixed(2)}</span>
            </div>
          </div>

          <div className="toolbar" role="group" aria-label="Filter slices">
            <div className="segmented">
              {FILTERS.map((f) => (
                <button key={f.key} type="button" aria-pressed={filter === f.key} onClick={() => setFilter(f.key)}>
                  {f.label} <span className="count">{counts[f.key] ?? 0}</span>
                </button>
              ))}
            </div>
            <span className="toolbar__spacer" />
            <label className="small">
              <span className="visually-hidden">True class</span>
              <select value={cls} onChange={(e) => setCls(e.target.value)} aria-label="True class">
                <option value="all">All classes</option>
                {ex.classes.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
            <label className="small">
              <span className="visually-hidden">Sort</span>
              <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} aria-label="Sort slices">
                {Object.entries(SORTS).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {rows.length === 0 ? (
            <div className="empty-state">
              <p>No slices match these filters.</p>
            </div>
          ) : (
            <ul className="thumb-grid" aria-label={`${rows.length} slices`}>
              {rows.slice(0, limit).map((r) => (
                <li key={r.id}>
                  <button type="button" className={`thumb thumb--${outcomeOf(r)}`} onClick={() => open(r.id)} aria-label={`Open slice ${r.id}: true ${r.truth}`}>
                    <span className="thumb__img">
                      <img src={`${API_BASE}/explorer/${r.id}/image.png?v=${ex.model.sha256.slice(0, 8)}`} alt="" width={128} height={128} loading="lazy" />
                      <span className="thumb__badge">
                        <Badge r={r} />
                      </span>
                    </span>
                    <span className="thumb__meta">
                      <span className="prob__name" style={{ gap: 6 }}>
                        <span className="class-dot" style={{ background: classColor(r.truth) }} aria-hidden="true" />
                        {r.truth}
                      </span>
                      <span className="num">{pct(r.confidence, 0)}</span>
                    </span>
                    <span className="thumb__meta">
                      <span className="faint">{r.accepted ? (r.correct ? 'predicted ✓' : `→ ${r.pred}`) : `set of ${r.conformal_set.length}`}</span>
                      <span className="num faint">Dice {r.dice.toFixed(2)}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
          {rows.length > limit && (
            <div className="pager">
              <button type="button" className="btn" onClick={() => setLimit((l) => l + PAGE * 2)}>
                Show more ({rows.length - limit} left)
              </button>
            </div>
          )}

          <Analysis ex={ex} />

          <p className="small faint" style={{ marginTop: 24 }}>
            {ex.source} Re-running a slice uses the stored 8-bit model-grid image, which reproduces the original decision for{' '}
            {pct(ex.summary.png_roundtrip_agreement)} of slices (the rest sit on a threshold). Model <span className="mono">{ex.model.model_id}</span>.
          </p>
          <Detail record={selected} onClose={close} />
        </>
      )}
    </div>
  );
}
