import { useState } from 'react';
import { Link, useParams } from 'react-router';
import { api } from '../api/client';
import type { CaseDetail } from '../api/types';
import { SurvivalChart } from '../components/Charts';
import { NiivueViewer } from '../components/NiivueViewer';
import { ErrorBlock, Loading } from '../components/Status';
import { pct, shortHash } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { useTitle } from '../lib/useTitle';

function QcBadge({ qc }: { qc: CaseDetail['qc'] }) {
  return (
    <span className={`tag ${qc.passed ? 'tag--accent' : 'tag--danger'}`} title={qc.method}>
      QC {qc.passed ? 'passed' : 'failed'} · {qc.segmentation_quality.toFixed(2)}
    </span>
  );
}

function DiagnosisPanel({ d }: { d: CaseDetail }) {
  const { idh_mutant: idh, codeletion_1p19q: codel, integrated_diagnosis: dx } = d.predictions;
  return (
    <section className="panel" aria-labelledby="dx-title">
      <h2 id="dx-title">Integrated diagnosis</h2>
      {dx.abstained ? (
        <div className="decision decision--abstained" data-decision="abstained">
          <p className="decision__kicker">Abstained</p>
          <p className="decision__label">No integrated diagnosis offered</p>
          {dx.reasons.length > 0 && (
            <ul className="decision__reasons">
              {dx.reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          )}
        </div>
      ) : (
        <div className="decision decision--accepted" data-decision="accepted">
          <p className="decision__kicker">Model estimate</p>
          <p className="decision__label">{dx.label}</p>
        </div>
      )}

      <h3>IDH mutation</h3>
      {idh.abstained || idh.probability == null ? (
        <p className="pred pred--abstained">
          <span className="tag tag--abstain">abstained</span> IDH status not estimated
        </p>
      ) : (
        <>
          <div className="hbar">
            <div className="hbar__head">
              <span>P(IDH-mutant)</span>
              <span className="num">{pct(idh.probability)}</span>
            </div>
            <div className="bar" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(idh.probability * 100)} aria-label="Probability IDH-mutant">
              <div className="bar__fill" style={{ width: `${Math.max(0.6, idh.probability * 100)}%` }} />
            </div>
          </div>
          <p className="small">
            Conformal set: {idh.conformal_set?.length ? `{ ${idh.conformal_set.join(', ')} }` : '—'}
            {idh.conformal_set && idh.conformal_set.length > 1 && ' (both statuses plausible)'}
          </p>
        </>
      )}

      {codel.not_applicable_reason ? (
        <p className="small muted">1p/19q codeletion: not applicable ({codel.not_applicable_reason}).</p>
      ) : (
        <>
          <h3>1p/19q codeletion</h3>
          {codel.abstained || codel.probability == null ? (
            <p className="pred pred--abstained">
              <span className="tag tag--abstain">abstained</span> 1p/19q status not estimated
            </p>
          ) : (
            <p>
              P(codeleted) <span className="num">{pct(codel.probability)}</span>; conformal set{' '}
              {codel.conformal_set?.length ? `{ ${codel.conformal_set.join(', ')} }` : '—'}
            </p>
          )}
        </>
      )}
    </section>
  );
}

function CaseBody({ d }: { d: CaseDetail }) {
  const [reveal, setReveal] = useState(false);
  const s = d.predictions.survival;
  const gt = d.ground_truth;
  const mock = d.case_id.startsWith('MOCK') || d.source.includes('MOCK');
  return (
    <>
      <header className="page-head page-head--row">
        <div>
          <p className="eyebrow">
            <Link to="/cases">Case library</Link> /
          </p>
          <h1 className="mono">{d.case_id}</h1>
          <p className="muted">
            {d.source} · {d.demographics.age} y · {d.demographics.sex === 'M' ? 'male' : 'female'}
          </p>
        </div>
        <div className="head-badges">
          {mock && <span className="tag tag--mock">MOCK DATA</span>}
          <QcBadge qc={d.qc} />
        </div>
      </header>

      <div className="case-layout">
        <div className="case-layout__viewer">
          <NiivueViewer detail={d} />
        </div>
        <div className="stack">
          <DiagnosisPanel d={d} />
          <section className="panel" aria-labelledby="vol-title">
            <h2 id="vol-title">Volumetrics</h2>
            <table className="table table--compact">
              <tbody>
                <tr><th scope="row"><span className="swatch" style={{ background: 'var(--seg-3)' }} aria-hidden="true" /> Enhancing tumour</th><td className="num">{d.volumetrics.enhancing_cm3.toFixed(1)} cm³</td></tr>
                <tr><th scope="row"><span className="swatch" style={{ background: 'var(--seg-1)' }} aria-hidden="true" /> Necrotic core</th><td className="num">{d.volumetrics.necrotic_cm3.toFixed(1)} cm³</td></tr>
                <tr><th scope="row"><span className="swatch" style={{ background: 'var(--seg-2)' }} aria-hidden="true" /> Oedema</th><td className="num">{d.volumetrics.oedema_cm3.toFixed(1)} cm³</td></tr>
                <tr className="table__total"><th scope="row">Total</th><td className="num">{d.volumetrics.total_cm3.toFixed(1)} cm³</td></tr>
              </tbody>
            </table>
            <p className="small muted">
              Location: {d.location.hemisphere} hemisphere, {d.location.crosses_midline ? 'crosses' : 'does not cross'} the midline.
              QC: {d.qc.method}.
            </p>
          </section>
        </div>
      </div>

      <section className="panel" aria-labelledby="surv-title">
        <h2 id="surv-title">Prognosis</h2>
        <p className="small muted">
          Predicted overall survival compared with a curve that uses only age and sex. If the two curves are close, the imaging adds
          little for this case.
        </p>
        <SurvivalChart
          curve={s.curve}
          ci={s.curve_ci}
          baseline={s.baseline_age_sex_curve}
          medianMonths={s.median_months}
          observed={reveal && gt.os_months != null ? { months: gt.os_months, deceased: gt.deceased } : null}
        />
      </section>

      <div className="two-col">
        <section className="panel" aria-labelledby="exp-title">
          <h2 id="exp-title">What pushed the estimate</h2>
          {d.explanations.length === 0 ? (
            <p className="muted">No explanations available.</p>
          ) : (
            <ul className="explanations">
              {d.explanations.map((e) => (
                <li key={e.feature}>
                  <span>{e.feature}</span>
                  <span className="muted small">{e.direction}</span>
                  <span className="num">{e.contribution >= 0 ? '+' : '−'}{Math.abs(e.contribution).toFixed(2)}</span>
                </li>
              ))}
            </ul>
          )}
          <p className="small muted">Contributions are model attributions, not causes.</p>
        </section>

        <section className="panel" aria-labelledby="gt-title">
          <h2 id="gt-title">Ground truth</h2>
          <p className="small muted">Hidden by default so you can judge the prediction first.</p>
          <button type="button" className="btn" aria-pressed={reveal} aria-controls="gt-body" onClick={() => setReveal((r) => !r)}>
            {reveal ? 'Hide ground truth' : 'Reveal ground truth'}
          </button>
          <div id="gt-body" hidden={!reveal}>
            {reveal && (
              <dl className="kv">
                <dt>IDH</dt>
                <dd>{gt.idh}</dd>
                <dt>1p/19q</dt>
                <dd>{gt.codeletion_1p19q}</dd>
                <dt>Overall survival</dt>
                <dd>{gt.os_months != null ? `${gt.os_months} months${gt.deceased ? ' (deceased)' : gt.deceased === false ? ' (censored)' : ''}` : 'unknown'}</dd>
              </dl>
            )}
          </div>
        </section>
      </div>

      <p className="small muted model-line">
        Model <span className="mono">{d.model.model_id}</span> · SHA-256 <span className="mono" title={d.model.sha256}>{shortHash(d.model.sha256)}</span>
      </p>
    </>
  );
}

export default function CaseViewer() {
  const { id = '' } = useParams();
  useTitle(`Case ${id}`);
  const state = useAsync((s) => api.caseDetail(id, s), [id]);
  return (
    <div className="page">
      {state.status === 'loading' && <Loading label="Loading case…" />}
      {state.status === 'error' && (
        <>
          <h1>Case {id}</h1>
          <ErrorBlock error={state.error} onRetry={state.reload} />
          <p>
            <Link to="/cases">Back to the case library</Link>
          </p>
        </>
      )}
      {state.status === 'ok' && <CaseBody d={state.data} />}
    </div>
  );
}
