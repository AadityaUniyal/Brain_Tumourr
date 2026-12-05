import type { ReactNode } from 'react';
import { Link } from 'react-router';
import { api } from '../api/client';
import type { Evidence, Explorer } from '../api/types';
import { Mosaic } from '../components/Mosaic';
import { ScanHero } from '../components/ScanHero';
import { CiBar } from '../components/Viz';
import { pct } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { useMeta } from '../lib/MetaContext';
import { useReveal } from '../lib/useReveal';
import { useTitle } from '../lib/useTitle';
import type { ModelStatus } from '../api/types';

const STATUS_TEXT: Record<ModelStatus, string> = { active: 'active', not_trained: 'not trained yet', withdrawn: 'withdrawn' };

function Reveal({ children, className = '' }: { children: ReactNode; className?: string }) {
  const ref = useReveal<HTMLDivElement>();
  return (
    <div ref={ref} className={`reveal ${className}`}>
      {children}
    </div>
  );
}

const Icon = {
  input: <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><rect x="2.5" y="2.5" width="13" height="13" rx="2" fill="none" stroke="currentColor" strokeWidth="1.4" /><circle cx="9" cy="9" r="3.2" fill="none" stroke="currentColor" strokeWidth="1.4" /></svg>,
  net: <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M3 4h4v4H3zM11 2h4v4h-4zM11 12h4v4h-4zM7 6l4-2M7 6l4 8" fill="none" stroke="currentColor" strokeWidth="1.4" /></svg>,
  temp: <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M9 2.5v8.2a2.8 2.8 0 1 1-1.6 0V2.5a.8.8 0 0 1 1.6 0z" fill="none" stroke="currentColor" strokeWidth="1.4" /></svg>,
  set: <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M6 3C3.5 3 4 9 2 9c2 0 1.5 6 4 6M12 3c2.5 0 2 6 4 6-2 0-1.5 6-4 6" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" /></svg>,
  ood: <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="8" cy="9" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.4" strokeDasharray="2 2" /><circle cx="15" cy="4" r="1.6" fill="currentColor" /></svg>,
  gate: <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M2 9h5l2-4 2 8 2-4h3" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" /></svg>,
};

function MetricsBand({ e, ex }: { e: Evidence; ex: Explorer | null }) {
  const sm = e.slice_model;
  const u = sm.uncertainty;
  return (
    <div className="metrics-band">
      <div className="metric">
        <span className="metric__label">Accuracy, all test slices</span>
        <span className="metric__value">{pct(sm.overall.accuracy.value)}</span>
        <CiBar m={sm.overall.accuracy} lo={0.6} label="Accuracy" />
        <span className="metric__ci">95% CI {pct(sm.overall.accuracy.ci_low ?? 0)}–{pct(sm.overall.accuracy.ci_high ?? 0)}</span>
      </div>
      <div className="metric">
        <span className="metric__label">Accuracy when it answers</span>
        <span className="metric__value">{pct(u.selective_accuracy.value)}</span>
        <CiBar m={u.selective_accuracy} lo={0.6} target={u.selective_target_accuracy} label="Selective accuracy" />
        <span className="metric__ci">
          answers {pct(u.selective_coverage.value, 0)} · target {pct(u.selective_target_accuracy, 0)}, not met
        </span>
      </div>
      <div className="metric">
        <span className="metric__label">Conformal set holds the truth</span>
        <span className="metric__value">{pct(u.conformal_coverage.value)}</span>
        <CiBar m={u.conformal_coverage} lo={0.6} target={u.conformal_target_coverage} label="Conformal coverage" />
        <span className="metric__ci">
          {ex ? <>meningioma only {pct(ex.analysis.per_class.Meningioma?.conformal_coverage ?? 0)}</> : <>target {pct(u.conformal_target_coverage, 0)}</>}
        </span>
      </div>
      <div className="metric">
        <span className="metric__label">Calibration error (ECE)</span>
        <span className="metric__value">{sm.overall.ece_after_temperature.value.toFixed(3)}</span>
        <span className="metric__ci">
          95% CI {sm.overall.ece_after_temperature.ci_low?.toFixed(3)}–{sm.overall.ece_after_temperature.ci_high?.toFixed(3)}
        </span>
        <span className="metric__note">after temperature scaling</span>
      </div>
      {sm.ood && (
        <div className="metric">
          <span className="metric__label">Genuine slices wrongly rejected as OOD</span>
          <span className="metric__value">{pct(sm.ood.test_false_rejection.value)}</span>
          <span className="metric__ci">
            95% CI {pct(sm.ood.test_false_rejection.ci_low ?? 0)}–{pct(sm.ood.test_false_rejection.ci_high ?? 0)}
          </span>
          <span className="metric__note">Mahalanobis check on 512-d features</span>
        </div>
      )}
    </div>
  );
}

export default function Home() {
  useTitle('');
  const meta = useMeta();
  const evidence = useAsync((s) => api.evidence(s), []);
  const explorer = useAsync((s) => api.explorer(s), []);
  const ev = evidence.status === 'ok' ? evidence.data : null;
  const ex = explorer.status === 'ok' ? explorer.data : null;
  const cal = ev?.slice_model.uncertainty.calibration;
  const leak = ev?.slice_model.leakage;
  const errors = ex ? ex.records.filter((r) => !r.correct) : [];
  const caught = errors.filter((r) => !r.accepted).length;

  return (
    <div className="home">
      {/* ------------------------------------------------------------------ hero */}
      <section className="hero">
        <div className="container hero__grid">
          <div>
            <p className="eyebrow">Brain tumour MRI · research prototype</p>
            <h1>
              A tumour classifier that knows when to say <span className="accent">“I’m not sure.”</span>
            </h1>
            <p className="lede">
              Sulcus reads one contrast-enhanced T1 MRI slice, names the likely tumour (meningioma, glioma or pituitary), outlines it
              and measures it. Every answer carries calibrated probabilities, a conformal prediction set and an out-of-distribution check,
              and when any of them says the case is unclear, it <strong>abstains</strong> and sends it to a human instead of guessing.
            </p>
            <div className="hero__ctas">
              <Link to="/slice" className="btn btn--primary btn--large">
                Analyse a slice <span className="arrow" aria-hidden="true">→</span>
              </Link>
              <Link to="/explorer" className="btn btn--large">
                Explore {ex ? ex.summary.n : 474} test slices
              </Link>
            </div>
            <ul className="hero__facts">
              <li>ONNX Runtime, no PyTorch at serve time</li>
              <li>Patient-level splits</li>
              <li>Bootstrap 95% CIs</li>
            </ul>
          </div>
          <ScanHero explorer={ex} />
        </div>
      </section>

      {/* ---------------------------------------------------------------- metrics */}
      <section className="container" aria-labelledby="numbers-title">
        <div className="section-title">
          <h2 id="numbers-title" className="visually-hidden">Headline numbers</h2>
          <p className="small muted" style={{ margin: 0 }}>
            Measured once on {ev ? ev.slice_model.test_set.slices : 474} held-out slices from {ev ? ev.slice_model.test_set.patients : 35} patients
            the model never saw. Thresholds were fitted on a separate validation fold.
          </p>
          <Link to="/evidence" className="small">Full evidence →</Link>
        </div>
        {ev ? <MetricsBand e={ev} ex={ex} /> : <div className="skeleton" style={{ height: 150 }} />}
      </section>

      {/* --------------------------------------------------------------- pipeline */}
      <section className="section">
        <div className="container">
          <Reveal className="section__head">
            <h2>How a decision is made</h2>
            <p>
              Six steps from pixels to an answer. Four of them are about uncertainty: the network’s raw scores are calibrated, turned into a
              set of plausible classes, checked for unfamiliar inputs, and only then allowed to become an answer.
            </p>
          </Reveal>
          <Reveal>
            <ol className="pipeline" style={{ listStyle: 'none', margin: 0, padding: 0 }}>
              <li className="pipeline__step">
                <span className="pipeline__icon">{Icon.input}</span>
                <h3>Read &amp; normalise</h3>
                <p>PNG, JPEG, DICOM, NIfTI or MAT. Min-max intensity, area-resampled to the model grid. Spacing comes from DICOM tags when present.</p>
                <span className="pipeline__param">128 × 128 · INTER_AREA</span>
              </li>
              <li className="pipeline__step">
                <span className="pipeline__icon">{Icon.net}</span>
                <h3>Dual-head CNN</h3>
                <p>One encoder, two heads: a 3-class classifier and a tumour segmentation decoder, exported to ONNX with parity checks.</p>
                <span className="pipeline__param">logits · mask · 512-d embedding</span>
              </li>
              <li className="pipeline__step">
                <span className="pipeline__icon">{Icon.temp}</span>
                <h3>Temperature scaling</h3>
                <p>Rescales overconfident logits so a stated 90% behaves like 90%. Fitted on validation only.</p>
                <span className="pipeline__param">T = {cal ? cal.temperature.toFixed(3) : '…'}</span>
              </li>
              <li className="pipeline__step">
                <span className="pipeline__icon">{Icon.set}</span>
                <h3>Conformal set</h3>
                <p>Every class whose score clears a split-conformal threshold. One class means a clear answer; two or more means ambiguity.</p>
                <span className="pipeline__param">q̂ = {cal ? cal.conformal_q_hat.toFixed(3) : '…'} · target 95%</span>
              </li>
              <li className="pipeline__step pipeline__step--gate">
                <span className="pipeline__icon">{Icon.ood}</span>
                <h3>Familiarity check</h3>
                <p>Mahalanobis distance of the image’s features to the training data. Photos, text, other scans and noise land far away.</p>
                <span className="pipeline__param">distance ≤ {cal ? cal.ood_threshold.toFixed(1) : '…'}</span>
              </li>
              <li className="pipeline__step pipeline__step--gate">
                <span className="pipeline__icon">{Icon.gate}</span>
                <h3>Answer or abstain</h3>
                <p>Answer only if the set has one class, confidence clears the bar, and the input looks familiar. Otherwise: human review.</p>
                <span className="pipeline__param">confidence ≥ {cal ? cal.confidence_threshold.toFixed(2) : '…'}</span>
              </li>
            </ol>
          </Reveal>
        </div>
      </section>

      {/* ----------------------------------------------------------------- mosaic */}
      <section className="section section--line">
        <div className="container">
          <Reveal className="section__head">
            <h2>Every test slice, at a glance</h2>
            <p>
              Each square is one held-out slice, coloured by what the deployed rule did with it.
              {ex && (
                <>
                  {' '}
                  The top-ranked class is wrong on {errors.length} slices; abstaining catches {caught} of them, and {errors.length - caught} still
                  go out as confident wrong answers. That gap is why this is a research prototype.
                </>
              )}{' '}
              Click any square to inspect it.
            </p>
          </Reveal>
          {ex ? <Mosaic explorer={ex} /> : explorer.status === 'error' ? <p className="muted">The test-set explorer is unavailable.</p> : <div className="skeleton" style={{ height: 260 }} />}
        </div>
      </section>

      {/* ---------------------------------------------------------------- honesty */}
      <section className="section section--line">
        <div className="container">
          <Reveal className="section__head">
            <h2>Built to be checked, not believed</h2>
            <p>
              A leaky split or an untested claim makes any number meaningless. These are the checks that shaped what this project reports, and
              what it stopped reporting.
            </p>
          </Reveal>
          <div className="two-col">
            <Reveal>
              {leak ? (
                <div className="leak">
                  <div className="leak__item leak__item--bad">
                    <div className="leak__num">{leak.naive_split_leakage_pct.toFixed(1)}%</div>
                    <p className="small" style={{ margin: 0 }}>
                      of test patients also appear in training under a naive slice-level split. Every metric would be inflated.
                    </p>
                  </div>
                  <div className="leak__item leak__item--good">
                    <div className="leak__num">{leak.patient_split_leakage_pct.toFixed(1)}%</div>
                    <p className="small" style={{ margin: 0 }}>
                      leakage with the patient-level split used here. Enforced by a CI regression gate on every push.
                    </p>
                  </div>
                </div>
              ) : (
                <div className="skeleton" style={{ height: 170 }} />
              )}
            </Reveal>
            <Reveal>
              <div className="withdrawn-note">
                <h3>Withdrawn: the “virtual biopsy” model</h3>
                <p className="small">
                  An earlier model reported IDH, 1p/19q and survival predictions on TCGA patients. Those results were invalid: imaging
                  features came from <em>different</em> patients and were randomly attached to TCGA labels, and the cohort label was given
                  to the model as an input. It is withdrawn and its numbers are not shown. A patient-matched 3D pipeline is being built to
                  replace it.
                </p>
                <Link to="/evidence#wd-ev" className="small">What was withdrawn →</Link>
              </div>
            </Reveal>
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------ engineering */}
      <section className="section section--line">
        <div className="container">
          <Reveal className="section__head">
            <h2>Engineering</h2>
            <p>Small, reproducible and cheap to run: a research model treated like a production service.</p>
          </Reveal>
          <div className="card-grid">
            <Reveal className="feature">
              <span className="feature__kicker">Serving</span>
              <span className="feature__big">~60 ms</span>
              <h3>Torch-free inference</h3>
              <p>ONNX Runtime and NumPy only: the PyTorch checkpoint is exported with logits and Grad-CAM parity checks to 1e-6. About 230 MB of memory, measured locally.</p>
            </Reveal>
            <Reveal className="feature">
              <span className="feature__kicker">CI</span>
              <span className="feature__big">9 gates</span>
              <h3>Regression floors</h3>
              <p>Leakage, AUROC, accuracy, ECE, selective accuracy, conformal coverage, OOD false rejection, worst-case OOD detection and B1 robustness block a merge if they slip.</p>
            </Reveal>
            <Reveal className="feature">
              <span className="feature__kicker">Statistics</span>
              <span className="feature__big">2,000×</span>
              <h3>Patient-level bootstrap</h3>
              <p>Confidence intervals resample patients, not slices, so correlated slices from one person don’t fake precision.</p>
            </Reveal>
            <Reveal className="feature">
              <span className="feature__kicker">Cloud</span>
              <span className="feature__big">0 → 1</span>
              <h3>Azure Container Apps</h3>
              <p>One slim image built and smoke-tested by GitHub Actions, published to GHCR, scaled to zero when idle. Audit events go to Azure Table Storage.</p>
            </Reveal>
          </div>
        </div>
      </section>

      {/* ----------------------------------------------------------------- models */}
      <section className="section section--line" aria-labelledby="models-title">
        <div className="container">
          <div className="section-title" style={{ marginTop: 0 }}>
            <h2 id="models-title">Models</h2>
          </div>
          {meta.status === 'ok' ? (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    <th scope="col">Task</th>
                    <th scope="col">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {meta.data.models.map((m) => (
                    <tr key={m.model_id}>
                      <td className="mono">{m.model_id}</td>
                      <td>{m.task === '2d_slice' ? '2D slice classification + segmentation' : m.task === '3d_glioma_pipeline' ? '3D glioma pipeline' : m.task}</td>
                      <td>
                        <span className={`tag tag--status-${m.status}`}>{STATUS_TEXT[m.status]}</span>
                      </td>
                    </tr>
                  ))}
                  {meta.data.withdrawn.map((w) => (
                    <tr key={w.model_id}>
                      <td className="mono">{w.model_id}</td>
                      <td>radiogenomics / survival</td>
                      <td>
                        <span className="tag tag--status-withdrawn">withdrawn</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : meta.status === 'error' ? (
            <p className="muted">Model status is unavailable (the API could not be reached).</p>
          ) : (
            <p className="muted">Loading model status…</p>
          )}
        </div>
      </section>

      <section className="container">
        <div className="cta-band">
          <h2>Bring a slice. See the answer, or the reason there isn’t one.</h2>
          <div className="hero__ctas" style={{ margin: 0 }}>
            <Link to="/slice" className="btn btn--primary btn--large">
              Open slice analysis <span className="arrow" aria-hidden="true">→</span>
            </Link>
            <Link to="/evidence" className="btn btn--large">
              Read the evidence
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
