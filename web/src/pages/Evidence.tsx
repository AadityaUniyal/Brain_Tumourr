import { api } from '../api/client';
import type { Evidence as EvidenceT, Pipeline3dRow } from '../api/types';
import { ConfusionMatrix, HBar } from '../components/Charts';
import { Dumbbell, ForestPlot } from '../components/Viz';
import { ExternalEvidence } from '../components/ExternalEvidence';
import { OnDeviceEvidence } from '../components/OnDeviceEvidence';
import { OutlineFailures } from '../components/OutlineFailures';
import { Progress } from '../components/Progress';
import { ErrorBlock, Loading } from '../components/Status';
import { normalisePipeline3d, num, pct, withCI } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { useTitle } from '../lib/useTitle';

const SPLIT_LABEL: Record<string, string> = { internal_cv: 'Internal cross-validation', external_tcga: 'External test (TCGA)' };

/** A difference in accuracy as signed percentage points, e.g. "−3.4". */
const points = (v: number) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v * 100).toFixed(1)}`;

function fmtValue(v: number) {
  return Math.abs(v) <= 1 ? v.toFixed(3) : v.toFixed(1);
}

function Pipeline3d({ data }: { data: EvidenceT['pipeline_3d'] }) {
  const tasks = normalisePipeline3d(data);
  if (!tasks || Object.keys(tasks).length === 0) {
    return (
      <div className="empty-state" data-testid="pipeline3d-empty">
        <h3>Not yet available</h3>
        <p>
          The patient-matched 3D glioma pipeline (segmentation, IDH, 1p/19q, survival) has not produced evaluated results yet.
          Its results will appear here with 95% confidence intervals, next to simple baselines, for internal cross-validation and
          the external TCGA test set.
        </p>
      </div>
    );
  }
  return (
    <div className="stack stack--gap" data-testid="pipeline3d-results">
      {Object.entries(tasks).map(([task, rows]) => (
        <div key={task} className="table-wrap">
          <table className="table table--fixed">
            <caption>{task}</caption>
            <thead>
              <tr>
                <th scope="col">Model / baseline</th>
                <th scope="col">Split</th>
                <th scope="col">Metric</th>
                <th scope="col" className="num">Value</th>
                <th scope="col" className="num">95% CI</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r: Pipeline3dRow, i) => (
                <tr key={`${r.model}-${r.metric}-${r.split}-${i}`}>
                  <td>{r.model}</td>
                  <td>{SPLIT_LABEL[r.split] ?? r.split}</td>
                  <td>{r.metric}</td>
                  <td className="num">{fmtValue(r.value)}</td>
                  <td className="num">{r.ci_low != null && r.ci_high != null ? `${fmtValue(r.ci_low)} – ${fmtValue(r.ci_high)}` : 'not reported'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  );
}

export function EvidenceView({ e }: { e: EvidenceT }) {
  const sm = e.slice_model;
  const u = sm.uncertainty;
  return (
    <div className="report">
      <nav className="toc" aria-label="On this page">
        <ol>
          {sm.history && sm.history.length > 1 && <li><a href="#hist-ev">Version history</a></li>}
          <li><a href="#slice-ev">Test-set results</a></li>
          {sm.baselines && <li><a href="#base-ev">Classical baselines</a></li>}
          {sm.external && <li><a href="#ext-ev">External test</a></li>}
          <li><a href="#sel-ev">Uncertainty &amp; abstention</a></li>
          {sm.leakage && <li><a href="#leak-ev">Leakage check</a></li>}
          {sm.ood && <li><a href="#ood-ev">Out-of-distribution</a></li>}
          {sm.segmentation_failures && <li><a href="#seg-fail-ev">Where outlines fail</a></li>}
          {sm.on_device && <li><a href="#dev-ev">On-device model</a></li>}
          <li><a href="#p3d-ev">3D glioma pipeline</a></li>
          <li><a href="#lim-ev">Limitations</a></li>
          <li><a href="#wd-ev">Withdrawn models</a></li>
        </ol>
      </nav>
      <div className="report__body">
      <section className="panel" aria-labelledby="forest-ev">
        <h2 id="forest-ev">At a glance</h2>
        <ForestPlot
          rows={[
            { label: 'Accuracy', m: sm.overall.accuracy },
            { label: 'Balanced accuracy', m: sm.overall.balanced_accuracy },
            { label: 'Accuracy when answered', m: u.selective_accuracy, target: u.selective_target_accuracy },
            { label: 'Share answered', m: u.selective_coverage },
            { label: 'Conformal coverage', m: u.conformal_coverage, target: u.conformal_target_coverage },
            ...(sm.ood ? [{ label: 'OOD false rejection', m: sm.ood.test_false_rejection }] : []),
          ]}
          lo={0}
          hi={1}
        />
      </section>
      {sm.history && sm.history.length > 1 && (
        <section className="panel" aria-labelledby="hist-ev">
          <h2 id="hist-ev">What retraining and recalibration changed</h2>
          <p className="small muted">
            Same network and the same untouched test split for every version; calibration is never fitted on test. v3 changed the training
            recipe and fixed a preprocessing bug. v3.1 keeps the v3 weights and refits only the thresholds, on out-of-fold scores from all
            five training folds instead of one easy fold. That change was made after reading v3&rsquo;s test results, and is reported as such.
          </p>
          <Progress history={sm.history} />
        </section>
      )}
      <section className="panel" aria-labelledby="slice-ev">
        <h2 id="slice-ev">2D slice model (held-out test set)</h2>
        <p>
          <strong>{sm.test_set.slices}</strong> slices from <strong>{sm.test_set.patients}</strong> patients never seen in training (
          {sm.test_set.source}). Single hospital, single sequence{sm.external ? ' (see the external test below)' : '; no external test set'}. Brackets are patient-level bootstrap 95% confidence
          intervals{sm.bootstrap ? ` (${sm.bootstrap.replicates.toLocaleString('en-GB')} resamples)` : ''}; with 35 patients they are wide.
        </p>
        <div className="two-col">
          <div className="table-wrap">
            <table className="table">
              <caption>Overall</caption>
              <tbody>
                <tr><th scope="row">Accuracy</th><td className="num">{withCI(sm.overall.accuracy)}</td></tr>
                <tr><th scope="row">Balanced accuracy</th><td className="num">{withCI(sm.overall.balanced_accuracy)}</td></tr>
                <tr><th scope="row">Macro F1</th><td className="num">{withCI(sm.overall.macro_f1, false)}</td></tr>
                <tr><th scope="row">Macro AUROC</th><td className="num">{withCI(sm.overall.auroc_macro, false)}</td></tr>
                <tr><th scope="row">Calibration error (ECE, after temperature)</th><td className="num">{withCI(sm.overall.ece_after_temperature, false)}</td></tr>
                {sm.overall.ece_before_temperature != null && (
                  <tr><th scope="row">ECE before temperature</th><td className="num">{num(sm.overall.ece_before_temperature, 3)}</td></tr>
                )}
                <tr><th scope="row">Segmentation Dice (mean)</th><td className="num">{withCI(sm.segmentation.dice, false)}</td></tr>
                <tr><th scope="row">Segmentation IoU (mean)</th><td className="num">{num(sm.segmentation.iou, 3)}</td></tr>
              </tbody>
            </table>
          </div>
          <div className="table-wrap">
            <table className="table">
              <caption>Per class</caption>
              <thead>
                <tr>
                  <th scope="col">Class</th>
                  <th scope="col" className="num">Precision</th>
                  <th scope="col" className="num">Recall</th>
                  <th scope="col" className="num">F1</th>
                  <th scope="col" className="num">n</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(sm.per_class).map(([k, v]) => (
                  <tr key={k}>
                    <th scope="row">{k}</th>
                    <td className="num">{num(v.precision, 3)}</td>
                    <td className="num">{num(v.recall, 3)}</td>
                    <td className="num">{num(v.f1, 3)}</td>
                    <td className="num">{v.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <h3>Confusion matrix</h3>
        <ConfusionMatrix labels={sm.confusion_matrix.labels} matrix={sm.confusion_matrix.matrix} />
      </section>

      {sm.baselines && (
        <section className="panel" aria-labelledby="base-ev" data-testid="baseline-evidence">
          <h2 id="base-ev">Against classical baselines</h2>
          <p>
            Does the deep network beat a simple model? Two scikit-learn models use hand-made features from the image alone (shape, texture
            and intensity; no tumour mask), were tuned by cross-validation on the training pool, and were read once on the same test slices.
            The gaps are paired: both models on the same slices, with a patient-level bootstrap.
          </p>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col" className="num">Accuracy</th>
                  <th scope="col" className="num">Macro AUROC</th>
                  <th scope="col" className="num">Gap vs deployed</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Deployed model</th>
                  <td className="num">{withCI(sm.overall.accuracy)}</td>
                  <td className="num">{num(sm.overall.auroc_macro.value, 3)}</td>
                  <td className="num">—</td>
                </tr>
                {sm.baselines.rows.map((r) => (
                  <tr key={r.name}>
                    <th scope="row">{r.name}</th>
                    <td className="num">{withCI(r.accuracy)}</td>
                    <td className="num">{num(r.macro_auroc.value, 3)}</td>
                    <td className="num">
                      {points(r.accuracy_gap.value)} points
                      {r.accuracy_gap.ci_low != null && r.accuracy_gap.ci_high != null &&
                        ` (${points(r.accuracy_gap.ci_low)} to ${points(r.accuracy_gap.ci_high)})`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {sm.baselines.rows.every((r) => (r.accuracy_gap.ci_low ?? -1) <= 0 && (r.accuracy_gap.ci_high ?? 1) >= 0) && (
            <p className="small">
              <strong>This test set cannot show that the deep model is better:</strong> with {sm.test_set.patients} test patients, every
              gap&rsquo;s 95% CI includes zero.
            </p>
          )}
          <p className="small muted">Features: {sm.baselines.features}. Selection: {sm.baselines.selection}.</p>
        </section>
      )}

      {sm.external && <ExternalEvidence x={sm.external} />}

      <div className="two-col">
        {sm.leakage && (
          <section className="panel" aria-labelledby="leak-ev">
            <h2 id="leak-ev">Patient leakage check</h2>
            <p className="small">Share of test patients who also appear in training.</p>
            <HBar label="Patient-level split (used)" value={sm.leakage.patient_split_leakage_pct} tone="accent" />
            <HBar label="Naive slice-level split (not used)" value={sm.leakage.naive_split_leakage_pct} tone="danger" />
            <p className="small muted">A naive split would test the model on patients it had already seen, inflating every metric.</p>
          </section>
        )}

        <section className="panel" aria-labelledby="sel-ev" data-testid="uncertainty-evidence">
          <h2 id="sel-ev">Uncertainty and abstention</h2>
          <p className="small">Thresholds fitted on {sm.uncertainty.fitted_on}, then measured once on the test set.</p>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">On the test set</th>
                  <th scope="col" className="num">Target</th>
                  <th scope="col" className="num">Measured (95% CI)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Conformal set contains the true class</th>
                  <td className="num">{pct(sm.uncertainty.conformal_target_coverage, 0)}</td>
                  <td className="num">{withCI(sm.uncertainty.conformal_coverage)}</td>
                </tr>
                <tr>
                  <th scope="row">Accuracy on answered slices</th>
                  <td className="num">{pct(sm.uncertainty.selective_target_accuracy, 0)}</td>
                  <td className="num">{withCI(sm.uncertainty.selective_accuracy)}</td>
                </tr>
                <tr>
                  <th scope="row">Slices answered (not abstained)</th>
                  <td className="num">—</td>
                  <td className="num">{withCI(sm.uncertainty.selective_coverage)}</td>
                </tr>
                <tr>
                  <th scope="row">Mean conformal set size</th>
                  <td className="num">—</td>
                  <td className="num">{withCI(sm.uncertainty.conformal_mean_set_size, false, 2)}</td>
                </tr>
              </tbody>
            </table>
          </div>
          {(sm.uncertainty.conformal_coverage.value < sm.uncertainty.conformal_target_coverage ||
            sm.uncertainty.selective_accuracy.value < sm.uncertainty.selective_target_accuracy) && (
            <div className="callout callout--abstain">
              <p className="callout__title">Targets not met</p>
              <p>
                On the test set the measured values fall short of the 95% targets. The thresholds were not re-tuned on the test set to
                close the gap: treat an "offered" prediction as roughly 9 in 10 correct, not 19 in 20.
              </p>
            </div>
          )}
        </section>
      </div>

      {sm.ood && (
        <section className="panel" aria-labelledby="ood-ev" data-testid="ood-evidence">
          <h2 id="ood-ev">Out-of-distribution check</h2>
          <Dumbbell rows={sm.ood.proxy_sets.map((r) => ({ name: r.name, n: r.n, before: r.previous_energy_detection_rate, after: r.detection_rate }))} />
          <p className="small">
            {sm.ood.method}. It wrongly rejects {withCI(sm.ood.test_false_rejection)} of genuine test slices. Detection on proxy
            images the model should refuse, compared with the earlier logit-energy check at its own 95th-percentile threshold:
          </p>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Proxy set</th>
                  <th scope="col" className="num">n</th>
                  <th scope="col" className="num">Energy (before)</th>
                  <th scope="col" className="num">Mahalanobis (now)</th>
                  <th scope="col" className="num">AUROC</th>
                </tr>
              </thead>
              <tbody>
                {sm.ood.proxy_sets.map((r) => (
                  <tr key={r.name}>
                    <th scope="row">{r.name.replace(/_/g, ' ')}</th>
                    <td className="num">{r.n}</td>
                    <td className="num">{pct(r.previous_energy_detection_rate, 0)}</td>
                    <td className="num">{pct(r.detection_rate, 0)}</td>
                    <td className="num">{num(r.auroc, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul className="bullets small muted">
            {sm.ood.caveats.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </section>
      )}

      {sm.segmentation_failures && <OutlineFailures f={sm.segmentation_failures} />}

      {sm.on_device && <OnDeviceEvidence d={sm.on_device} />}

      <section className="panel" aria-labelledby="p3d-ev">
        <h2 id="p3d-ev">3D glioma pipeline</h2>
        <Pipeline3d data={e.pipeline_3d} />
      </section>

      <section className="panel" aria-labelledby="lim-ev">
        <h2 id="lim-ev">Limitations</h2>
        <ul className="bullets">
          {e.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </section>

      <section className="panel panel--withdrawn" aria-labelledby="wd-ev">
        <h2 id="wd-ev">Withdrawn models</h2>
        {e.withdrawn.length === 0 ? (
          <p className="muted">None.</p>
        ) : (
          <ul className="withdrawn-list">
            {e.withdrawn.map((w) => (
              <li key={w.model_id}>
                <p>
                  <span className="tag tag--status-withdrawn">withdrawn</span> <span className="mono">{w.model_id}</span>
                </p>
                <p>{w.reason}</p>
                {w.details_path && (
                  <p className="small muted">
                    Details in the repository: <code>{w.details_path}</code>
                  </p>
                )}
              </li>
            ))}
          </ul>
        )}
        <p className="small muted">Numbers from withdrawn models are not shown here and should not be cited.</p>
      </section>
      </div>
    </div>
  );
}

export default function Evidence() {
  useTitle('Evidence');
  const state = useAsync((s) => api.evidence(s), []);
  return (
    <div className="page">
      <header className="page-head">
        <p className="eyebrow">Evaluation report</p>
        <h1>Evidence</h1>
        <p className="lede">Valid evaluation results only, with their caveats. If a number is not here, it has not been measured properly yet.</p>
      </header>
      {state.status === 'loading' && <Loading label="Loading evidence…" />}
      {state.status === 'error' && <ErrorBlock error={state.error} onRetry={state.reload} />}
      {state.status === 'ok' && <EvidenceView e={state.data} />}
    </div>
  );
}
