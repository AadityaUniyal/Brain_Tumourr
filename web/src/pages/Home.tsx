import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { Link, useNavigate } from 'react-router';
import { api } from '../api/client';
import type { Evidence, Explorer, MetricCI } from '../api/types';
import { ContactSheet } from '../components/ContactSheet';
import { DecisionStory } from '../components/DecisionStory';
import { LightboxHero, curate } from '../components/LightboxHero';
import { PrivateByDesign } from '../components/PrivateByDesign';
import { ProductTour } from '../components/ProductTour';
import { ScanSequence, type SequenceSource } from '../components/ScanSequence';
import { CountUp } from '../components/CountUp';
import { errorMessage } from '../api/client';
import { isScanFile, parkFile, useDropTarget } from '../lib/liveDrop';
import { analyseOnDevice, canRunOnDevice, engineSupported, useEngine } from '../engine/client';
import { historyEnabled, preferredWhere, saveAnalysis } from '../lib/workspace';
import { Progress } from '../components/Progress';
import { pct } from '../lib/format';
import { useAsync } from '../lib/useAsync';
import { useMeta } from '../lib/MetaContext';
import { useReveal } from '../lib/useReveal';
import { useTitle } from '../lib/useTitle';
import type { ModelStatus } from '../api/types';

const STATUS_TEXT: Record<ModelStatus, string> = { active: 'active', not_trained: 'not trained yet', withdrawn: 'withdrawn' };

function Reveal({ children, className = '', as: Tag = 'div' }: { children: ReactNode; className?: string; as?: 'div' | 'header' }) {
  const ref = useReveal<HTMLDivElement>();
  return (
    <Tag ref={ref} className={`reveal ${className}`}>
      {children}
    </Tag>
  );
}

function SectionHead({ index, kicker, title, children }: { index: string; kicker: string; title: ReactNode; children?: ReactNode }) {
  return (
    <Reveal as="header" className="shead">
      <span className="shead__index num">{index}</span>
      <span className="shead__kicker">{kicker}</span>
      <h2>{title}</h2>
      {children && <div className="shead__body">{children}</div>}
    </Reveal>
  );
}

/** A headline figure set large, with its 95% interval drawn under it. */
function Figure({ label, m, target, digits = 1, note }: { label: string; m: MetricCI | null | undefined; target?: number; digits?: number; note?: ReactNode }) {
  if (!m) return null;
  const lo = Math.min(m.ci_low ?? m.value, target ?? 1, 0.6);
  const x = (v: number) => `${(((v - lo) / (1 - lo)) * 100).toFixed(2)}%`;
  return (
    <div className="fig">
      <span className="fig__label">{label}</span>
      <span className="fig__value">
        <CountUp value={m.value * 100} digits={digits} suffix="%" />
      </span>
      <span className="fig__ci" aria-hidden="true">
        {m.ci_low != null && m.ci_high != null && <span className="fig__band" style={{ left: x(m.ci_low), width: `calc(${x(m.ci_high)} - ${x(m.ci_low)})` }} />}
        <span className="fig__dot" style={{ left: x(m.value) }} />
        {target != null && <span className="fig__target" style={{ left: x(target) }} title={`target ${pct(target, 0)}`} />}
      </span>
      <span className="fig__note small">
        {m.ci_low != null && m.ci_high != null ? <>95% CI {pct(m.ci_low, digits)}–{pct(m.ci_high, digits)}</> : null}
        {note ? <> · {note}</> : null}
      </span>
    </div>
  );
}

function Results({ e, ex }: { e: Evidence; ex: Explorer | null }) {
  const sm = e.slice_model;
  const u = sm.uncertainty;
  const men = u.per_class_coverage?.Meningioma ?? (ex ? { value: ex.analysis.per_class.Meningioma?.conformal_coverage ?? 0, ci_low: null, ci_high: null } : null);
  return (
    <div className="figs">
      <Figure label="Accuracy, every test slice" m={sm.overall.accuracy} />
      <Figure label="Accuracy when it answers" m={u.selective_accuracy} target={u.selective_target_accuracy} note={<>answers {pct(u.selective_coverage.value, 0)}</>} />
      <Figure label="Set contains the truth" m={u.conformal_coverage} target={u.conformal_target_coverage} note={<>mean size {u.conformal_mean_set_size.value.toFixed(2)}</>} />
      <Figure label="Meningioma set coverage" m={men} target={u.conformal_target_coverage} note="hardest class" />
    </div>
  );
}

const SPEC: [string, ReactNode][] = [
  ['Data', 'Figshare brain tumour MRI (Cheng et al.), 3,064 T1-CE slices, 233 patients, patient-level 5-fold split + held-out test'],
  ['Model', 'ResNet-34 encoder · classification head · attention-gated U-Net decoder'],
  ['Uncertainty', 'Temperature scaling · class-conditional split conformal · Mahalanobis OOD · selective answering'],
  ['Statistics', 'Patient-level bootstrap, 2,000 replicates, 95% percentile intervals'],
  ['Serving', 'ONNX Runtime + NumPy, no PyTorch at serve time; logits and Grad-CAM parity-checked against PyTorch'],
  ['Pipeline', 'DVC stages from raw data to serving bundle; CI regression gates on leakage, accuracy, calibration, coverage, OOD'],
  ['Cloud', 'Azure Container Apps (scale to zero) · GHCR image built and smoke-tested by GitHub Actions · Azure Table audit log'],
];

export default function Home() {
  useTitle('');
  const meta = useMeta();
  const evidence = useAsync((s) => api.evidence(s), []);
  const explorer = useAsync((s) => api.explorer(s), []);
  const ev = evidence.status === 'ok' ? evidence.data : null;
  const ex = explorer.status === 'ok' ? explorer.data : null;
  const cal = ev?.slice_model.uncertainty.calibration;
  const leak = ev?.slice_model.leakage;
  const history = ev?.slice_model.history;
  const errors = ex ? ex.records.filter((r) => !r.correct) : [];
  const caught = errors.filter((r) => !r.accepted).length;

  // The landing sequence runs on one real held-out slice, or on a scan the visitor drops on the page.
  const [seq, setSeq] = useState<SequenceSource | null>(null);
  const [seqBusy, setSeqBusy] = useState(false);
  const [seqErr, setSeqErr] = useState<string | null>(null);
  const own = useRef(false);
  useEffect(() => {
    if (!ex || own.current) return;
    const r = curate(ex)[0];
    if (!r) return;
    let off = false;
    api
      .runExplorerSlice(r.id)
      .then(({ analysis, ms }) => {
        if (!off && !own.current) setSeq({ analysis, tag: `TEST #${r.id} · ${r.patient}`, truth: r.truth, ms });
      })
      .catch(() => undefined);
    return () => {
      off = true;
    };
  }, [ex]);

  const navigate = useNavigate();
  const engine = useEngine();
  const runOwn = useCallback(
    async (f: File) => {
      if (!isScanFile(f)) {
        setSeqErr('That file type is not supported: use PNG, JPG, DICOM, NIfTI or MAT.');
        return;
      }
      // The landing page only ever analyses a scan here, in this browser. Anything else (DICOM, NIfTI, MAT, a browser
      // that cannot run the model, or a visitor who chose the server) goes to Slice analysis, which shows where it runs
      // and asks before uploading.
      if (preferredWhere() !== 'device' || !engineSupported() || !canRunOnDevice(f)) {
        parkFile(f);
        navigate('/slice', { viewTransition: true });
        return;
      }
      own.current = true;
      setSeqBusy(true);
      setSeqErr(null);
      window.scrollTo({ top: 0, behavior: 'smooth' });
      try {
        const out = await analyseOnDevice(f, { pixelSpacingMm: 0.8 });
        const ms = Math.round(out.timings.decodeMs + out.timings.inferMs + out.timings.postMs);
        setSeq({ analysis: out.result, tag: f.name.length > 28 ? `${f.name.slice(0, 25)}…` : f.name, truth: null, ms, where: 'device' });
        if (historyEnabled()) void saveAnalysis({ name: f.name, where: 'device', ms, result: out.result }).catch(() => undefined);
      } catch (e) {
        setSeqErr(errorMessage(e));
      } finally {
        setSeqBusy(false);
      }
    },
    [navigate],
  );
  useDropTarget((f) => void runOwn(f));

  return (
    <div className="home">
      <ScanSequence
        source={seq}
        temperature={cal?.temperature}
        confidence={cal?.confidence_threshold}
        onFile={(f) => void runOwn(f)}
        busy={seqBusy}
        busyLabel={
          engine.status === 'loading'
            ? engine.total
              ? `DOWNLOADING THE MODEL · ${Math.round((engine.loaded / engine.total) * 100)}%`
              : 'DOWNLOADING THE MODEL…'
            : 'RUNNING ON THIS DEVICE…'
        }
        error={seqErr}
      />

      {ev && (
        <div className="ticker" aria-label="Model at a glance">
          <div className="ticker__track">
            {[0, 1].map((k) => (
              <div key={k} className="ticker__set" aria-hidden={k === 1 ? 'true' : undefined}>
                <span>{ex?.model.model_id ?? 'neurovision'}</span>
                <span>sha {ex?.model.sha256.slice(0, 10)}</span>
                <span>
                  test accuracy <b>{pct(ev.slice_model.overall.accuracy.value)}</b>
                </span>
                <span>
                  {ev.slice_model.test_set.slices} slices · {ev.slice_model.test_set.patients} unseen patients
                </span>
                <span>
                  set coverage <b>{pct(ev.slice_model.uncertainty.conformal_coverage.value)}</b>
                </span>
                <span>Dice {ev.slice_model.segmentation.dice.value.toFixed(2)}</span>
                <span>served from Azure · Southeast Asia</span>
                <span>ONNX Runtime · CPU</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="sect--live">
        <LightboxHero explorer={ex} temperature={cal?.temperature} />
      </div>

      <section className="sect sect--private" aria-labelledby="private-title">
        <div className="container">
          <SectionHead index="01" kicker="Private by design" title={<span id="private-title">Your scan never leaves your device.</span>}>
            <p>
              The same model that runs on the server also runs inside your browser. Nobody has to trust a promise not to keep your image,
              because it is never sent.
            </p>
          </SectionHead>
          <Reveal>
            <PrivateByDesign d={ev?.slice_model.on_device} />
          </Reveal>
        </div>
      </section>

      <section className="sect sect--rule" aria-labelledby="tour-title">
        <div className="container">
          <SectionHead index="02" kicker="Walkthrough" title={<span id="tour-title">The whole app in under a minute.</span>}>
            <p>
              A scan dropped on this page, the workbench, a refusal, the history kept in your browser and the printable report. Recorded from this
              site; nothing in it is mocked.
            </p>
          </SectionHead>
          <Reveal>
            <ProductTour />
          </Reveal>
        </div>
      </section>

      <section className="sect" aria-labelledby="results-title">
        <div className="container">
          <SectionHead index="03" kicker="Results" title={<span id="results-title">Measured once, on patients it never saw.</span>}>
            <p>
              {ev ? ev.slice_model.test_set.slices : 474} slices from {ev ? ev.slice_model.test_set.patients : 35} held-out patients. Every threshold was
              fitted on patients held out from training, never on the test split, which was read once. Intervals resample patients, not slices.
            </p>
          </SectionHead>
          {ev ? <Results e={ev} ex={ex} /> : <div className="skeleton" style={{ height: 180 }} />}
          {history && history.length > 1 && (
            <Reveal className="progress-wrap">
              <h3 className="sub">What retraining and recalibration changed</h3>
              <Progress history={history} />
            </Reveal>
          )}
          <p className="sect__more">
            <Link to="/evidence">Full evidence: per-class metrics, calibration, OOD tests →</Link>
          </p>
        </div>
      </section>

      <section className="sect sect--dark" aria-labelledby="story-title">
        <div className="container">
          <SectionHead index="04" kicker="Method" title={<span id="story-title">Anatomy of a decision.</span>}>
            <p>Seven steps from pixels to an answer. Scroll through them on a real held-out slice; four are about uncertainty.</p>
          </SectionHead>
          {ex && cal ? (
            <DecisionStory
              explorer={ex}
              calib={{
                temperature: cal.temperature,
                qhat: cal.conformal_q_hat_per_class ?? cal.conformal_q_hat,
                ood: cal.ood_threshold,
                confidence: cal.confidence_threshold,
                size: ex.grid?.[0] ?? 128,
              }}
            />
          ) : (
            <div className="skeleton" style={{ height: 420 }} />
          )}
        </div>
      </section>

      <section className="sect" aria-labelledby="sheet-title">
        <div className="container">
          <SectionHead index="05" kicker="Every answer" title={<span id="sheet-title">All {ex?.summary.n ?? 474} test slices, nothing hidden.</span>}>
            {ex && (
              <p>
                Amber frames are abstentions, red frames are confident mistakes. The top class is wrong on {errors.length} slices; abstaining catches{' '}
                {caught} of them and {errors.length - caught} still go out as wrong answers. Hover to look closer, click to open the slice.
              </p>
            )}
          </SectionHead>
          {ex ? <ContactSheet explorer={ex} /> : explorer.status === 'error' ? <p className="muted">The test-set explorer is unavailable.</p> : <div className="skeleton" style={{ height: 420 }} />}
        </div>
      </section>

      <section className="sect sect--rule" aria-labelledby="honesty-title">
        <div className="container honesty">
          <SectionHead index="06" kicker="Integrity" title={<span id="honesty-title">What this project stopped claiming.</span>} />
          <div className="honesty__grid">
            {leak && (
              <Reveal className="honesty__item">
                <span className="honesty__num num">
                  {leak.naive_split_leakage_pct.toFixed(0)}
                  <small>%</small>
                </span>
                <p>
                  of test patients also appear in training under a naive slice-level split, which is how many published results on this dataset are
                  produced. Here the split is by patient: <b>{leak.patient_split_leakage_pct.toFixed(1)}%</b> leakage, enforced by a CI gate.
                </p>
              </Reveal>
            )}
            <Reveal className="honesty__item">
              <span className="honesty__num">
                <s>IDH</s>
              </span>
              <p>
                An earlier “virtual biopsy” model reported IDH, 1p/19q and survival on TCGA patients. Its imaging features came from different patients
                than its labels, so it is withdrawn and its numbers are not shown. <Link to="/evidence#wd-ev">Details →</Link>
              </p>
            </Reveal>
            <Reveal className="honesty__item">
              <span className="honesty__num">
                1<small>×</small>
              </span>
              <p>
                One public dataset to learn from. On scans from other sources accuracy falls from 91% to 63%, and it declines most of them. One
                slice at a time, three classes only: a normal scan is forced into a tumour class unless the OOD check flags it. It is a research
                prototype, not a device.
              </p>
            </Reveal>
          </div>
        </div>
      </section>

      <section className="sect sect--rule" aria-labelledby="spec-title">
        <div className="container">
          <SectionHead index="07" kicker="Engineering" title={<span id="spec-title">Spec sheet.</span>} />
          <dl className="spec">
            {SPEC.map(([k, v]) => (
              <div key={k} className="spec__row">
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
            <div className="spec__row">
              <dt>Models</dt>
              <dd>
                {meta.status === 'ok' ? (
                  <ul className="spec__models">
                    {meta.data.models.map((m) => (
                      <li key={m.model_id}>
                        <span className="mono">{m.model_id}</span> <span className={`tag tag--status-${m.status}`}>{STATUS_TEXT[m.status]}</span>
                      </li>
                    ))}
                    {meta.data.withdrawn.map((w) => (
                      <li key={w.model_id}>
                        <span className="mono">{w.model_id}</span> <span className="tag tag--status-withdrawn">withdrawn</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <span className="muted">{meta.status === 'error' ? 'Model status is unavailable.' : 'Loading…'}</span>
                )}
              </dd>
            </div>
          </dl>
        </div>
      </section>

      <section className="finale">
        <div className="container">
          <h2>
            Bring a slice. Get an answer, <em>or the reason there isn’t one.</em>
          </h2>
          <div className="lightbox__ctas">
            <Link to="/slice" className="btn btn--primary btn--large">
              Open slice analysis <span className="arrow" aria-hidden="true">→</span>
            </Link>
            <Link to="/evidence" className="btn btn--ghost btn--large">
              Read the evidence
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
