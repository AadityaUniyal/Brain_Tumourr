import type { SliceAnalysis } from '../api/types';
import { classColor } from '../lib/classes';
import { pct, shortHash } from '../lib/format';
import { SliceCanvas } from './SliceCanvas';

export function DecisionBanner({ result }: { result: SliceAnalysis }) {
  const { decision, prediction } = result;
  if (decision.accepted) {
    return (
      <section className="decision decision--accepted" data-decision="accepted" aria-labelledby="decision-title">
        <p className="decision__kicker">Prediction offered</p>
        <h2 id="decision-title" className="decision__label">
          {prediction.label}
        </h2>
        <p className="decision__note">
          The conformal set holds a single class and the input looks in-distribution. This is still a research model estimate,
          not a diagnosis.
        </p>
        <div className="decision__conf">
          <strong>{pct(prediction.probabilities[prediction.label] ?? 0)}</strong>
          <span>calibrated confidence</span>
        </div>
      </section>
    );
  }
  return (
    <section className="decision decision--abstained" data-decision="abstained" aria-labelledby="decision-title" role="status">
      <p className="decision__kicker">
        <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16">
          <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <path d="M8 4.5v4.2M8 10.8v.7" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
        </svg>
        Abstained
      </p>
      <h2 id="decision-title" className="decision__label">
        No prediction offered
      </h2>
      {decision.reasons.length > 0 && (
        <>
          <p className="decision__note">The model declined because:</p>
          <ul className="decision__reasons">
            {decision.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </>
      )}
      <p className="decision__note small">
        Highest-scoring class (not endorsed): <strong>{prediction.label}</strong>. Treat the scores below as uninformative.
      </p>
      <div className="decision__conf">
        <strong>{prediction.conformal_set.length}</strong>
        <span>plausible {prediction.conformal_set.length === 1 ? 'class' : 'classes'}</span>
      </div>
    </section>
  );
}

export function ProbabilityBars({ prediction }: { prediction: SliceAnalysis['prediction'] }) {
  const entries = Object.entries(prediction.probabilities).sort((a, b) => b[1] - a[1]);
  const inSet = new Set(prediction.conformal_set);
  return (
    <div className="panel">
      <h3>Class probabilities</h3>
      <ul className="prob-list">
        {entries.map(([label, p]) => (
          <li key={label} className={inSet.has(label) ? 'prob prob--in-set' : 'prob'}>
            <div className="prob__head">
              <span className="prob__name">
                <span className="class-dot" style={{ background: classColor(label) }} aria-hidden="true" />
                {label}
                {inSet.has(label) && <span className="tag tag--outline">in set</span>}
              </span>
              <span className="num">{pct(p)}</span>
            </div>
            <div className="bar" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)} aria-label={`${label} probability`}>
              <div className="bar__fill" style={{ width: `${Math.max(0.5, p * 100)}%` }} />
            </div>
          </li>
        ))}
      </ul>
      <p className="small">
        <strong>Conformal set</strong> (target coverage {pct(prediction.coverage_target, 0)}):{' '}
        {prediction.conformal_set.length ? `{ ${prediction.conformal_set.join(', ')} }` : 'empty'}
        {prediction.conformal_set.length > 1 && ' — more than one class is plausible.'}
      </p>
    </div>
  );
}

export function OodGauge({ ood }: { ood: SliceAnalysis['decision']['ood'] }) {
  // Distance to the training data: 0 = typical, threshold sits in the middle, anything past 2x threshold is pinned
  // to the right end (out-of-distribution distances can be orders of magnitude larger).
  const max = ood.threshold * 2;
  const x = (v: number) => 8 + (Math.min(Math.max(v, 0), max) / max) * 284;
  const ratio = ood.score / ood.threshold;
  return (
    <div className="panel">
      <h3>Input familiarity (OOD check)</h3>
      <svg viewBox="0 0 300 54" className="gauge" role="img" aria-label={`Distance ${ood.score.toFixed(0)}, threshold ${ood.threshold.toFixed(0)}: ${ood.is_ood ? 'out of distribution' : 'in distribution'}`}>
        <rect x={8} y={20} width={x(ood.threshold) - 8} height={8} className="gauge__ok" rx={2} />
        <rect x={x(ood.threshold)} y={20} width={292 - x(ood.threshold)} height={8} className="gauge__ood" rx={2} />
        <line x1={x(ood.threshold)} x2={x(ood.threshold)} y1={12} y2={36} className="gauge__threshold" />
        <text x={x(ood.threshold)} y={10} textAnchor="middle" className="gauge__text">threshold</text>
        <circle cx={x(ood.score)} cy={24} r={6} className={ood.is_ood ? 'gauge__dot gauge__dot--ood' : 'gauge__dot'} />
        <text x={8} y={50} className="gauge__text">familiar</text>
        <text x={292} y={50} textAnchor="end" className="gauge__text">unfamiliar</text>
      </svg>
      <p className="small">
        Distance to the training slices <span className="num">{ood.score.toFixed(0)}</span> vs threshold{' '}
        <span className="num">{ood.threshold.toFixed(0)}</span>
        {ratio > 2 ? <> ({ratio.toFixed(1)}× the threshold)</> : null}: <strong>{ood.is_ood ? 'out of distribution' : 'in distribution'}</strong>.
        Measured as Mahalanobis distance of the model's internal image features; the threshold rejects about 5% of genuine validation
        slices.
      </p>
    </div>
  );
}

export function SliceResult({ result, truthMaskUrl }: { result: SliceAnalysis; truthMaskUrl?: string }) {
  const m = result.measurements;
  return (
    <div className={`slice-result ${result.decision.accepted ? 'is-accepted' : 'is-abstained'}`}>
      <DecisionBanner result={result} />
      <div className="slice-result__grid">
        <SliceCanvas result={result} truthMaskUrl={truthMaskUrl} />
        <div className="stack">
          <ProbabilityBars prediction={result.prediction} />
          <OodGauge ood={result.decision.ood} />
          <div className="panel">
            <h3>Measurements</h3>
            <dl className="kv">
              <dt>Pixel spacing</dt>
              <dd>
                {m.pixel_spacing_mm} mm {m.spacing_from_dicom ? '(from DICOM header)' : '(entered or default; not verified)'}
              </dd>
              <dt>Mask area</dt>
              <dd>{m.area_mm2.toFixed(1)} mm²</dd>
              {m.volume_estimate_cm3 != null && m.slice_thickness_mm != null && (
                <>
                  <dt>Slab volume (area × {m.slice_thickness_mm} mm)</dt>
                  <dd>{m.volume_estimate_cm3.toFixed(2)} cm³</dd>
                </>
              )}
              {m.rano ? (
                <>
                  <dt>RANO diameters</dt>
                  <dd>
                    {m.rano.major_mm.toFixed(1)} × {m.rano.minor_mm.toFixed(1)} mm
                  </dd>
                  <dt>Bidimensional product</dt>
                  <dd>{m.rano.product_cm2.toFixed(2)} cm²</dd>
                </>
              ) : (
                <>
                  <dt>RANO</dt>
                  <dd>not measured (no lesion in mask)</dd>
                </>
              )}
            </dl>
            <p className="small muted">Mask-based measurements depend on segmentation quality (test Dice 0.53) and on the spacing being correct.</p>
          </div>
          <div className="panel">
            <h3>Model</h3>
            <dl className="kv">
              <dt>Model</dt>
              <dd className="mono">{result.model.model_id}</dd>
              <dt>SHA-256</dt>
              <dd className="mono" title={result.model.sha256}>
                {shortHash(result.model.sha256)}
              </dd>
            </dl>
          </div>
        </div>
      </div>
    </div>
  );
}
