import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../api/client';
import type { Explorer, ExplorerRecord, SliceAnalysis } from '../api/types';
import { explorerImg } from './LightboxHero';
import { PacsViewer, loadImage, type Overlays, type ViewerLayers } from './PacsViewer';
import { DecisionLine, OodGauge, ProbBars, uncalibrate } from './Readout';

interface Calib {
  temperature: number;
  qhat: Record<string, number> | number;
  ood: number;
  confidence: number;
  size: number;
}

const STEPS = [
  { key: 'input', title: 'The input', overlays: { mask: false, truth: false, heat: false } },
  { key: 'look', title: 'Where the network looks', overlays: { mask: false, truth: false, heat: true } },
  { key: 'outline', title: 'What it outlines', overlays: { mask: true, truth: true, heat: false } },
  { key: 'calibrate', title: 'How sure it should be', overlays: { mask: true, truth: false, heat: false } },
  { key: 'set', title: 'Which answers stay plausible', overlays: { mask: true, truth: false, heat: false } },
  { key: 'ood', title: 'Has it seen anything like this?', overlays: { mask: true, truth: false, heat: false } },
  { key: 'decide', title: 'Answer, or hand it over', overlays: { mask: true, truth: false, heat: false } },
] as const satisfies readonly { key: string; title: string; overlays: Overlays }[];

function pickCases(ex: Explorer) {
  const clear = ex.records
    .filter((r) => r.accepted && r.correct && r.truth === 'Meningioma')
    .sort((a, b) => b.dice - a.dice)[0];
  const hard = ex.records.filter((r) => !r.accepted && r.conformal_set.length > 1 && !r.is_ood).sort((a, b) => b.dice - a.dice)[0];
  return { clear, hard };
}

export function DecisionStory({ explorer, calib }: { explorer: Explorer; calib: Calib }) {
  const cases = useMemo(() => pickCases(explorer), [explorer]);
  const [which, setWhich] = useState<'clear' | 'hard'>('clear');
  const record: ExplorerRecord | undefined = cases[which] ?? cases.clear;
  const [step, setStep] = useState(0);
  const [data, setData] = useState<{ id: number; layers: ViewerLayers; a: SliceAnalysis } | null>(null);
  const stepRefs = useRef<(HTMLElement | null)[]>([]);

  useEffect(() => {
    if (!record) return;
    let cancelled = false;
    (async () => {
      const [image, truth, a] = await Promise.all([
        loadImage(explorerImg(explorer, record.id, 'image')),
        loadImage(explorerImg(explorer, record.id, 'mask')).catch(() => null),
        api.analyzeExplorerSlice(record.id),
      ]);
      const [mask, cam] = await Promise.all([loadImage(a.images.mask_png), loadImage(a.images.cam_png)]);
      if (!cancelled) setData({ id: record.id, layers: { image, truth, mask, cam }, a });
    })().catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [record, explorer]);

  useEffect(() => {
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setStep(Number((e.target as HTMLElement).dataset.step));
      },
      // On narrow screens the scan is pinned over the upper half, so the step is read just below it.
      { rootMargin: window.matchMedia?.('(max-width: 1080px)').matches ? '-66% 0px -24% 0px' : '-45% 0px -45% 0px' },
    );
    stepRefs.current.forEach((el) => el && io.observe(el));
    return () => io.disconnect();
  }, []);

  const a = data?.id === record?.id ? data?.a : undefined;
  const s = STEPS[step]!;
  const probs = a?.prediction.probabilities ?? {};
  const raw = a ? uncalibrate(probs, calib.temperature) : {};
  const top = a ? Math.max(...Object.values(probs)) : 0;

  const panel = (() => {
    if (!a || !record) return <p className="small muted">Running the model…</p>;
    switch (s.key) {
      case 'input':
        return (
          <p className="story__fact">
            <span className="num">{record.native_size[0]}×{record.native_size[1]}</span> px source, min-max normalised and area-resampled to a{' '}
            <span className="num">{calib.size}×{calib.size}</span> grid.
          </p>
        );
      case 'look':
        return <p className="story__fact">Grad-CAM on the last encoder block: the regions that pushed the top class up.</p>;
      case 'outline':
        return (
          <p className="story__fact">
            <span className="legend-dot legend-dot--model" /> model mask vs <span className="legend-dot legend-dot--truth" /> expert outline · Dice{' '}
            <b className="num">{record.dice.toFixed(2)}</b>
          </p>
        );
      case 'calibrate':
        return (
          <div className="story__compare">
            <div>
              <span className="story__label">raw softmax</span>
              <ProbBars probs={raw} classes={explorer.classes} compact />
            </div>
            <div>
              <span className="story__label">after temperature T = {calib.temperature.toFixed(2)}</span>
              <ProbBars probs={probs} classes={explorer.classes} compact />
            </div>
          </div>
        );
      case 'set':
        return (
          <>
            <ProbBars probs={probs} classes={explorer.classes} qhat={calib.qhat} conformalSet={a.prediction.conformal_set} compact />
            <p className="story__fact small">
              Ticks mark each class’s conformal threshold. Set: <b>{'{'}{a.prediction.conformal_set.join(', ')}{'}'}</b>
            </p>
          </>
        );
      case 'ood':
        return <OodGauge score={a.decision.ood.score} threshold={a.decision.ood.threshold} />;
      default:
        return (
          <>
            <DecisionLine accepted={a.decision.accepted} label={a.prediction.label} reasons={a.decision.reasons} />
            <ul className="story__checks small">
              <li className={a.prediction.conformal_set.length === 1 ? 'ok' : 'no'}>one class in the set</li>
              <li className={top >= calib.confidence ? 'ok' : 'no'}>confidence ≥ {calib.confidence.toFixed(2)}</li>
              <li className={!a.decision.ood.is_ood ? 'ok' : 'no'}>familiar input</li>
            </ul>
          </>
        );
    }
  })();

  return (
    <div className="story">
      <div className="story__sticky">
        <div className="story__switch" role="radiogroup" aria-label="Example">
          {(['clear', 'hard'] as const).map((w) => (
            <button key={w} type="button" role="radio" aria-checked={which === w} onClick={() => setWhich(w)} disabled={!cases[w]}>
              {w === 'clear' ? 'A clear case' : 'A hard case'}
            </button>
          ))}
        </div>
        <PacsViewer
          layers={data && data.id === record?.id ? data.layers : null}
          overlays={s.overlays}
          sweepKey={`${record?.id}-${step}`}
          label={`Step ${step + 1}: ${s.title}. Test slice ${record?.id}, expert label ${record?.truth}.`}
          hud={{
            tl: (
              <>
                STEP {step + 1}/{STEPS.length}
                <br />
                {s.title.toUpperCase()}
              </>
            ),
            tr: <>TRUTH {record?.truth.toUpperCase()}</>,
          }}
        />
        <div className="story__panel" aria-live="polite">
          {panel}
        </div>
      </div>
      <ol className="story__steps">
        {STEPS.map((st, i) => (
          <li key={st.key} ref={(el) => void (stepRefs.current[i] = el)} data-step={i} className={i === step ? 'is-active' : ''}>
            <span className="story__n num">{String(i + 1).padStart(2, '0')}</span>
            <h3>{st.title}</h3>
            <p>{STEP_TEXT[st.key](calib)}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}

const STEP_TEXT: Record<(typeof STEPS)[number]['key'], (c: Calib) => string> = {
  input: () =>
    'PNG, JPEG, DICOM, NIfTI or MAT. Intensities are stretched to [0, 1], the slice is resampled to the model grid, and pixel spacing is read from DICOM tags when present.',
  look: () =>
    'One ResNet-34 encoder feeds two heads. Grad-CAM, computed in NumPy from the exported activations, shows which regions drove the classification.',
  outline: () =>
    'An attention-gated U-Net decoder draws the tumour. Area, diameters and a slab volume estimate are measured from this mask.',
  calibrate: (c) =>
    `Neural networks are usually over- or under-confident. A single temperature, T = ${c.temperature.toFixed(2)}, fitted on patients held out from training, rescales the scores so a stated 90% behaves like 90%.`,
  set: () =>
    'Split conformal prediction keeps every class whose score clears its threshold, plus the top answer. There is one threshold per tumour type, so the 95% coverage target is aimed at each class, not just the average. It holds only if new patients resemble the calibration patients; on the test patients it falls a little short (see Evidence).',
  ood: (c) =>
    `The 512-d feature vector is compared to the training data with a Mahalanobis distance. Above ${c.ood.toFixed(0)}, the input is treated as unfamiliar: a photo, another modality, noise.`,
  decide: (c) =>
    `It answers only if one class remains, confidence clears ${c.confidence.toFixed(2)}, and the input looks familiar. Anything else goes to a person, with the reason attached.`,
};
