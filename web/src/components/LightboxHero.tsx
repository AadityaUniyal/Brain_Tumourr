import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router';
import { api, API_BASE } from '../api/client';
import type { Explorer, ExplorerRecord, SliceAnalysis } from '../api/types';
import { classColor } from '../lib/classes';
import { PacsViewer, loadImage, type OverlayKey, type Overlays, type ViewerLayers } from './PacsViewer';
import { DecisionLine, OodGauge, ProbBars } from './Readout';

export const explorerImg = (ex: Explorer, id: number, kind: 'image' | 'mask') =>
  `${API_BASE}/explorer/${id}/${kind}.png?v=${ex.model.sha256.slice(0, 8)}`;

type Outcome = 'correct' | 'abstained' | 'wrong';
const outcomeOf = (r: ExplorerRecord): Outcome => (!r.accepted ? 'abstained' : r.correct ? 'correct' : 'wrong');

/** Two clean answers per class, one honest abstention and one confident mistake, interleaved. */
export function curate(ex: Explorer): ExplorerRecord[] {
  const picks: ExplorerRecord[] = [];
  for (const c of ex.classes) {
    picks.push(
      ...ex.records
        .filter((r) => r.truth === c && r.accepted && r.correct)
        .sort((a, b) => b.dice + b.confidence - (a.dice + a.confidence))
        .slice(0, 2),
    );
  }
  const abstain = ex.records.filter((r) => !r.accepted && !r.is_ood && r.conformal_set.length > 1).sort((a, b) => b.dice - a.dice)[0];
  const wrong = ex.records.filter((r) => r.accepted && !r.correct).sort((a, b) => b.confidence - a.confidence)[0];
  const out = [picks[0], picks[2], abstain, picks[4], picks[1], wrong, picks[3], picks[5]];
  return out.filter((r): r is ExplorerRecord => !!r);
}

interface Loaded {
  layers: ViewerLayers;
  analysis: SliceAnalysis | null;
  ms: number | null;
}

export function LightboxHero({ explorer, temperature }: { explorer: Explorer | null; temperature?: number }) {
  const records = useMemo(() => (explorer ? curate(explorer) : []), [explorer]);
  const [index, setIndex] = useState(0);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [busy, setBusy] = useState(false);
  const [overlays, setOverlays] = useState<Overlays>({ mask: true, truth: false, heat: false });
  const cache = useRef(new Map<number, Loaded>());
  const record = records[index];

  useEffect(() => {
    if (!record || !explorer) return;
    let cancelled = false;
    const hit = cache.current.get(record.id);
    if (hit?.analysis) {
      setLoaded(hit);
      return;
    }
    setBusy(true);
    (async () => {
      const [image, truth] = await Promise.all([
        loadImage(explorerImg(explorer, record.id, 'image')),
        loadImage(explorerImg(explorer, record.id, 'mask')).catch(() => null),
      ]);
      if (cancelled) return;
      const first: Loaded = { layers: { image, truth }, analysis: null, ms: null };
      setLoaded(first);
      const t0 = performance.now();
      try {
        const analysis = await api.analyzeExplorerSlice(record.id);
        const ms = Math.round(performance.now() - t0);
        const [mask, cam] = await Promise.all([loadImage(analysis.images.mask_png), loadImage(analysis.images.cam_png)]);
        const full: Loaded = { layers: { image, truth, mask, cam }, analysis, ms };
        cache.current.set(record.id, full);
        if (!cancelled) setLoaded(full);
      } catch {
        cache.current.set(record.id, first);
      } finally {
        if (!cancelled) setBusy(false);
      }
    })().catch(() => setBusy(false));
    return () => {
      cancelled = true;
    };
  }, [record, explorer]);

  const step = useCallback((d: number) => setIndex((i) => (records.length ? (i + d + records.length) % records.length : 0)), [records.length]);
  const toggle = useCallback((k: OverlayKey) => setOverlays((o) => ({ ...o, [k]: !o[k] })), []);

  const a = loaded?.analysis;
  const qhat = explorer?.thresholds.conformal_q_hat;
  const label = record
    ? `Held-out test slice ${record.id} (patient ${record.patient}), expert label ${record.truth}.` +
      (a ? ` Model: ${a.decision.accepted ? `answers ${a.prediction.label}` : 'abstains'}.` : '')
    : 'Loading a held-out test slice';

  return (
    <section className="lightbox" aria-labelledby="hero-title">
      <div className="lightbox__copy">
        <p className="kicker">
          <span className="kicker__dot" aria-hidden="true" /> Live viewer · held-out test slices
        </p>
        <h2 id="hero-title" className="lightbox__title">
          Eight real cases, <em>including its mistakes.</em>
        </h2>
        <p className="lightbox__lede">
          Each one is re-run through the deployed model when you open it: clean answers, an honest abstention and a confident error. Drag the
          image to change window and level; toggle the model mask, the expert outline and Grad-CAM.
        </p>

        <div className="readout" aria-live="polite">
          <div className="readout__row">
            <span className="readout__k">Expert label</span>
            <span className="readout__v">
              {record ? (
                <>
                  <i className="swatch" style={{ background: classColor(record.truth) }} aria-hidden="true" />
                  {record.truth}
                </>
              ) : (
                '—'
              )}
            </span>
          </div>
          {a ? (
            <>
              <DecisionLine accepted={a.decision.accepted} label={a.prediction.label} reasons={a.decision.reasons} />
              <ProbBars probs={a.prediction.probabilities} classes={explorer?.classes ?? []} qhat={qhat} conformalSet={a.prediction.conformal_set} compact />
              <OodGauge score={a.decision.ood.score} threshold={a.decision.ood.threshold} />
              <div className="readout__meta small">
                <span>
                  Dice vs expert <b className="num">{record?.dice.toFixed(2)}</b>
                </span>
                {loaded?.ms != null && (
                  <span>
                    Live round trip <b className="num">{loaded.ms} ms</b>
                  </span>
                )}
                {temperature && (
                  <span>
                    T <b className="num">{temperature.toFixed(2)}</b>
                  </span>
                )}
              </div>
            </>
          ) : (
            <div className="readout__wait small muted">{busy ? 'Running the model on this slice…' : 'Waiting for the model…'}</div>
          )}
        </div>

        <div className="lightbox__ctas">
          <Link to="/slice" className="btn btn--primary btn--large">
            Analyse your own slice <span className="arrow" aria-hidden="true">→</span>
          </Link>
          <Link to="/explorer" className="btn btn--ghost btn--large">
            All {explorer?.summary.n ?? 474} test slices
          </Link>
        </div>
      </div>

      <div className="lightbox__stage">
        <PacsViewer
          layers={loaded?.layers ?? null}
          overlays={overlays}
          sweepKey={a ? `${record?.id}-a` : record?.id}
          label={label}
          loading={busy}
          onStep={step}
          onToggle={toggle}
          hud={{
            tl: (
              <>
                SULCUS · T1-CE AXIAL
                <br />
                TEST #{record?.id ?? '···'} · {record?.patient ?? '···'}
              </>
            ),
            tr: a ? (
              a.decision.accepted ? (
                <>
                  PRED <b>{a.prediction.label.toUpperCase()}</b>
                  <br />p {(a.prediction.probabilities[a.prediction.label]! * 100).toFixed(1)}%
                </>
              ) : (
                <>
                  <span className="warn">ABSTAIN</span>
                  <br />
                  {'{'}
                  {a.prediction.conformal_set.join(', ')}
                  {'}'}
                </>
              )
            ) : (
              'RUNNING…'
            ),
            bl: <>{explorer ? `${a?.images.size[0] ?? ''}${a ? ' PX GRID' : ''}` : ''}</>,
            br: (
              <>
                ONNX · CPU
                <br />
                {loaded?.ms != null ? `${loaded.ms} MS` : 'LIVE'}
              </>
            ),
          }}
        />
        <div className="lightbox__tools" role="toolbar" aria-label="Overlays">
          {(
            [
              ['mask', 'Model mask', 'M'],
              ['truth', 'Expert outline', 'E'],
              ['heat', 'Grad-CAM', 'H'],
            ] as const
          ).map(([k, name, key]) => (
            <button key={k} type="button" className={`chip chip--${k}`} aria-pressed={overlays[k]} onClick={() => toggle(k)}>
              <i aria-hidden="true" />
              {name}
              <kbd>{key}</kbd>
            </button>
          ))}
          <span className="lightbox__hint small">Drag the image to change window / level</span>
        </div>
        {explorer && records.length > 0 && (
          <ol className="filmstrip" aria-label="Example slices">
            {records.map((r, i) => {
              const o = outcomeOf(r);
              return (
                <li key={r.id}>
                  <button
                    type="button"
                    aria-current={i === index ? 'true' : undefined}
                    aria-label={`Slice ${r.id}: ${r.truth}, ${o === 'correct' ? 'answered correctly' : o === 'abstained' ? 'abstained' : 'answered wrongly'}`}
                    onClick={() => setIndex(i)}
                    className={`filmstrip__item filmstrip__item--${o}`}
                  >
                    <img src={explorerImg(explorer, r.id, 'image')} alt="" loading="lazy" width={64} height={64} />
                    <span className="filmstrip__tag">{o === 'correct' ? r.truth.slice(0, 4) : o === 'abstained' ? 'ABSTAIN' : 'WRONG'}</span>
                  </button>
                </li>
              );
            })}
          </ol>
        )}
      </div>
    </section>
  );
}
