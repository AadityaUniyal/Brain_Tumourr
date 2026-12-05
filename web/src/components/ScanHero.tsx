import { useEffect, useMemo, useRef, useState } from 'react';
import { api, API_BASE } from '../api/client';
import type { Explorer, ExplorerRecord, SliceAnalysis } from '../api/types';
import { pct } from '../lib/format';

const SIZE = 512;
const PERIOD = 6500;

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('image failed to load'));
    img.src = src;
  });
}

/** Tints the predicted mask lime and pre-computes its outline, both on the 128 grid. */
function maskLayers(mask: HTMLImageElement) {
  const n = mask.naturalWidth || 128;
  const c = document.createElement('canvas');
  c.width = c.height = n;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(mask, 0, 0);
  const src = ctx.getImageData(0, 0, n, n);
  const on = (x: number, y: number) => x >= 0 && y >= 0 && x < n && y < n && src.data[(y * n + x) * 4]! > 127;
  const fill = ctx.createImageData(n, n);
  const edge = ctx.createImageData(n, n);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      if (!on(x, y)) continue;
      const i = (y * n + x) * 4;
      fill.data.set([198, 243, 107, 90], i);
      if (!on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1)) edge.data.set([198, 243, 107, 255], i);
    }
  const f = document.createElement('canvas');
  f.width = f.height = n;
  f.getContext('2d')?.putImageData(fill, 0, 0);
  const e = document.createElement('canvas');
  e.width = e.height = n;
  e.getContext('2d')?.putImageData(edge, 0, 0);
  return { fill: f, edge: e };
}

interface Slide {
  record: ExplorerRecord;
  image: HTMLImageElement;
  overlay: { fill: HTMLCanvasElement; edge: HTMLCanvasElement } | null;
  analysis: SliceAnalysis | null;
}

/** Picks a showcase: the cleanest correct answer per class, plus one honest abstention. */
function pickSlides(ex: Explorer): ExplorerRecord[] {
  const out: ExplorerRecord[] = [];
  for (const c of ex.classes) {
    const best = ex.records
      .filter((r) => r.truth === c && r.accepted && r.correct && r.confidence > 0.95)
      .sort((a, b) => b.dice - a.dice)[0];
    if (best) out.push(best);
  }
  const abstained = ex.records.filter((r) => !r.accepted && r.conformal_set.length > 1 && !r.is_ood).sort((a, b) => b.dice - a.dice)[0];
  if (abstained) out.splice(Math.min(2, out.length), 0, abstained);
  return out;
}

export function ScanHero({ explorer }: { explorer: Explorer | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const records = useMemo(() => (explorer ? pickSlides(explorer) : []), [explorer]);
  const [index, setIndex] = useState(0);
  const [slide, setSlide] = useState<Slide | null>(null);
  const cache = useRef(new Map<number, Slide>());
  const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const record = records[index % Math.max(1, records.length)];

  // Load the current slide (image first, then a live model run for the predicted mask).
  useEffect(() => {
    if (!record) return;
    let cancelled = false;
    const cached = cache.current.get(record.id);
    if (cached) {
      setSlide(cached);
      if (cached.analysis) return;
    }
    (async () => {
      const image = cached?.image ?? (await loadImage(`${API_BASE}/explorer/${record.id}/image.png`));
      if (cancelled) return;
      const base: Slide = cached ?? { record, image, overlay: null, analysis: null };
      setSlide(base);
      cache.current.set(record.id, base);
      try {
        const analysis = await api.analyzeExplorerSlice(record.id);
        const overlay = maskLayers(await loadImage(analysis.images.mask_png));
        const full = { ...base, analysis, overlay };
        cache.current.set(record.id, full);
        if (!cancelled) setSlide(full);
      } catch {
        /* keep the image without overlay if the model is unavailable */
      }
    })().catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [record]);

  // Advance slides.
  useEffect(() => {
    if (records.length < 2 || reduced) return;
    const t = window.setTimeout(() => setIndex((i) => (i + 1) % records.length), PERIOD);
    return () => window.clearTimeout(t);
  }, [index, records.length, reduced]);

  // Draw: slice, then the mask revealed behind a sweeping beam.
  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx || !slide) return;
    let raf = 0;
    const start = performance.now();
    const draw = (now: number) => {
      const t = reduced ? 1 : Math.min(1, (now - start) / 2600);
      const sweep = 1 - Math.pow(1 - t, 3);
      ctx.imageSmoothingEnabled = true;
      ctx.clearRect(0, 0, SIZE, SIZE);
      ctx.drawImage(slide.image, 0, 0, SIZE, SIZE);
      if (slide.overlay) {
        const y = sweep * SIZE;
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, SIZE, y);
        ctx.clip();
        ctx.drawImage(slide.overlay.fill, 0, 0, SIZE, SIZE);
        ctx.imageSmoothingEnabled = false;
        ctx.shadowColor = 'rgba(198,243,107,0.9)';
        ctx.shadowBlur = 8;
        ctx.drawImage(slide.overlay.edge, 0, 0, SIZE, SIZE);
        ctx.restore();
      }
      if (t < 1) {
        const y = sweep * SIZE;
        const g = ctx.createLinearGradient(0, y - 140, 0, y);
        g.addColorStop(0, 'rgba(198,243,107,0)');
        g.addColorStop(0.9, 'rgba(198,243,107,0.12)');
        g.addColorStop(1, 'rgba(198,243,107,0.75)');
        ctx.fillStyle = g;
        ctx.fillRect(0, y - 140, SIZE, 140);
        raf = requestAnimationFrame(draw);
      }
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [slide, reduced]);

  const r = slide?.record;
  const a = slide?.analysis;
  const label = r ? `Held-out test slice ${r.id}, true class ${r.truth}. Model: ${r.accepted ? `${r.pred}, ${pct(r.confidence)}` : 'abstained'}.` : 'Loading a test slice';

  return (
    <figure className="scan" aria-label={label} style={{ margin: 0 }}>
      <canvas ref={canvasRef} width={SIZE} height={SIZE} role="img" aria-label={label} />
      {!slide && <div className="skeleton" style={{ position: 'absolute', inset: 0, borderRadius: 0, opacity: 0.25 }} />}
      <div className="hud" aria-hidden="true">
        <span className="hud__corner hud__corner--tl" />
        <span className="hud__corner hud__corner--tr" />
        <span className="hud__corner hud__corner--bl" />
        <span className="hud__corner hud__corner--br" />
        <div className="hud__tl">
          SULCUS · T1-CE AXIAL
          <br />
          TEST SLICE #{r?.id ?? '···'} · {r?.patient ?? '···'}
          <br />
          128 × 128 MODEL GRID
        </div>
        <div className="hud__tr">
          {r ? (
            r.accepted ? (
              <>
                PRED <b>{r.pred.toUpperCase()}</b>
                <br />
                p = {pct(r.confidence)}
              </>
            ) : (
              <>
                <span className="warn">ABSTAINED</span>
                <br />
                SET {'{'}
                {r.conformal_set.join(', ')}
                {'}'}
              </>
            )
          ) : (
            'RUNNING…'
          )}
          <br />
          OOD {r ? r.ood_score.toFixed(0) : '···'} / {explorer ? explorer.thresholds.ood.toFixed(0) : '···'}
        </div>
        <div className="hud__bl">
          {a ? (
            <>
              MASK vs EXPERT · DICE <b>{r?.dice.toFixed(2)}</b>
            </>
          ) : (
            'SEGMENTING…'
          )}
          <br />
          TRUTH {r ? r.truth.toUpperCase() : '···'} {r ? (r.accepted ? (r.correct ? '✓' : <span className="bad">✗</span>) : '·') : ''}
        </div>
        <div className="hud__br">
          ONNX RUNTIME · CPU
          <br />
          LIVE INFERENCE
        </div>
      </div>
      {records.length > 1 && (
        <div className="scan__dots">
          {records.map((rec, i) => (
            <button
              key={rec.id}
              type="button"
              aria-label={`Show example ${i + 1}: ${rec.truth}`}
              aria-current={i === index ? 'true' : undefined}
              onClick={() => setIndex(i)}
            />
          ))}
        </div>
      )}
    </figure>
  );
}
