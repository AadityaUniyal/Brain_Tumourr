/**
 * The landing sequence: one real analysis, replayed as you scroll.
 *
 * Every frame is drawn from the live model's own output for one slice: the slice itself, the encoder's actual
 * downsampling strides (2 → 32, ending at the 8 × 8 grid of 512 channels the heads read), the Grad-CAM map, the
 * predicted mask, the calibrated probabilities, the conformal set and the Mahalanobis familiarity score. Nothing is
 * staged or invented; a scan dropped on the page replaces the example and the same sequence replays on it.
 */
import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { Link } from 'react-router';
import type { SliceAnalysis } from '../api/types';
import { classColor } from '../lib/classes';
import { SCAN_ACCEPT } from '../lib/liveDrop';
import { loadImage } from './PacsViewer';

export interface SequenceSource {
  analysis: SliceAnalysis;
  /** Shown in the HUD: "TEST #395 · P21" for a held-out slice, the file name for a dropped scan. */
  tag: string;
  /** Expert label when known (held-out slices); null for a dropped scan. */
  truth: string | null;
  ms: number | null;
  /** Where the network ran: the held-out slices run on the server, a visitor's scan in their browser. */
  where?: 'device' | 'server';
}

/** Scroll ranges of the six stages, as fractions of the pinned section. */
const STAGES = [
  { key: 'acquire', from: 0.0, to: 0.13 },
  { key: 'encode', from: 0.13, to: 0.31 },
  { key: 'look', from: 0.31, to: 0.45 },
  { key: 'outline', from: 0.45, to: 0.6 },
  { key: 'weigh', from: 0.6, to: 0.78 },
  { key: 'decide', from: 0.78, to: 0.96 },
] as const;
const STRIDES = [1, 2, 4, 8, 16, 32]; // ResNet-34: stem conv, max-pool, then layers 2-4 each halve the grid
const N = 512; // canvas size

const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const local = (p: number, i: number) => clamp((p - STAGES[i]!.from) / (STAGES[i]!.to - STAGES[i]!.from));
const ease = (t: number) => 1 - Math.pow(1 - t, 3);

interface Prepared {
  image: HTMLCanvasElement;
  heat: HTMLCanvasElement;
  fill: HTMLCanvasElement;
  edge: { x: number; y: number }[]; // mask edge pixels, ordered around the centroid
  grid: number;
  noise: HTMLCanvasElement;
  pix: HTMLCanvasElement[]; // the slice at each stride
}

function canvas(w: number, h = w) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

async function prepare(a: SliceAnalysis): Promise<Prepared> {
  const [img, mask, cam] = await Promise.all([loadImage(a.images.slice_png), loadImage(a.images.mask_png), loadImage(a.images.cam_png)]);
  const g = img.naturalWidth || 256;
  const image = canvas(g);
  image.getContext('2d')!.drawImage(img, 0, 0, g, g);

  // Grad-CAM, coloured dark-red → amber → pale yellow, transparent where the map is cold.
  const heat = canvas(g);
  {
    const hc = heat.getContext('2d', { willReadFrequently: true })!;
    hc.drawImage(cam, 0, 0, g, g);
    const d = hc.getImageData(0, 0, g, g);
    for (let i = 0; i < d.data.length; i += 4) {
      const v = d.data[i]! / 255;
      d.data[i] = 255;
      d.data[i + 1] = Math.round(60 + 195 * v * v);
      d.data[i + 2] = Math.round(40 * v + 120 * Math.pow(v, 4));
      d.data[i + 3] = Math.round(230 * clamp((v - 0.18) / 0.82));
    }
    hc.putImageData(d, 0, 0);
  }

  // Mask fill and its edge, ordered by angle so the outline can be drawn as a single stroke around the lesion.
  const fill = canvas(g);
  const edge: { x: number; y: number }[] = [];
  {
    const mc = canvas(g).getContext('2d', { willReadFrequently: true })!;
    mc.drawImage(mask, 0, 0, g, g);
    const md = mc.getImageData(0, 0, g, g).data;
    const on = (x: number, y: number) => x >= 0 && y >= 0 && x < g && y < g && md[(y * g + x) * 4]! > 127;
    const fd = new ImageData(g, g);
    let sx = 0;
    let sy = 0;
    let n = 0;
    for (let y = 0; y < g; y++)
      for (let x = 0; x < g; x++)
        if (on(x, y)) {
          fd.data.set([215, 255, 94, 70], (y * g + x) * 4);
          sx += x;
          sy += y;
          n++;
          if (!on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1)) edge.push({ x, y });
        }
    fill.getContext('2d')!.putImageData(fd, 0, 0);
    const cx = n ? sx / n : g / 2;
    const cy = n ? sy / n : g / 2;
    edge.sort((p, q) => Math.atan2(p.y - cy, p.x - cx) - Math.atan2(q.y - cy, q.x - cx));
  }

  const noise = canvas(g);
  {
    const nc = noise.getContext('2d')!;
    const d = nc.createImageData(g, g);
    let seed = 7;
    for (let i = 0; i < d.data.length; i += 4) {
      seed = (seed * 16807) % 2147483647;
      const v = (seed % 255) * 0.5;
      d.data.set([v, v, v, 255], i);
    }
    nc.putImageData(d, 0, 0);
  }

  const pix = STRIDES.map((s) => {
    const small = canvas(Math.max(1, Math.round(g / s)));
    const sc = small.getContext('2d')!;
    sc.imageSmoothingEnabled = true;
    sc.drawImage(image, 0, 0, small.width, small.height);
    return small;
  });
  return { image, heat, fill, edge, grid: g, noise, pix };
}

function draw(ctx: CanvasRenderingContext2D, P: Prepared, p: number) {
  const s = STAGES.map((_, i) => local(p, i));
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = '#030303';
  ctx.fillRect(0, 0, N, N);
  ctx.imageSmoothingEnabled = false;

  // 1. Acquire: the slice reconstructs line by line out of noise.
  const rows = ease(s[0]!);
  if (rows < 1) {
    ctx.globalAlpha = 0.35 * (1 - rows);
    ctx.drawImage(P.noise, 0, 0, N, N);
    ctx.globalAlpha = 1;
  }
  // 2-3. Encode / look: pixelate through the strides, fan out the feature maps, then collapse back.
  const enc = s[1]!;
  const back = clamp(s[2]! / 0.35);
  const level = enc < 1 ? enc * (STRIDES.length - 1) : (1 - back) * (STRIDES.length - 1);
  const li = Math.round(level);
  const src = li === 0 ? P.image : P.pix[li]!;
  const y1 = rows * N;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, N, y1);
  ctx.clip();
  ctx.imageSmoothingEnabled = li === 0;
  ctx.drawImage(src, 0, 0, N, N);
  ctx.restore();
  if (rows > 0 && rows < 1) {
    const grad = ctx.createLinearGradient(0, y1 - 40, 0, y1 + 2);
    grad.addColorStop(0, 'rgba(215,255,94,0)');
    grad.addColorStop(1, 'rgba(215,255,94,0.85)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, y1 - 40, N, 42);
  }

  // Grid lines at the current stride, so the downsampling is visible as cells.
  if (li > 1 && (enc > 0 && back < 1)) {
    const cells = P.grid / STRIDES[li]!;
    ctx.strokeStyle = 'rgba(215,255,94,0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = 1; k < cells; k++) {
      const v = Math.round((k / cells) * N) + 0.5;
      ctx.moveTo(v, 0);
      ctx.lineTo(v, N);
      ctx.moveTo(0, v);
      ctx.lineTo(N, v);
    }
    ctx.stroke();
  }

  // 3. Look: Grad-CAM blooms, then fades as the outline takes over.
  const heatA = ease(clamp((s[2]! - 0.2) / 0.6)) * (1 - ease(s[3]!));
  if (heatA > 0) {
    ctx.globalCompositeOperation = 'screen';
    ctx.globalAlpha = heatA;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(P.heat, 0, 0, N, N);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
  }

  // 4. Outline: the mask edge is traced around the lesion, then filled.
  const o = s[3]!;
  if (o > 0 && P.edge.length) {
    const k = P.grid;
    const px = N / k;
    const upto = Math.floor(clamp(o / 0.75) * P.edge.length);
    ctx.fillStyle = 'rgba(215,255,94,1)';
    for (let i = 0; i < upto; i++) {
      const e = P.edge[i]!;
      ctx.fillRect(e.x * px, e.y * px, px + 0.6, px + 0.6);
    }
    const head = P.edge[Math.max(0, upto - 1)];
    if (head && o < 0.75) {
      ctx.shadowColor = 'rgba(215,255,94,1)';
      ctx.shadowBlur = 18;
      ctx.beginPath();
      ctx.arc(head.x * px, head.y * px, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }
    const fillA = clamp((o - 0.7) / 0.3);
    if (fillA > 0) {
      ctx.globalAlpha = fillA;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(P.fill, 0, 0, N, N);
      ctx.globalAlpha = 1;
    }
  }
}

function fmtPct(v: number) {
  return `${(v * 100).toFixed(1)}%`;
}

export function ScanSequence({
  source,
  temperature,
  confidence,
  onFile,
  busy,
  busyLabel = 'RUNNING YOUR SCAN…',
  error,
}: {
  source: SequenceSource | null;
  temperature?: number;
  confidence?: number;
  onFile: (f: File) => void;
  busy: boolean;
  busyLabel?: string;
  error: string | null;
}) {
  const root = useRef<HTMLElement>(null);
  const cvs = useRef<HTMLCanvasElement>(null);
  const prepared = useRef<Prepared | null>(null);
  const progress = useRef(0);
  const [stage, setStage] = useState(0);
  const [ready, setReady] = useState(false);
  const [still] = useState(() => typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
  const fileRef = useRef<HTMLInputElement>(null);
  const gridLabel = useRef<HTMLSpanElement>(null);
  const a = source?.analysis;

  const classes = useMemo(() => (a ? Object.keys(a.prediction.probabilities) : []), [a]);

  // Decode the layers for the current source, then redraw at the current scroll position.
  useEffect(() => {
    if (!a) return;
    let off = false;
    setReady(false);
    prepare(a)
      .then((P) => {
        if (off) return;
        prepared.current = P;
        setReady(true);
        const ctx = cvs.current?.getContext('2d');
        if (ctx) draw(ctx, P, still ? 1 : progress.current);
      })
      .catch(() => undefined);
    return () => {
      off = true;
    };
  }, [a, still]);

  // Scroll drives everything: one CSS variable per stage plus a canvas redraw, batched per animation frame.
  useEffect(() => {
    const el = root.current;
    if (!el) return;
    let raf = 0;
    const frame = () => {
      raf = 0;
      const r = el.getBoundingClientRect();
      const span = Math.max(1, r.height - window.innerHeight);
      const p = still ? 1 : clamp(-r.top / span);
      progress.current = p;
      el.style.setProperty('--p', p.toFixed(4));
      STAGES.forEach((_, i) => el.style.setProperty(`--s${i}`, local(p, i).toFixed(4)));
      const current = STAGES.reduce((acc, st, i) => (p >= st.from ? i : acc), 0);
      setStage((prev) => (prev === current ? prev : current));
      const ctx = cvs.current?.getContext('2d');
      if (ctx && prepared.current) draw(ctx, prepared.current, p);
      if (gridLabel.current && prepared.current) {
        const enc = local(p, 1);
        const back = clamp(local(p, 2) / 0.35);
        const li = Math.round((enc < 1 ? enc : 1 - back) * (STRIDES.length - 1));
        const cells = prepared.current.grid / STRIDES[li]!;
        gridLabel.current.textContent = li >= 5 ? `GRID ${cells}×${cells} · 512 CH` : `GRID ${cells}×${cells}`;
      }
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(frame);
    };
    frame();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [still]);

  const probs = a?.prediction.probabilities ?? {};
  const top = a ? a.prediction.label : '';
  const set = a?.prediction.conformal_set ?? [];
  const ood = a?.decision.ood;
  const oodPos = ood ? clamp(ood.score / (ood.threshold * 2)) : 0;
  const rano = a?.measurements.rano;
  const grid = a?.images.size[0] ?? 256;

  const copy: { n: string; k: string; title: string; body: string }[] = [
    {
      n: '01',
      k: 'Acquire',
      title: 'One slice in.',
      body: `A contrast-enhanced T1 slice, stretched to [0, 1] and resampled to a ${grid} × ${grid} grid. PNG, JPEG, DICOM, NIfTI or MAT.`,
    },
    {
      n: '02',
      k: 'Encode',
      title: 'Thirty-four layers deep.',
      body: `A ResNet-34 halves the grid five times, from ${grid} × ${grid} down to ${grid / 32} × ${grid / 32} cells of 512 features each. Both heads read from here.`,
    },
    {
      n: '03',
      k: 'Look',
      title: 'Where it looked.',
      body: 'Grad-CAM, computed from the exported activations, marks the regions that pushed the top class up. It shows attention, not proof.',
    },
    {
      n: '04',
      k: 'Outline',
      title: 'Where it draws the line.',
      body: a
        ? `An attention-gated U-Net decoder outlines the lesion: ${a.measurements.area_mm2.toFixed(0)} mm² at the stated pixel spacing.`
        : 'An attention-gated U-Net decoder outlines the lesion.',
    },
    {
      n: '05',
      k: 'Weigh',
      title: 'How sure, honestly.',
      body: `Scores are rescaled by a temperature${temperature ? ` (T = ${temperature.toFixed(2)})` : ''} fitted on held-out patients. Conformal prediction keeps every class that stays plausible, and a Mahalanobis check asks whether it has seen anything like this.`,
    },
    {
      n: '06',
      k: 'Decide',
      title: a?.decision.accepted ? 'It answers.' : 'It hands it over.',
      body: a?.decision.accepted
        ? `One class left in the set, confidence above ${confidence?.toFixed(2) ?? 'the threshold'}, familiar input: it answers.`
        : `It will not guess: ${a?.decision.reasons.join('; ') || 'the evidence is not strong enough'}. A person decides.`,
    },
  ];

  return (
    <section ref={root} className={`seq ${still ? 'seq--still' : ''} ${ready ? 'is-ready' : ''}`} aria-labelledby="seq-title" data-stage={stage}>
      <div className="seq__pin">
        <div className="seq__bgword" aria-hidden="true">
          SULCUS
        </div>

        <div className="seq__intro">
          <p className="kicker">
            <span className="kicker__dot" aria-hidden="true" /> Brain MRI · live model · scroll to run it
          </p>
          <h1 id="seq-title">
            A tumour classifier that knows when to say <em>“I’m not sure.”</em>
          </h1>
          <p className="seq__lede">
            Scroll, and a real held-out scan goes through the deployed model step by step. Drop your own scan anywhere on this page and it
            replays on yours.
          </p>
          <span className="seq__cue" aria-hidden="true">
            <i />
          </span>
        </div>

        <div className="seq__stage">
          <div className="seq__frame">
            <canvas ref={cvs} width={N} height={N} role="img" aria-label={a ? `${source?.tag}: the slice as the model processes it` : 'Loading a held-out slice'} />
            <span className="seq__hud seq__hud--tl mono">
              SULCUS · {source?.truth ? 'HELD-OUT TEST' : 'YOUR SCAN'}
              <br />
              {source?.tag ?? '···'}
            </span>
            <span className="seq__hud seq__hud--tr mono">
              STEP {String(stage + 1).padStart(2, '0')}/06
              <br />
              {copy[stage]!.k.toUpperCase()}
            </span>
            <span ref={gridLabel} className="seq__hud seq__hud--bl mono">
              GRID {grid}×{grid}
            </span>
            <span className="seq__hud seq__hud--br mono">
              {source?.where === 'device' ? 'INT8 · THIS DEVICE' : 'ONNX · CPU'}
              <br />
              {source?.ms != null ? `${source.ms} MS` : 'LIVE'}
            </span>
            {(busy || !ready) && (
              <span className="seq__busy mono">
                <i /> {busy ? busyLabel : 'LOADING…'}
              </span>
            )}
            {a && (
              <div className={`seq__stamp ${a.decision.accepted ? 'is-ok' : 'is-hold'}`} aria-hidden={stage < 5}>
                <span className="mono">{a.decision.accepted ? 'ANSWER' : 'ABSTAIN → HUMAN'}</span>
                <strong>{a.decision.accepted ? top : `{ ${set.join(', ')} }`}</strong>
                {a.decision.accepted && <span className="mono">{fmtPct(probs[top] ?? 0)} calibrated</span>}
              </div>
            )}
          </div>
        </div>

        <div className="seq__side">
        <div className="seq__copy" aria-live="polite">
          {copy.map((c, i) => (
            <article key={c.k} className={`seq__step ${i === stage ? 'is-on' : ''}`} aria-hidden={!still && i !== stage}>
              <span className="seq__n mono">
                {c.n} <b>{c.k}</b>
              </span>
              <h2>{c.title}</h2>
              <p>{c.body}</p>
            </article>
          ))}
        </div>

        {a && (
          <div className="seq__read" aria-label="Model readout">
            <span className="seq__read-head mono">
              CALIBRATED{temperature ? ` · T ${temperature.toFixed(2)}` : ''} · {Math.round(a.prediction.coverage_target * 100)}% CONFORMAL SET
            </span>
            <div className="seq__probs">
              {classes.map((c) => (
                <div key={c} className={`seq__bar ${set.includes(c) ? 'in-set' : ''}`} style={{ '--v': (probs[c] ?? 0).toFixed(4), '--c': classColor(c) } as CSSProperties}>
                  <span className="seq__bar-name">
                    <i style={{ background: classColor(c) }} />
                    {c}
                    {set.includes(c) && <em className="mono">in set</em>}
                  </span>
                  <span className="seq__bar-v mono">{fmtPct(probs[c] ?? 0)}</span>
                  <span className="seq__bar-track">
                    <span className="seq__bar-fill" />
                  </span>
                </div>
              ))}
            </div>
            {ood && (
              <div className="seq__ood" style={{ '--o': oodPos.toFixed(4) } as CSSProperties}>
                <span className="mono small">FAMILIARITY · MAHALANOBIS</span>
                <span className="seq__ood-track">
                  <span className="seq__ood-limit" />
                  <span className="seq__ood-dot" />
                </span>
                <span className="small">
                  <b className="mono">{ood.score.toFixed(0)}</b> vs threshold <b className="mono">{ood.threshold.toFixed(0)}</b> ·{' '}
                  {ood.is_ood ? 'unfamiliar input' : 'familiar input'}
                </span>
              </div>
            )}
            {rano && (
              <div className="seq__meas mono small">
                <span>
                  AREA <b>{a.measurements.area_mm2.toFixed(0)} mm²</b>
                </span>
                <span>
                  RANO <b>{rano.major_mm.toFixed(1)} × {rano.minor_mm.toFixed(1)} mm</b>
                </span>
                {source?.truth && (
                  <span>
                    EXPERT <b>{source.truth}</b>
                  </span>
                )}
              </div>
            )}
          </div>
        )}

        <div className="seq__drop" data-own-drop>
          <button type="button" className="btn btn--primary btn--large" onClick={() => fileRef.current?.click()} disabled={busy}>
            {busy ? 'Running…' : 'Run it on your scan'} <span className="arrow" aria-hidden="true">↑</span>
          </button>
          <span className="small muted">or drop / paste one anywhere · PNG and JPEG run in your browser, never uploaded</span>
          <Link to="/slice" className="small" viewTransition>
            Full workbench →
          </Link>
          {error && (
            <span className="seq__err small" role="alert">
              {error}
            </span>
          )}
          <input
            ref={fileRef}
            className="visually-hidden"
            type="file"
            accept={SCAN_ACCEPT}
            aria-label="Run the sequence on your own scan"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onFile(f);
              e.target.value = '';
            }}
          />
        </div>
        </div>

        <div className="seq__rail" aria-hidden="true">
          {STAGES.map((st, i) => (
            <span key={st.key} className={i <= stage ? 'on' : ''}>
              <i />
              {copy[i]!.k}
            </span>
          ))}
        </div>

      </div>
    </section>
  );
}
