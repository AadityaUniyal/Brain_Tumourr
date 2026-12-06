import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';

/** Layers of one slice. All images are single-channel PNGs on the model grid (mask/truth: 255 = tumour). */
export interface ViewerLayers {
  image: HTMLImageElement;
  mask?: HTMLImageElement | null;
  truth?: HTMLImageElement | null;
  cam?: HTMLImageElement | null;
}
export type OverlayKey = 'mask' | 'truth' | 'heat';
export type Overlays = Record<OverlayKey, boolean>;

const OUT = 640;
const MODEL_RGB: [number, number, number] = [215, 255, 94];
const TRUTH_RGB: [number, number, number] = [90, 209, 255];

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('image failed to load'));
    img.src = src;
  });
}

function pixels(img: HTMLImageElement) {
  const n = img.naturalWidth || 128;
  const m = img.naturalHeight || n;
  const c = document.createElement('canvas');
  c.width = n;
  c.height = m;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(img, 0, 0);
  return { w: n, h: m, data: ctx.getImageData(0, 0, n, m).data };
}

function canvasFrom(w: number, h: number, data: ImageData) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  c.getContext('2d')?.putImageData(data, 0, 0);
  return c;
}

/** Filled region + one-pixel edge of a binary mask, tinted. */
function maskCanvases(img: HTMLImageElement, rgb: [number, number, number], fillAlpha: number) {
  const px = pixels(img);
  if (!px) return null;
  const { w, h, data } = px;
  const on = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && data[(y * w + x) * 4]! > 127;
  const fill = new ImageData(w, h);
  const edge = new ImageData(w, h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (!on(x, y)) continue;
      const i = (y * w + x) * 4;
      fill.data.set([...rgb, fillAlpha], i);
      if (!on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1)) edge.data.set([...rgb, 255], i);
    }
  return { fill: canvasFrom(w, h, fill), edge: canvasFrom(w, h, edge) };
}

/** Grad-CAM as a translucent heat layer (alpha and warmth both follow intensity). */
function heatCanvas(img: HTMLImageElement) {
  const px = pixels(img);
  if (!px) return null;
  const { w, h, data } = px;
  const out = new ImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const v = data[i * 4]! / 255;
    if (v < 0.15) continue;
    const r = 255;
    const g = Math.round(90 + 165 * v);
    const b = Math.round(40 * (1 - v));
    out.data.set([r, g, b, Math.round(200 * v * v)], i * 4);
  }
  return canvasFrom(w, h, out);
}

interface Props {
  layers: ViewerLayers | null;
  overlays: Overlays;
  /** Change to replay the top-down reveal of the model mask (e.g. when a new analysis arrives). */
  sweepKey?: string | number;
  label: string;
  hud?: { tl?: ReactNode; tr?: ReactNode; bl?: ReactNode; br?: ReactNode };
  onStep?: (delta: number) => void;
  onToggle?: (key: OverlayKey) => void;
  loading?: boolean;
  className?: string;
}

/**
 * A small PACS-style viewport: drag to change window / level (as in a radiology workstation), double-click to
 * reset, arrow keys to step through the stack, M / E / H to toggle the model mask, expert outline and heat map.
 */
export function PacsViewer({ layers, overlays, sweepKey, label, hud, onStep, onToggle, loading, className = '' }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [wl, setWl] = useState({ w: 255, l: 127.5 });
  const [cursor, setCursor] = useState<{ x: number; y: number; px: number; py: number; v: number } | null>(null);
  const drag = useRef<{ x: number; y: number; w: number; l: number } | null>(null);
  const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

  // Derived per-slice data, recomputed only when the images change.
  const [derived, setDerived] = useState<{
    gray: { w: number; h: number; data: Uint8ClampedArray } | null;
    mask: ReturnType<typeof maskCanvases>;
    truth: ReturnType<typeof maskCanvases>;
    heat: HTMLCanvasElement | null;
  }>({ gray: null, mask: null, truth: null, heat: null });

  useEffect(() => {
    if (!layers) {
      setDerived({ gray: null, mask: null, truth: null, heat: null });
      return;
    }
    setDerived({
      gray: pixels(layers.image),
      mask: layers.mask ? maskCanvases(layers.mask, MODEL_RGB, 70) : null,
      truth: layers.truth ? maskCanvases(layers.truth, TRUTH_RGB, 0) : null,
      heat: layers.cam ? heatCanvas(layers.cam) : null,
    });
  }, [layers]);

  // Windowed base image (recomputed when the window / level changes).
  const base = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const g = derived.gray;
    if (!g) {
      base.current = null;
      return;
    }
    const lo = wl.l - wl.w / 2;
    const out = new ImageData(g.w, g.h);
    for (let i = 0; i < g.w * g.h; i++) {
      const v = Math.max(0, Math.min(255, ((g.data[i * 4]! - lo) / wl.w) * 255));
      out.data[i * 4] = out.data[i * 4 + 1] = out.data[i * 4 + 2] = v;
      out.data[i * 4 + 3] = 255;
    }
    base.current = canvasFrom(g.w, g.h, out);
  }, [derived.gray, wl]);

  // Draw (with an optional reveal sweep of the model mask).
  const sweepStart = useRef(0);
  useEffect(() => {
    sweepStart.current = performance.now();
  }, [sweepKey]);

  const draw = useCallback(
    (now: number) => {
      const ctx = canvasRef.current?.getContext('2d');
      if (!ctx) return false;
      ctx.clearRect(0, 0, OUT, OUT);
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, OUT, OUT);
      if (!base.current) return false;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(base.current, 0, 0, OUT, OUT);
      if (overlays.heat && derived.heat) {
        ctx.globalCompositeOperation = 'screen';
        ctx.drawImage(derived.heat, 0, 0, OUT, OUT);
        ctx.globalCompositeOperation = 'source-over';
      }
      const t = reduced ? 1 : Math.min(1, (now - sweepStart.current) / 1500);
      const ease = 1 - Math.pow(1 - t, 3);
      if (overlays.mask && derived.mask) {
        const y = ease * OUT;
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, OUT, y);
        ctx.clip();
        ctx.drawImage(derived.mask.fill, 0, 0, OUT, OUT);
        ctx.shadowColor = 'rgba(215,255,94,0.9)';
        ctx.shadowBlur = 10;
        ctx.drawImage(derived.mask.edge, 0, 0, OUT, OUT);
        ctx.restore();
        if (t < 1) {
          const g = ctx.createLinearGradient(0, y - 120, 0, y);
          g.addColorStop(0, 'rgba(215,255,94,0)');
          g.addColorStop(1, 'rgba(215,255,94,0.55)');
          ctx.fillStyle = g;
          ctx.fillRect(0, y - 120, OUT, 120);
        }
      }
      if (overlays.truth && derived.truth) {
        ctx.save();
        ctx.shadowColor = 'rgba(90,209,255,0.9)';
        ctx.shadowBlur = 6;
        ctx.drawImage(derived.truth.edge, 0, 0, OUT, OUT);
        ctx.restore();
      }
      return t < 1 && overlays.mask && !!derived.mask;
    },
    [derived, overlays, reduced],
  );

  useEffect(() => {
    let raf = 0;
    const loop = (now: number) => {
      if (draw(now)) raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    // Background tabs throttle animation frames; make sure the finished frame is drawn regardless.
    const settle = window.setTimeout(() => draw(sweepStart.current + 1e6), 1700);
    return () => {
      cancelAnimationFrame(raf);
      window.clearTimeout(settle);
    };
  }, [draw, wl, sweepKey]);

  // ------------------------------------------------------------------ interaction
  const toImage = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const fx = (e.clientX - rect.left) / rect.width;
    const fy = (e.clientY - rect.top) / rect.height;
    return { fx, fy, rect };
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { fx, fy } = toImage(e);
    const g = derived.gray;
    if (g && fx >= 0 && fy >= 0 && fx < 1 && fy < 1) {
      const px = Math.floor(fx * g.w);
      const py = Math.floor(fy * g.h);
      setCursor({ x: fx, y: fy, px, py, v: g.data[(py * g.w + px) * 4]! });
    }
    if (drag.current) {
      const dx = e.clientX - drag.current.x;
      const dy = e.clientY - drag.current.y;
      setWl({
        w: Math.max(8, Math.min(510, drag.current.w + dx * 1.2)),
        l: Math.max(0, Math.min(255, drag.current.l - dy * 0.8)),
      });
    }
  };
  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, w: wl.w, l: wl.l };
  };
  const endDrag = () => {
    drag.current = null;
  };
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const k = e.key.toLowerCase();
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
      e.preventDefault();
      onStep?.(1);
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
      e.preventDefault();
      onStep?.(-1);
    } else if (k === 'm') onToggle?.('mask');
    else if (k === 'e') onToggle?.('truth');
    else if (k === 'h') onToggle?.('heat');
    else if (k === 'r') setWl({ w: 255, l: 127.5 });
  };

  const windowed = wl.w !== 255 || wl.l !== 127.5;

  return (
    <div
      className={`pacs ${className}`}
      tabIndex={0}
      role="group"
      aria-roledescription="image viewer"
      aria-label={`${label}. Drag to adjust window and level; arrow keys change slice; M, E and H toggle overlays; R resets.`}
      onKeyDown={onKeyDown}
    >
      <canvas
        ref={canvasRef}
        width={OUT}
        height={OUT}
        role="img"
        aria-label={label}
        onPointerMove={onPointerMove}
        onPointerLeave={() => setCursor(null)}
        onPointerDown={onPointerDown}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onDoubleClick={() => setWl({ w: 255, l: 127.5 })}
      />
      {cursor && (
        <svg className="pacs__cross" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <line x1={cursor.x * 100} x2={cursor.x * 100} y1="0" y2="100" />
          <line y1={cursor.y * 100} y2={cursor.y * 100} x1="0" x2="100" />
        </svg>
      )}
      {loading && <div className="pacs__scan" aria-hidden="true" />}
      <div className="hud" aria-hidden="true">
        <span className="hud__corner hud__corner--tl" />
        <span className="hud__corner hud__corner--tr" />
        <span className="hud__corner hud__corner--bl" />
        <span className="hud__corner hud__corner--br" />
        <div className="hud__tl">{hud?.tl}</div>
        <div className="hud__tr">{hud?.tr}</div>
        <div className="hud__bl">
          {hud?.bl}
          <br />
          W {Math.round(wl.w)} · L {Math.round(wl.l)}
          {windowed ? ' · DBL-CLICK RESETS' : ''}
          {cursor ? ` · (${cursor.px}, ${cursor.py}) = ${cursor.v}` : ''}
        </div>
        <div className="hud__br">{hud?.br}</div>
      </div>
    </div>
  );
}
