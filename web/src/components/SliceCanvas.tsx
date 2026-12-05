import { useEffect, useRef, useState } from 'react';
import type { SliceAnalysis } from '../api/types';

const RENDER = 512; // internal canvas resolution

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('image failed to load'));
    img.src = src;
  });
}

function cssVar(name: string, fallback: string) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function hexToRgb(hex: string): [number, number, number] {
  const m = hex.replace('#', '').match(/^([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i);
  return m ? [parseInt(m[1] ?? '0', 16), parseInt(m[2] ?? '0', 16), parseInt(m[3] ?? '0', 16)] : [198, 243, 107];
}

// Perceptually ordered blue→yellow→red ramp used when the CAM arrives as a grayscale image.
function ramp(t: number): [number, number, number] {
  const stops: [number, number, number, number][] = [
    [0, 30, 40, 120],
    [0.35, 40, 160, 210],
    [0.65, 250, 210, 60],
    [1, 230, 50, 30],
  ];
  for (let i = 1; i < stops.length; i++) {
    const a = stops[i - 1]!, b = stops[i]!;
    if (t <= b[0]) {
      const f = (t - a[0]) / (b[0] - a[0]);
      return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])];
    }
  }
  return [230, 50, 30];
}

/**
 * mask_png is single-channel (255 = tumour); cam_png may be colour-mapped already or grayscale (we colour-map grayscale).
 */
function prepareOverlays(mask: HTMLImageElement, cam: HTMLImageElement, w: number, h: number, maskHex: string) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  ctx.drawImage(mask, 0, 0, w, h);
  const md = ctx.getImageData(0, 0, w, h);
  const [mr, mg, mb] = hexToRgb(maskHex);
  for (let i = 0; i < md.data.length; i += 4) {
    const lum = Math.max(md.data[i]!, md.data[i + 1]!, md.data[i + 2]!) * (md.data[i + 3]! / 255);
    const on = lum > 127;
    md.data[i] = mr;
    md.data[i + 1] = mg;
    md.data[i + 2] = mb;
    md.data[i + 3] = on ? 255 : 0;
  }
  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = w;
  maskCanvas.height = h;
  maskCanvas.getContext('2d')?.putImageData(md, 0, 0);

  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(cam, 0, 0, w, h);
  const cd = ctx.getImageData(0, 0, w, h);
  let gray = true;
  for (let i = 0; i < cd.data.length; i += 16) {
    if (Math.abs(cd.data[i]! - cd.data[i + 1]!) > 3 || Math.abs(cd.data[i + 1]! - cd.data[i + 2]!) > 3) {
      gray = false;
      break;
    }
  }
  if (gray) {
    for (let i = 0; i < cd.data.length; i += 4) {
      const [r, g, b] = ramp(cd.data[i]! / 255);
      cd.data[i] = r;
      cd.data[i + 1] = g;
      cd.data[i + 2] = b;
    }
  }
  const camCanvas = document.createElement('canvas');
  camCanvas.width = w;
  camCanvas.height = h;
  camCanvas.getContext('2d')?.putImageData(cd, 0, 0);
  return { maskCanvas, camCanvas };
}

/** Outline (edge pixels) of a binary mask image, coloured; used for the expert (ground-truth) contour. */
function outline(mask: HTMLImageElement, w: number, h: number, hex: string) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(mask, 0, 0, w, h);
  const src = ctx.getImageData(0, 0, w, h);
  const on = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && src.data[(y * w + x) * 4]! > 127;
  const out = ctx.createImageData(w, h);
  const [r, g, b] = hexToRgb(hex);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (on(x, y) && (!on(x - 1, y) || !on(x + 1, y) || !on(x, y - 1) || !on(x, y + 1))) out.data.set([r, g, b, 255], (y * w + x) * 4);
  ctx.putImageData(out, 0, 0);
  return c;
}

interface Props {
  result: SliceAnalysis;
  /** Optional expert segmentation (white = tumour) on the same grid, drawn as an outline. */
  truthMaskUrl?: string;
}

type Layers = { slice: HTMLImageElement; mask: HTMLCanvasElement; cam: HTMLCanvasElement; truth: HTMLCanvasElement | null };

export function SliceCanvas({ result, truthMaskUrl }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [showMask, setShowMask] = useState(true);
  const [showCam, setShowCam] = useState(false);
  const [showRano, setShowRano] = useState(true);
  const [showTruth, setShowTruth] = useState(true);
  const [maskOpacity, setMaskOpacity] = useState(0.45);
  const [camOpacity, setCamOpacity] = useState(0.5);
  const [layers, setLayers] = useState<Layers | null>(null);
  const [loadError, setLoadError] = useState(false);
  const [w, h] = result.images.size;
  const { decision, prediction, measurements: m } = result;
  const rano = m.rano;

  useEffect(() => {
    let cancelled = false;
    setLayers(null);
    setLoadError(false);
    Promise.all([
      loadImage(result.images.slice_png),
      loadImage(result.images.mask_png),
      loadImage(result.images.cam_png),
      truthMaskUrl ? loadImage(truthMaskUrl).catch(() => null) : Promise.resolve(null),
    ])
      .then(([slice, mask, cam, truth]) => {
        if (cancelled) return;
        const prepared = prepareOverlays(mask, cam, w, h, cssVar('--seg-3', '#c6f36b'));
        const truthLayer = truth ? outline(truth, w, h, cssVar('--truth', '#4cc9f0')) : null;
        if (prepared) setLayers({ slice, mask: prepared.maskCanvas, cam: prepared.camCanvas, truth: truthLayer });
      })
      .catch(() => !cancelled && setLoadError(true));
    return () => {
      cancelled = true;
    };
  }, [result, w, h, truthMaskUrl]);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || !layers) return;
    const sx = RENDER / w, sy = RENDER / h;
    ctx.clearRect(0, 0, RENDER, RENDER);
    ctx.imageSmoothingEnabled = true;
    ctx.globalAlpha = 1;
    ctx.drawImage(layers.slice, 0, 0, RENDER, RENDER);
    if (showCam) {
      ctx.globalAlpha = camOpacity;
      ctx.drawImage(layers.cam, 0, 0, RENDER, RENDER);
    }
    if (showMask) {
      ctx.imageSmoothingEnabled = false;
      ctx.globalAlpha = maskOpacity;
      ctx.drawImage(layers.mask, 0, 0, RENDER, RENDER);
    }
    if (showTruth && layers.truth) {
      ctx.imageSmoothingEnabled = false;
      ctx.globalAlpha = 1;
      ctx.drawImage(layers.truth, 0, 0, RENDER, RENDER);
    }
    ctx.globalAlpha = 1;
    if (showRano && rano) {
      const line = (pts: [number, number][], color: string, dash: number[]) => {
        const [a, b] = pts;
        if (!a || !b) return;
        ctx.setLineDash(dash);
        ctx.lineWidth = 3;
        ctx.strokeStyle = 'rgba(0,0,0,0.65)';
        ctx.beginPath();
        ctx.moveTo(a[0] * sx, a[1] * sy);
        ctx.lineTo(b[0] * sx, b[1] * sy);
        ctx.stroke();
        ctx.lineWidth = 1.75;
        ctx.strokeStyle = color;
        ctx.stroke();
        ctx.setLineDash([]);
        for (const p of [a, b]) {
          ctx.beginPath();
          ctx.arc(p[0] * sx, p[1] * sy, 3.5, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
        }
      };
      line(rano.major_line, '#ffffff', []);
      line(rano.minor_line, '#ffd166', [6, 4]);
    }
  }, [layers, showMask, showCam, showRano, showTruth, maskOpacity, camOpacity, rano, w, h]);

  const desc = `MRI slice${showMask ? ', tumour mask shown' : ''}${showCam ? ', class-activation map shown' : ''}${
    showTruth && layers?.truth ? ', expert outline shown' : ''
  }${showRano && rano ? `, RANO calliper ${rano.major_mm} by ${rano.minor_mm} mm` : ''}.`;
  const active = [showMask && 'MASK', showCam && 'CAM', showTruth && layers?.truth && 'TRUTH', showRano && rano && 'RANO'].filter(Boolean);

  return (
    <div className="slice-view">
      <div className="slice-view__frame">
        {loadError ? (
          <p className="muted">The result images could not be displayed.</p>
        ) : (
          <canvas ref={ref} width={RENDER} height={RENDER} role="img" aria-label={desc} className="slice-view__canvas" />
        )}
        <div className="hud" aria-hidden="true">
          <span className="hud__corner hud__corner--tl" />
          <span className="hud__corner hud__corner--tr" />
          <span className="hud__corner hud__corner--bl" />
          <span className="hud__corner hud__corner--br" />
          <div className="hud__tl">
            SULCUS · 2D SLICE
            <br />
            {w} × {h} MODEL GRID
            {m.native_size && (
              <>
                <br />
                SOURCE {m.native_size[0]} × {m.native_size[1]}
              </>
            )}
          </div>
          <div className="hud__tr">
            {decision.accepted ? (
              <>
                PRED <b>{prediction.label.toUpperCase()}</b>
              </>
            ) : (
              <span className="warn">NO PREDICTION</span>
            )}
            <br />
            SET {'{'}
            {prediction.conformal_set.join(', ')}
            {'}'}
            <br />
            OOD {decision.ood.score.toFixed(0)} / {decision.ood.threshold.toFixed(0)}
          </div>
          <div className="hud__bl">
            AREA <b>{m.area_mm2.toFixed(0)} mm²</b>
            {rano && (
              <>
                <br />
                RANO {rano.major_mm.toFixed(1)} × {rano.minor_mm.toFixed(1)}
              </>
            )}
          </div>
          <div className="hud__br">
            PX {m.pixel_spacing_mm} MM{m.spacing_from_dicom ? ' (DICOM)' : ''}
            <br />
            {active.length ? active.join(' · ') : 'NO OVERLAYS'}
          </div>
        </div>
      </div>
      <fieldset className="overlay-controls">
        <legend>Overlays</legend>
        <div className="overlay-row">
          <label className="check">
            <input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} />
            <span className="swatch" style={{ background: 'var(--seg-3)' }} aria-hidden="true" /> Predicted tumour mask
          </label>
          <label className="range">
            <span className="visually-hidden">Mask opacity</span>
            <input type="range" min={0.1} max={1} step={0.05} value={maskOpacity} disabled={!showMask} onChange={(e) => setMaskOpacity(Number(e.target.value))} aria-label="Mask opacity" />
          </label>
        </div>
        {truthMaskUrl && (
          <div className="overlay-row">
            <label className="check">
              <input type="checkbox" checked={showTruth} onChange={(e) => setShowTruth(e.target.checked)} />
              <span className="swatch swatch--truth" aria-hidden="true" /> Expert outline (ground truth)
            </label>
          </div>
        )}
        <div className="overlay-row">
          <label className="check">
            <input type="checkbox" checked={showCam} onChange={(e) => setShowCam(e.target.checked)} />
            <span className="swatch swatch--cam" aria-hidden="true" /> Class-activation map
          </label>
          <label className="range">
            <span className="visually-hidden">CAM opacity</span>
            <input type="range" min={0.1} max={1} step={0.05} value={camOpacity} disabled={!showCam} onChange={(e) => setCamOpacity(Number(e.target.value))} aria-label="Class-activation map opacity" />
          </label>
        </div>
        <div className="overlay-row">
          <label className="check">
            <input type="checkbox" checked={showRano && !!rano} disabled={!rano} onChange={(e) => setShowRano(e.target.checked)} />
            <span className="swatch swatch--line" aria-hidden="true" /> RANO calliper lines {rano ? '' : '(no lesion measured)'}
          </label>
        </div>
        <p className="small faint" style={{ margin: 0 }}>
          Solid line: longest diameter. Dashed: perpendicular diameter. The class-activation map shows where the classifier looked; it is not a
          localisation of disease.
        </p>
      </fieldset>
    </div>
  );
}
