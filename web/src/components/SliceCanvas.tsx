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
  return m ? [parseInt(m[1] ?? '0', 16), parseInt(m[2] ?? '0', 16), parseInt(m[3] ?? '0', 16)] : [42, 143, 134];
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
 * ASSUMPTION: mask_png is a single-channel or RGB(A) image where non-zero (bright) pixels are tumour;
 * cam_png may be an already colour-mapped heatmap or a grayscale map (we colour-map grayscale ourselves).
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

interface Props {
  result: SliceAnalysis;
}

export function SliceCanvas({ result }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [showMask, setShowMask] = useState(true);
  const [showCam, setShowCam] = useState(false);
  const [showRano, setShowRano] = useState(true);
  const [maskOpacity, setMaskOpacity] = useState(0.45);
  const [camOpacity, setCamOpacity] = useState(0.5);
  const [layers, setLayers] = useState<{ slice: HTMLImageElement; mask: HTMLCanvasElement; cam: HTMLCanvasElement } | null>(null);
  const [loadError, setLoadError] = useState(false);
  const [w, h] = result.images.size;
  const rano = result.measurements.rano;

  useEffect(() => {
    let cancelled = false;
    setLayers(null);
    setLoadError(false);
    Promise.all([loadImage(result.images.slice_png), loadImage(result.images.mask_png), loadImage(result.images.cam_png)])
      .then(([slice, mask, cam]) => {
        if (cancelled) return;
        const prepared = prepareOverlays(mask, cam, w, h, cssVar('--seg-3', '#2a8f86'));
        if (prepared) setLayers({ slice, mask: prepared.maskCanvas, cam: prepared.camCanvas });
      })
      .catch(() => !cancelled && setLoadError(true));
    return () => {
      cancelled = true;
    };
  }, [result, w, h]);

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
  }, [layers, showMask, showCam, showRano, maskOpacity, camOpacity, rano, w, h]);

  const desc = `MRI slice${showMask ? ', tumour mask shown' : ''}${showCam ? ', class-activation map shown' : ''}${
    showRano && rano ? `, RANO calliper ${rano.major_mm} by ${rano.minor_mm} mm` : ''
  }.`;

  return (
    <div className="slice-view">
      <div className="slice-view__frame">
        {loadError ? (
          <p className="muted">The result images could not be displayed.</p>
        ) : (
          <canvas ref={ref} width={RENDER} height={RENDER} role="img" aria-label={desc} className="slice-view__canvas" />
        )}
      </div>
      <fieldset className="overlay-controls">
        <legend>Overlays</legend>
        <div className="overlay-row">
          <label className="check">
            <input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} />
            <span className="swatch" style={{ background: 'var(--seg-3)' }} aria-hidden="true" /> Tumour mask
          </label>
          <label className="range">
            <span className="visually-hidden">Mask opacity</span>
            <input type="range" min={0.1} max={1} step={0.05} value={maskOpacity} disabled={!showMask} onChange={(e) => setMaskOpacity(Number(e.target.value))} aria-label="Mask opacity" />
          </label>
        </div>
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
        <p className="small muted">
          Solid line: longest diameter. Dashed: perpendicular diameter. The class-activation map shows where the classifier
          looked; it is not a localisation of disease.
        </p>
      </fieldset>
    </div>
  );
}
