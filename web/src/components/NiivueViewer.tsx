import { Niivue, SLICE_TYPE } from '@niivue/niivue';
import { useEffect, useRef, useState } from 'react';
import type { CaseDetail } from '../api/types';

const SEQ_LABEL: Record<string, string> = { t1: 'T1', t1ce: 'T1 + contrast', t2: 'T2', flair: 'FLAIR' };
const VIEWS: { key: SLICE_TYPE; label: string }[] = [
  { key: SLICE_TYPE.MULTIPLANAR, label: 'All planes' },
  { key: SLICE_TYPE.AXIAL, label: 'Axial' },
  { key: SLICE_TYPE.CORONAL, label: 'Coronal' },
  { key: SLICE_TYPE.SAGITTAL, label: 'Sagittal' },
  { key: SLICE_TYPE.RENDER, label: '3D' },
];

function cssColor(name: string): [number, number, number] {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const m = v.match(/^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i);
  return m ? [parseInt(m[1]!, 16), parseInt(m[2]!, 16), parseInt(m[3]!, 16)] : [200, 200, 200];
}

function labelColormap(labels: Record<string, string>, visible: Record<string, boolean>) {
  const keys = Object.keys(labels).map(Number).sort((a, b) => a - b);
  const R = [0], G = [0], B = [0], A = [0], I = [0];
  const names = ['background'];
  for (const k of keys) {
    const [r, g, b] = cssColor(`--seg-${k}`);
    R.push(r);
    G.push(g);
    B.push(b);
    A.push(visible[String(k)] === false ? 0 : 255);
    I.push(k);
    names.push(labels[String(k)] ?? `label ${k}`);
  }
  return { R, G, B, A, I, labels: names };
}

export function NiivueViewer({ detail }: { detail: CaseDetail }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const nvRef = useRef<Niivue | null>(null);
  const attachedRef = useRef<Promise<unknown> | null>(null);
  const [seq, setSeq] = useState<string>(() => detail.volumes.find((v) => v.name === 't1ce')?.name ?? detail.volumes[0]?.name ?? '');
  const [view, setView] = useState<SLICE_TYPE>(SLICE_TYPE.MULTIPLANAR);
  const [visible, setVisible] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(Object.keys(detail.segmentation.labels).map((k) => [k, true])),
  );
  const [segOpacity, setSegOpacity] = useState(0.55);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [glError, setGlError] = useState<string | null>(null);
  // Latest UI settings, read when a (re)load finishes.
  const visibleRef = useRef(visible);
  const segOpacityRef = useRef(segOpacity);
  const viewRef = useRef(view);
  visibleRef.current = visible;
  segOpacityRef.current = segOpacity;
  viewRef.current = view;

  // Create the Niivue instance once.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dark = getComputedStyle(document.documentElement).colorScheme.includes('dark');
    const nv = new Niivue({
      backColor: dark ? [0.05, 0.07, 0.09, 1] : [0.08, 0.1, 0.12, 1],
      show3Dcrosshair: true,
      isColorbar: false,
      dragAndDropEnabled: false,
      loadingText: '',
      crosshairColor: [0.95, 0.65, 0.35, 0.7],
      crosshairWidth: 1,
      crosshairWidthUnit: 'mm',
    });
    nvRef.current = nv;
    if (import.meta.env.DEV) (window as unknown as { __sulcusNv?: Niivue }).__sulcusNv = nv; // dev-only debugging handle
    attachedRef.current = nv.attachToCanvas(canvas).catch((e: unknown) => {
      setGlError(e instanceof Error ? e.message : 'WebGL2 is not available in this browser.');
      setStatus('error');
      throw e;
    });
    attachedRef.current.catch(() => undefined); // handled above; avoid an unhandled-rejection warning
    return () => {
      try {
        nv.cleanup();
      } catch {
        /* ignore */
      }
      nvRef.current = null;
      attachedRef.current = null;
    };
  }, []);

  // (Re)load the selected sequence with the segmentation on top. Loads are chained on one promise per Niivue
  // instance so two loadVolumes calls never overlap (overlapping calls append duplicate volumes).
  useEffect(() => {
    const nv = nvRef.current;
    const chain = attachedRef.current;
    const vol = detail.volumes.find((v) => v.name === seq);
    if (!nv || !chain || !vol) return;
    let cancelled = false;
    setStatus('loading');
    const next = chain
      .then(async () => {
        if (cancelled || nvRef.current !== nv) return;
        await nv.loadVolumes([
          { url: vol.url, name: `${vol.name}.nii.gz`, colormap: 'gray' },
          { url: detail.segmentation.url, name: 'seg.nii.gz', opacity: segOpacityRef.current },
        ]);
        if (cancelled || nvRef.current !== nv) return;
        const seg = nv.volumes[1];
        if (seg) {
          seg.setColormapLabel(labelColormap(detail.segmentation.labels, visibleRef.current));
          nv.setOpacity(1, segOpacityRef.current);
        }
        nv.setSliceType(viewRef.current);
        nv.updateGLVolume();
        setStatus('ready');
      })
      .catch(() => {
        if (!cancelled) setStatus('error');
      });
    attachedRef.current = next;
    return () => {
      cancelled = true;
    };
  }, [seq, detail]);

  useEffect(() => {
    const nv = nvRef.current;
    const seg = nv?.volumes[1];
    if (!nv || !seg || status !== 'ready') return;
    seg.setColormapLabel(labelColormap(detail.segmentation.labels, visible));
    nv.updateGLVolume();
  }, [visible, detail, status]);

  useEffect(() => {
    const nv = nvRef.current;
    if (nv && status === 'ready' && nv.volumes[1]) nv.setOpacity(1, segOpacity);
  }, [segOpacity, status]);

  useEffect(() => {
    const nv = nvRef.current;
    if (nv && status === 'ready') nv.setSliceType(view);
  }, [view, status]);

  return (
    <div className="viewer">
      <div className="viewer__toolbar" role="toolbar" aria-label="Viewer controls">
        <div className="segmented" role="radiogroup" aria-label="MRI sequence">
          {detail.volumes.map((v) => (
            <button key={v.name} type="button" role="radio" aria-checked={seq === v.name} className={seq === v.name ? 'is-active' : ''} onClick={() => setSeq(v.name)}>
              {SEQ_LABEL[v.name] ?? v.name}
            </button>
          ))}
        </div>
        <div className="segmented" role="radiogroup" aria-label="View">
          {VIEWS.map((v) => (
            <button key={v.key} type="button" role="radio" aria-checked={view === v.key} className={view === v.key ? 'is-active' : ''} onClick={() => setView(v.key)}>
              {v.label}
            </button>
          ))}
        </div>
      </div>
      <div className="viewer__stage">
        <canvas ref={canvasRef} className="viewer__canvas" aria-label={`MRI viewer showing ${SEQ_LABEL[seq] ?? seq} with segmentation overlay`} />
        {status === 'loading' && !glError && <p className="viewer__overlay" role="status">Loading volumes…</p>}
        {status === 'error' && (
          <p className="viewer__overlay viewer__overlay--error" role="alert">
            {glError ?? 'The volumes could not be loaded.'}
          </p>
        )}
      </div>
      <fieldset className="overlay-controls">
        <legend>Segmentation</legend>
        <div className="label-toggles">
          {Object.entries(detail.segmentation.labels).map(([k, name]) => (
            <label key={k} className="check">
              <input type="checkbox" checked={visible[k] !== false} onChange={(e) => setVisible((s) => ({ ...s, [k]: e.target.checked }))} />
              <span className="swatch" style={{ background: `var(--seg-${k})` }} aria-hidden="true" /> {name}
            </label>
          ))}
        </div>
        <label className="range">
          Overlay opacity
          <input type="range" min={0} max={1} step={0.05} value={segOpacity} onChange={(e) => setSegOpacity(Number(e.target.value))} />
          <span className="num">{Math.round(segOpacity * 100)}%</span>
        </label>
        <p className="small muted">Drag in the viewer to move the crosshair; scroll to change slice. Right-drag adjusts contrast.</p>
      </fieldset>
    </div>
  );
}
