import { useEffect, useId, useRef, useState, type DragEvent, type FormEvent } from 'react';
import { SCAN_ACCEPT, takePendingFile, useDropTarget } from '../lib/liveDrop';
import { takeSharedFile } from '../lib/pwa';
import { api } from '../api/client';
import type { SliceAnalysis } from '../api/types';
import { SliceResult } from '../components/SliceResult';
import { ErrorBlock, Loading } from '../components/Status';
import { RunsOn, Provenance, type Ran } from '../components/RunsOn';
import { analyseOnDevice, canRunOnDevice, engineSupported, useEngine } from '../engine/client';
import { historyEnabled, saveAnalysis, type Where } from '../lib/workspace';
import { useTitle } from '../lib/useTitle';

const WHERE_KEY = 'sulcus.where';
function initialWhere(): Where {
  if (!engineSupported()) return 'server';
  try {
    return localStorage.getItem(WHERE_KEY) === 'server' ? 'server' : 'device';
  } catch {
    return 'device';
  }
}

const SAMPLES = [
  { file: 'glioma_sample.png', label: 'Glioma' },
  { file: 'meningioma_sample.png', label: 'Meningioma' },
  { file: 'pituitary_sample.png', label: 'Pituitary' },
  { file: 'corrupted_ood_sample.png', label: 'Corrupted (OOD test)' },
] as const;

const ACCEPT = SCAN_ACCEPT;
const sampleUrl = (f: string) => `${import.meta.env.BASE_URL}samples/${f}`;

interface Selected {
  blob: Blob;
  name: string;
  previewUrl: string | null; // null for formats the browser cannot preview (DICOM, NIfTI, MAT)
  source: 'sample' | 'upload';
}

export default function Slice() {
  useTitle('Slice analysis');
  const [selected, setSelected] = useState<Selected | null>(null);
  const [spacing, setSpacing] = useState('');
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<SliceAnalysis | null>(null);
  const [ran, setRan] = useState<Ran | null>(null);
  const [where, setWhereState] = useState<Where>(initialWhere);
  const [consent, setConsent] = useState<Selected | null>(null);
  const [savedId, setSavedId] = useState<string | null>(null);
  const engine = useEngine();
  const setWhere = (w: Where) => {
    setWhereState(w);
    try {
      localStorage.setItem(WHERE_KEY, w);
    } catch {
      // private mode: the choice lasts for this page
    }
  };
  const fileRef = useRef<HTMLInputElement>(null);
  const resultRef = useRef<HTMLDivElement>(null);
  const spacingId = useId();

  useEffect(() => () => {
    if (selected?.previewUrl && selected.source === 'upload') URL.revokeObjectURL(selected.previewUrl);
  }, [selected]);

  const choose = (s: Selected) => {
    setSelected(s);
    setResult(null);
    setError(null);
  };

  /**
   * Runs where the user chose. On-device runs never send the image. A file the browser cannot decode (DICOM, NIfTI,
   * MAT) is only uploaded after the user agrees; the opening sample may use the server so a first visit does not
   * download the model unasked.
   */
  const run = async (sel: Selected, focus = true, opts: { serverOk?: boolean; auto?: boolean } = {}) => {
    const onDevice =
      where === 'device' && engineSupported() && canRunOnDevice({ name: sel.name, type: sel.blob.type }) && !(opts.auto && engine.status !== 'ready');
    if (!onDevice && where === 'device' && sel.source === 'upload' && !opts.serverOk) {
      setConsent(sel);
      setResult(null);
      return;
    }
    setConsent(null);
    setBusy(true);
    setError(null);
    setResult(null);
    setSavedId(null);
    const t0 = performance.now();
    try {
      let r: SliceAnalysis;
      let info: Ran;
      if (onDevice) {
        const out = await analyseOnDevice(sel.blob, { pixelSpacingMm: spacingNum ?? 0.8 });
        r = out.result;
        info = { where: 'device', ms: performance.now() - t0, timings: out.timings, threads: out.info.threads };
      } else {
        r = await api.analyzeSlice(sel.blob, sel.name, spacingNum);
        info = { where: 'server', ms: performance.now() - t0 };
      }
      setRan(info);
      setResult(r);
      if (sel.source === 'upload' && historyEnabled()) {
        saveAnalysis({ name: sel.name, where: info.where, ms: Math.round(info.ms), result: r }).then(
          (rec) => setSavedId(rec.id),
          () => undefined, // storage full or blocked: the result is still on screen
        );
      }
      if (focus) requestAnimationFrame(() => resultRef.current?.focus());
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  // A sample is a known, anonymised test slice, so picking one runs it straight away.
  const pickSample = async (file: string, focus = true) => {
    setError(null);
    try {
      const res = await fetch(sampleUrl(file));
      if (!res.ok) throw new Error('Sample image could not be loaded.');
      const sel: Selected = { blob: await res.blob(), name: file, previewUrl: sampleUrl(file), source: 'sample' };
      choose(sel);
      await run(sel, focus, { auto: !focus });
    } catch (e) {
      setError(e);
    }
  };

  // Open on a worked example instead of an empty viewport (skipped with ?blank).
  const opened = useRef(false);
  useEffect(() => {
    if (opened.current) return;
    opened.current = true;
    const params = new URLSearchParams(window.location.search);
    const dropped = takePendingFile(); // dropped on another page, which sent it here
    if (dropped) {
      const sel = fromFile(dropped);
      choose(sel);
      void run(sel);
    } else if (params.has('shared')) {
      // Shared to the installed app from another app (the service worker parked it).
      window.history.replaceState(window.history.state, '', window.location.pathname);
      void takeSharedFile().then((f) => {
        if (!f) return void pickSample(SAMPLES[0].file, false);
        const sel = fromFile(f);
        choose(sel);
        void run(sel);
      });
    } else if (!params.has('blank')) void pickSample(SAMPLES[0].file, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const fromFile = (f: File): Selected => {
    const previewable = /^image\/(png|jpe?g)$/.test(f.type);
    return { blob: f, name: f.name, previewUrl: previewable ? URL.createObjectURL(f) : null, source: 'upload' };
  };
  const onFile = (f: File | undefined) => {
    if (!f) return;
    choose(fromFile(f));
  };
  // A scan dropped or pasted anywhere on this page runs straight away.
  useDropTarget((f) => {
    const sel = fromFile(f);
    choose(sel);
    void run(sel);
  });

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    onFile(e.dataTransfer.files?.[0]);
  };

  const spacingNum = spacing.trim() === '' ? undefined : Number(spacing);
  const spacingInvalid = spacingNum !== undefined && !(Number.isFinite(spacingNum) && spacingNum > 0 && spacingNum < 5);

  const analyze = async (e: FormEvent) => {
    e.preventDefault();
    if (!selected || spacingInvalid) return;
    await run(selected);
  };

  return (
    <div className="page">
      <header className="page-head page-head--row">
        <div>
          <p className="eyebrow">Workbench</p>
          <h1>Slice analysis</h1>
          <p className="lede" style={{ margin: 0 }}>
            One 2D contrast-enhanced T1 slice in. A three-class estimate, a tumour mask, RANO diameters and an explicit decision to answer or
            abstain out.
          </p>
        </div>
      </header>

      <div className="workbench">
        <aside className="workbench__side">
          <form className="slice-form panel" onSubmit={analyze}>
            <fieldset className="samples">
              <legend>1 · Choose an image</legend>
              <label
                data-own-drop
                className={`dropzone ${over ? 'is-over' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setOver(true);
                }}
                onDragLeave={() => setOver(false)}
                onDrop={onDrop}
              >
                <svg className="dropzone__icon" width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
                  <path d="M14 18V5m0 0-5 5m5-5 5 5M5 19v3a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-3" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
                <span>
                  <strong>Drop a slice</strong> or browse
                </span>
                <span className="small faint">PNG · JPG · DICOM · NIfTI · MAT</span>
                <input ref={fileRef} className="visually-hidden" type="file" accept={ACCEPT} onChange={(e) => onFile(e.target.files?.[0])} aria-label="Upload a slice" />
              </label>
              <div className="upload-row">
                <span className="small faint">or try a sample</span>
              </div>
              <div className="sample-grid" style={{ marginTop: 8 }}>
                {SAMPLES.map((s) => {
                  const active = selected?.source === 'sample' && selected.name === s.file;
                  return (
                    <button
                      key={s.file}
                      type="button"
                      className={`sample ${active ? 'is-active' : ''}`}
                      aria-pressed={active}
                      disabled={busy}
                      onClick={() => void pickSample(s.file)}
                      title={s.label}
                    >
                      <img src={sampleUrl(s.file)} alt="" width={72} height={72} loading="lazy" />
                      <span>{s.label.replace(' (OOD test)', '')}</span>
                    </button>
                  );
                })}
              </div>
              <p className="small faint" style={{ margin: '10px 0 0' }}>
                The three tumour samples are held-out test slices the model never trained on, each a typical case for its
                class (median outline quality; <a href={sampleUrl('samples.json')}>provenance</a>). The corrupted sample is
                there to show the model refusing. Use anonymised
                images only.
              </p>
            </fieldset>

            <fieldset>
              <legend>2 · Options</legend>
              <div className="field field--inline">
                <label htmlFor={spacingId}>Pixel spacing (mm)</label>
                <input
                  id={spacingId}
                  type="number"
                  inputMode="decimal"
                  min={0.05}
                  max={5}
                  step={0.01}
                  placeholder="0.8"
                  value={spacing}
                  onChange={(e) => setSpacing(e.target.value)}
                  aria-invalid={spacingInvalid}
                  aria-describedby={`${spacingId}-hint`}
                />
                <span id={`${spacingId}-hint`} className="small faint">
                  {spacingInvalid ? 'Enter a value between 0.05 and 5 mm.' : 'Used for mm measurements. DICOM files supply their own spacing.'}
                </span>
              </div>
            </fieldset>

            <fieldset>
              <legend>3 · Where it runs</legend>
              <RunsOn where={where} onChange={setWhere} supported={engineSupported()} />
            </fieldset>

            <div className="slice-form__submit">
              {selected && (
                <div className="selected">
                  {selected.previewUrl ? <img src={selected.previewUrl} alt="" width={40} height={40} /> : <span className="selected__ph" aria-hidden="true">?</span>}
                  <span>
                    Selected: <strong>{selected.name}</strong>
                  </span>
                </div>
              )}
              <button type="submit" className="btn btn--primary btn--large" disabled={!selected || busy || spacingInvalid}>
                {busy ? 'Analysing…' : 'Analyse slice'}
              </button>
            </div>
          </form>
        </aside>

        <div ref={resultRef} tabIndex={-1} className="result-region" aria-live="polite">
          {error != null && <ErrorBlock error={error} />}
          {consent ? (
            <section className="consent panel" aria-labelledby="consent-title">
              <p className="eyebrow">Needs the server</p>
              <h2 id="consent-title">Send {consent.name} to the server?</h2>
              <p>
                Your browser cannot read this format, so it cannot be analysed on this device. If you send it, it goes over HTTPS, is
                analysed in memory and discarded. Nothing is stored; only the predicted label and the decision are logged.
              </p>
              {/\.dcm$/i.test(consent.name) && (
                <p className="consent__warn">
                  DICOM headers can hold names, IDs and dates. Send only files you are allowed to share, ideally anonymised.
                </p>
              )}
              <div className="consent__actions">
                <button type="button" className="btn btn--primary" onClick={() => void run(consent, true, { serverOk: true })}>
                  Send to server
                </button>
                <button type="button" className="btn btn--ghost" onClick={() => setConsent(null)}>
                  Cancel
                </button>
              </div>
            </section>
          ) : result ? (
            <>
              {ran && <Provenance ran={ran} savedId={savedId} />}
              <SliceResult result={result} />
            </>
          ) : (
            <div className="result-placeholder">
              {selected?.previewUrl && <img className="result-placeholder__img" src={selected.previewUrl} alt="" />}
              {busy ? (
                <div>
                  <span className="crosshair" aria-hidden="true" />
                  <Loading
                    label={
                      engine.status === 'loading' && where === 'device'
                        ? engine.total
                          ? `Downloading the on-device model… ${Math.round((100 * engine.loaded) / engine.total)}%`
                          : 'Starting the on-device model…'
                        : 'Running the slice model…'
                    }
                  />
                </div>
              ) : (
                <div>
                  <span className="crosshair" aria-hidden="true" />
                  <p>{selected ? 'Ready. Press “Analyse slice” to run the model.' : 'Choose a sample or drop a slice to begin. The viewport, decision and measurements appear here.'}</p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
