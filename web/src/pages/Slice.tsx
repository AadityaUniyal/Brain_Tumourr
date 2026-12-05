import { useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { api } from '../api/client';
import type { SliceAnalysis } from '../api/types';
import { SliceResult } from '../components/SliceResult';
import { ErrorBlock, Loading } from '../components/Status';
import { useTitle } from '../lib/useTitle';

const SAMPLES = [
  { file: 'glioma_sample.png', label: 'Glioma' },
  { file: 'meningioma_sample.png', label: 'Meningioma' },
  { file: 'pituitary_sample.png', label: 'Pituitary' },
  { file: 'corrupted_ood_sample.png', label: 'Corrupted (OOD test)' },
] as const;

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
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<SliceAnalysis | null>(null);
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

  const pickSample = async (file: string) => {
    setError(null);
    try {
      const res = await fetch(sampleUrl(file));
      if (!res.ok) throw new Error('Sample image could not be loaded.');
      choose({ blob: await res.blob(), name: file, previewUrl: sampleUrl(file), source: 'sample' });
    } catch (e) {
      setError(e);
    }
  };

  const onFile = (f: File | undefined) => {
    if (!f) return;
    const previewable = /^image\/(png|jpe?g)$/.test(f.type);
    choose({ blob: f, name: f.name, previewUrl: previewable ? URL.createObjectURL(f) : null, source: 'upload' });
  };

  const spacingNum = spacing.trim() === '' ? undefined : Number(spacing);
  const spacingInvalid = spacingNum !== undefined && !(Number.isFinite(spacingNum) && spacingNum > 0 && spacingNum < 5);

  const analyze = async (e: FormEvent) => {
    e.preventDefault();
    if (!selected || spacingInvalid) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const r = await api.analyzeSlice(selected.blob, selected.name, spacingNum);
      setResult(r);
      requestAnimationFrame(() => resultRef.current?.focus());
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <header className="page-head">
        <h1>Slice analysis</h1>
        <p className="lede">
          One 2D contrast-enhanced T1 slice in, a three-class estimate (meningioma, glioma, pituitary) out, with a tumour mask,
          diameters and an explicit decision to answer or abstain.
        </p>
      </header>

      <form className="slice-form panel" onSubmit={analyze}>
        <fieldset className="samples">
          <legend>1. Choose an image</legend>
          <div className="sample-grid">
            {SAMPLES.map((s) => {
              const active = selected?.source === 'sample' && selected.name === s.file;
              return (
                <button
                  key={s.file}
                  type="button"
                  className={`sample ${active ? 'is-active' : ''}`}
                  aria-pressed={active}
                  onClick={() => void pickSample(s.file)}
                >
                  <img src={sampleUrl(s.file)} alt="" width={96} height={96} loading="lazy" />
                  <span>{s.label}</span>
                </button>
              );
            })}
          </div>
          <div className="upload-row">
            <span className="muted">or</span>
            <label className="btn btn--small file-btn">
              Upload a slice…
              <input
                ref={fileRef}
                className="visually-hidden"
                type="file"
                accept=".png,.jpg,.jpeg,.dcm,.nii,.nii.gz,.mat,image/png,image/jpeg,application/dicom"
                onChange={(e) => onFile(e.target.files?.[0])}
              />
            </label>
            <span className="small muted">PNG, JPG, DICOM, NIfTI slice or MAT. Use anonymised images only.</span>
          </div>
        </fieldset>

        <fieldset>
          <legend>2. Options</legend>
          <div className="field field--inline">
            <label htmlFor={spacingId}>Pixel spacing (mm)</label>
            <input
              id={spacingId}
              type="number"
              inputMode="decimal"
              min={0.05}
              max={5}
              step={0.01}
              placeholder="0.8 (default)"
              value={spacing}
              onChange={(e) => setSpacing(e.target.value)}
              aria-invalid={spacingInvalid}
              aria-describedby={`${spacingId}-hint`}
            />
            <span id={`${spacingId}-hint`} className="small muted">
              {spacingInvalid ? 'Enter a value between 0.05 and 5 mm.' : 'Used for mm measurements. DICOM files supply their own spacing.'}
            </span>
          </div>
        </fieldset>

        <div className="slice-form__submit">
          {selected && (
            <div className="selected">
              {selected.previewUrl ? <img src={selected.previewUrl} alt="" width={48} height={48} /> : <span className="selected__ph" aria-hidden="true">?</span>}
              <span>
                Selected: <strong>{selected.name}</strong>
              </span>
            </div>
          )}
          <button type="submit" className="btn btn--primary" disabled={!selected || busy || spacingInvalid}>
            {busy ? 'Analysing…' : '3. Analyse slice'}
          </button>
        </div>
      </form>

      <div ref={resultRef} tabIndex={-1} className="result-region" aria-live="polite">
        {busy && <Loading label="Running the slice model…" />}
        {error != null && <ErrorBlock error={error} />}
        {result && <SliceResult result={result} />}
      </div>
    </div>
  );
}
