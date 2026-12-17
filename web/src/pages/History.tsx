import { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router';
import { SliceResult } from '../components/SliceResult';
import { ErrorBlock, Loading } from '../components/Status';
import { pct, shortHash } from '../lib/format';
import { composeOverlay, download, downloadJson } from '../lib/overlay';
import { useTitle } from '../lib/useTitle';
import {
  clearAnalyses,
  deleteAnalysis,
  getAnalysis,
  historyEnabled,
  setHistoryEnabled,
  updateNote,
  useHistory,
  type SavedAnalysis,
} from '../lib/workspace';

const when = (t: number) =>
  new Date(t).toLocaleString(undefined, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });

function Verdict({ a }: { a: SavedAnalysis }) {
  const p = a.result.prediction;
  return a.result.decision.accepted ? (
    <span className="verdict verdict--answer">
      {p.label} <span className="mono">{pct(p.probabilities[p.label] ?? 0)}</span>
    </span>
  ) : (
    <span className="verdict verdict--abstain">Abstained</span>
  );
}

function useSaved(id: string | undefined) {
  const [state, setState] = useState<{ a: SavedAnalysis | null; loading: boolean; error: unknown }>({ a: null, loading: true, error: null });
  useEffect(() => {
    let live = true;
    if (!id) return;
    getAnalysis(id).then(
      (a) => live && setState({ a, loading: false, error: null }),
      (error: unknown) => live && setState({ a: null, loading: false, error }),
    );
    return () => {
      live = false;
    };
  }, [id]);
  return state;
}

export function HistoryList() {
  useTitle('History');
  const { items, error } = useHistory();
  const [on, setOn] = useState(historyEnabled);
  const [confirming, setConfirming] = useState(false);

  return (
    <div className="page">
      <header className="page-head">
        <p className="eyebrow">On this device only</p>
        <h1>History</h1>
        <p className="lede">
          Your analyses, kept in this browser's storage. They are not uploaded, not synced and not visible to anyone else. Clearing
          your browser data or pressing “Erase everything” removes them.
        </p>
      </header>

      <div className="history-bar panel">
        <label className="switch">
          <input
            type="checkbox"
            checked={on}
            onChange={(e) => {
              setOn(e.target.checked);
              setHistoryEnabled(e.target.checked);
            }}
          />
          <span>Keep new analyses of my own scans here</span>
        </label>
        {items && items.length > 0 &&
          (confirming ? (
            <span className="history-bar__confirm">
              Erase {items.length} {items.length === 1 ? 'analysis' : 'analyses'}? This cannot be undone.
              <button type="button" className="btn btn--small btn--danger" onClick={() => void clearAnalyses().then(() => setConfirming(false))}>
                Erase
              </button>
              <button type="button" className="btn btn--small btn--ghost" onClick={() => setConfirming(false)}>
                Keep
              </button>
            </span>
          ) : (
            <button type="button" className="btn btn--small btn--ghost" onClick={() => setConfirming(true)}>
              Erase everything
            </button>
          ))}
      </div>

      {error != null && <ErrorBlock error={error} />}
      {!items && !error && <Loading label="Reading on-device storage…" />}
      {items && items.length === 0 && (
        <div className="empty panel">
          <p>
            Nothing here yet. Analyse one of your own slices in <Link to="/slice">Slice analysis</Link> and it appears here. Samples
            are not saved.
          </p>
        </div>
      )}
      {items && items.length > 0 && (
        <ul className="history-grid" aria-label="Saved analyses">
          {items.map((a) => (
            <li key={a.id}>
              <Link to={`/history/${a.id}`} className="history-card" viewTransition>
                <img src={a.result.images.slice_png} alt="" width={256} height={256} loading="lazy" />
                <span className="history-card__body">
                  <Verdict a={a} />
                  <span className="history-card__name" title={a.name}>
                    {a.name}
                  </span>
                  <span className="small faint">
                    {when(a.createdAt)} · {a.where === 'device' ? 'on device' : 'server'}
                  </span>
                  {a.note && <span className="history-card__note small">{a.note}</span>}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function HistoryDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const { a, loading, error } = useSaved(id);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useTitle(a ? a.name : 'History');

  if (loading) return <div className="page"><Loading /></div>;
  if (error != null) return <div className="page"><ErrorBlock error={error} /></div>;
  if (!a)
    return (
      <div className="page">
        <h1>Not on this device</h1>
        <p>This analysis is not in this browser's history. It may have been erased, or saved in another browser.</p>
        <Link to="/history">Back to history</Link>
      </div>
    );

  const base = a.name.replace(/\.[^.]+$/, '') || 'slice';
  const value = note ?? a.note;

  return (
    <div className="page">
      <header className="page-head page-head--row">
        <div>
          <p className="eyebrow">
            <Link to="/history">History</Link> · {when(a.createdAt)} · {a.where === 'device' ? 'ran on this device' : 'ran on the server'}
          </p>
          <h1 className="history-title">{a.name}</h1>
        </div>
        <div className="history-actions">
          <Link className="btn btn--primary" to={`/history/${a.id}/report`}>
            Printable report
          </Link>
          <button
            type="button"
            className="btn"
            disabled={busy}
            onClick={async () => {
              setBusy(true);
              const url = await composeOverlay(a.result).catch(() => null);
              setBusy(false);
              if (url) download(url, `${base}_sulcus_overlay.png`);
            }}
          >
            Overlay PNG
          </button>
          <button type="button" className="btn" onClick={() => download(a.result.images.mask_png, `${base}_sulcus_mask.png`)}>
            Mask PNG
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => downloadJson({ name: a.name, created: new Date(a.createdAt).toISOString(), where: a.where, note: a.note, ...a.result, images: undefined }, `${base}_sulcus.json`)}
          >
            JSON
          </button>
          <button
            type="button"
            className="btn btn--ghost btn--danger-text"
            onClick={() => void deleteAnalysis(a.id).then(() => navigate('/history', { viewTransition: true }))}
          >
            Delete
          </button>
        </div>
      </header>

      <div className="field history-note">
        <label htmlFor="note">Note (stays on this device)</label>
        <textarea
          id="note"
          rows={2}
          value={value}
          placeholder="e.g. series 7, slice 12; compare with March scan"
          onChange={(e) => setNote(e.target.value)}
          onBlur={() => note !== null && note !== a.note && void updateNote(a.id, note)}
        />
      </div>
      <SliceResult result={a.result} />
    </div>
  );
}

export function HistoryReport() {
  const { id } = useParams();
  const { a, loading, error } = useSaved(id);
  const [overlay, setOverlay] = useState<string | null>(null);
  useTitle(a ? `Report · ${a.name}` : 'Report');
  useEffect(() => {
    if (a) void composeOverlay(a.result, 2).then(setOverlay, () => setOverlay(null));
  }, [a]);

  if (loading) return <div className="page"><Loading /></div>;
  if (error != null) return <div className="page"><ErrorBlock error={error} /></div>;
  if (!a) return <div className="page"><p>Not on this device. <Link to="/history">Back to history</Link></p></div>;

  const r = a.result;
  const m = r.measurements;
  const probs = Object.entries(r.prediction.probabilities).sort((x, y) => y[1] - x[1]);
  return (
    <div className="page report-page">
      <div className="report-tools no-print">
        <Link to={`/history/${a.id}`}>← Back</Link>
        <button type="button" className="btn btn--primary" onClick={() => window.print()}>
          Print or save as PDF
        </button>
      </div>
      <article className="rpt" aria-label="Analysis report">
        <header className="rpt__head">
          <div>
            <p className="rpt__brand">Sulcus · slice analysis report</p>
            <h1>{a.name}</h1>
            <p className="rpt__meta">
              {new Date(a.createdAt).toLocaleString()} · {a.where === 'device' ? 'Computed on the user’s device (int8 model); the image was not uploaded' : 'Computed on the Sulcus server (fp32 model); the image was not stored'}
            </p>
          </div>
          <p className="rpt__warn">Research prototype. Not a medical device. Not for diagnosis or treatment decisions.</p>
        </header>

        <section className="rpt__grid">
          <figure>
            {overlay ? <img src={overlay} alt="Slice with predicted tumour outline and RANO lines" /> : <img src={r.images.slice_png} alt="Slice" />}
            <figcaption>Predicted outline (green), RANO major (white) and minor (blue) axes. Model grid {r.images.size.join(' × ')} px.</figcaption>
          </figure>
          <div>
            <h2>{r.decision.accepted ? `Answer: ${r.prediction.label}` : 'Abstained: no answer offered'}</h2>
            {!r.decision.accepted && <p>Reasons: {r.decision.reasons.join('; ')}.</p>}
            <table className="rpt__table">
              <caption>Calibrated class probabilities</caption>
              <tbody>
                {probs.map(([k, v]) => (
                  <tr key={k}>
                    <th scope="row">{k}{r.prediction.conformal_set.includes(k) ? ' (in set)' : ''}</th>
                    <td>{pct(v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="small">
              95% conformal set: {'{ '}{r.prediction.conformal_set.join(', ')}{' }'}. Input familiarity: Mahalanobis {r.decision.ood.score} against a
              threshold of {r.decision.ood.threshold} ({r.decision.ood.is_ood ? 'unfamiliar' : 'familiar'}).
            </p>
            <table className="rpt__table">
              <caption>Measurements (depend on correct pixel spacing)</caption>
              <tbody>
                <tr><th scope="row">Pixel spacing</th><td>{m.pixel_spacing_mm} mm {m.spacing_from_dicom ? '(DICOM)' : '(entered or default)'}</td></tr>
                <tr><th scope="row">Mask area</th><td>{m.area_mm2.toFixed(1)} mm²</td></tr>
                <tr><th scope="row">RANO diameters</th><td>{m.rano ? `${m.rano.major_mm.toFixed(1)} × ${m.rano.minor_mm.toFixed(1)} mm` : 'no lesion in mask'}</td></tr>
                {m.rano && <tr><th scope="row">Bidimensional product</th><td>{m.rano.product_cm2.toFixed(2)} cm²</td></tr>}
              </tbody>
            </table>
            {a.note && (
              <p>
                <strong>Note:</strong> {a.note}
              </p>
            )}
          </div>
        </section>

        <footer className="rpt__foot small">
          <p>
            Model {r.model.model_id} · {shortHash(r.model.sha256)}. Trained and tested on one public dataset (Figshare, 233 patients); held-out
            test accuracy 91.1%, outline Dice 0.78. On 222 tumour images from other sources accuracy falls to 63% and it declines 89% of
            them. One 2D slice and three tumour classes only: any other finding is
            forced into one of the three unless flagged as unfamiliar. Full evidence and limits: the Evidence page of Sulcus.
          </p>
        </footer>
      </article>
    </div>
  );
}

export default HistoryList;
