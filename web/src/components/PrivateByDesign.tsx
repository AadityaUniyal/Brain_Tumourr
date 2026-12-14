import { Link } from 'react-router';
import type { OnDeviceEvidence } from '../api/types';
import { pct } from '../lib/format';

const STEPS = ['Decode', 'Normalise', 'Int8 network', 'Calibrate', 'Outline', 'Measure'];

/** Landing chapter: where a visitor's scan goes (nowhere), drawn as the actual data path. */
export function PrivateByDesign({ d }: { d: OnDeviceEvidence | null | undefined }) {
  return (
    <div className="pbd">
      <div className="pbd__diagram" aria-hidden="true">
        <div className="pbd__device">
          <span className="pbd__label mono">YOUR DEVICE · BROWSER</span>
          <div className="pbd__scan">
            <span className="pbd__file mono">scan.png</span>
          </div>
          <ol className="pbd__steps">
            {STEPS.map((s, i) => (
              <li key={s} style={{ ['--i' as string]: i }}>
                <span className="mono">{String(i + 1).padStart(2, '0')}</span> {s}
              </li>
            ))}
          </ol>
          <span className="pbd__out mono">ANSWER · OR · ABSTAIN</span>
        </div>
        <div className="pbd__wire">
          <span className="pbd__bytes mono">image → 0 bytes</span>
          <span className="pbd__cut" />
        </div>
        <div className="pbd__server">
          <span className="pbd__label mono">SULCUS SERVER</span>
          <p className="mono">sends the app and the model once</p>
          <p className="mono faint">never sees the scan</p>
        </div>
      </div>
      <div className="pbd__copy">
        <ul className="pbd__facts">
          <li>
            <strong>{d ? `${d.size_mb.int8} MB` : '23 MB'}</strong>
            <span>int8 model, downloaded once, checked by SHA-256</span>
          </li>
          <li>
            <strong>{d ? pct(d.agreement.same_label) : '98.9%'}</strong>
            <span>same top class as the server model on {d?.n_slices ?? 474} test slices</span>
          </li>
          <li>
            <strong>Offline</strong>
            <span>after the first run; installable as an app</span>
          </li>
        </ul>
        <p>
          PNG and JPEG slices are analysed entirely in your browser. Your history stays in this browser too. DICOM and NIfTI need the
          server's readers, and the app asks before sending anything.
        </p>
        <div className="lightbox__ctas">
          <Link to="/slice?blank" className="btn btn--primary">
            Try it on your own scan <span className="arrow" aria-hidden="true">→</span>
          </Link>
          <Link to="/privacy" className="btn btn--ghost">
            How data is handled
          </Link>
        </div>
      </div>
    </div>
  );
}
