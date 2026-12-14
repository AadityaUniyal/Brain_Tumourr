import { Link } from 'react-router';
import { prepareEngine, useEngine, type Timings } from '../engine/client';
import type { Where } from '../lib/workspace';

export interface Ran {
  where: Where;
  ms: number;
  timings?: Timings;
  threads?: number;
}

const mb = (b: number) => `${(b / 1e6).toFixed(1)} MB`;

/** The device / server choice, with the on-device engine's state. */
export function RunsOn({ where, onChange, supported }: { where: Where; onChange: (w: Where) => void; supported: boolean }) {
  const engine = useEngine();
  return (
    <div className="runs-on">
      <div className="segmented" role="group" aria-label="Where the analysis runs">
        <button type="button" aria-pressed={where === 'device'} disabled={!supported} onClick={() => onChange('device')}>
          On this device
        </button>
        <button type="button" aria-pressed={where === 'server'} onClick={() => onChange('server')}>
          On the server
        </button>
      </div>
      {where === 'device' ? (
        <div className="runs-on__note">
          <p className="small">
            The model runs in your browser. <strong>The image never leaves this device.</strong> PNG and JPEG only; other formats ask
            before anything is sent.
          </p>
          {engine.status === 'idle' && (
            <p className="small faint">
              One-time download of about 20 MB, then cached and usable offline.{' '}
              <button type="button" className="linkish" onClick={() => void prepareEngine().catch(() => undefined)}>
                Download now
              </button>
            </p>
          )}
          {engine.status === 'loading' && (
            <div className="runs-on__progress" role="progressbar" aria-label="Downloading the on-device model" aria-valuemin={0} aria-valuemax={100} aria-valuenow={engine.total ? Math.round((100 * engine.loaded) / engine.total) : undefined}>
              <span style={{ width: engine.total ? `${(100 * engine.loaded) / engine.total}%` : '8%' }} />
              <em className="small faint mono">{engine.total ? `${mb(engine.loaded)} / ${mb(engine.total)}` : 'Starting…'}</em>
            </div>
          )}
          {engine.status === 'ready' && (
            <p className="small faint mono">
              Ready · int8 · {engine.info.threads} thread{engine.info.threads === 1 ? '' : 's'} · loaded in {(engine.info.loadMs / 1000).toFixed(1)} s
            </p>
          )}
          {engine.status === 'error' && <p className="small runs-on__err">{engine.message} You can switch to the server.</p>}
        </div>
      ) : (
        <p className="small runs-on__note">
          The file is sent over HTTPS, analysed in memory and discarded. Nothing is stored; only the predicted label and decision
          are logged.{!supported && ' This browser cannot run the model itself.'}
        </p>
      )}
    </div>
  );
}

/** Where a result came from, so nobody has to guess whether their scan was uploaded. */
export function Provenance({ ran, savedId }: { ran: Ran; savedId: string | null }) {
  const s = (ran.ms / 1000).toFixed(ran.ms < 10000 ? 2 : 1);
  return (
    <p className={`provenance provenance--${ran.where}`} role="note">
      <span className="provenance__dot" aria-hidden="true" />
      {ran.where === 'device' ? (
        <span>
          <strong>Ran on this device</strong> · int8 · {s} s
          {ran.timings && <span className="faint"> (model {ran.timings.inferMs} ms)</span>} · image not uploaded
        </span>
      ) : (
        <span>
          <strong>Ran on the server</strong> · fp32 · {s} s round trip · not stored
        </span>
      )}
      {savedId && (
        <Link className="provenance__link" to={`/history/${savedId}`} viewTransition>
          Saved to history →
        </Link>
      )}
    </p>
  );
}
