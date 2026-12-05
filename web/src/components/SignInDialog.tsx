import { useEffect, useId, useRef, useState, type FormEvent } from 'react';
import { ApiError, errorMessage } from '../api/client';
import { useAuth } from '../auth/AuthContext';
import { useMeta } from '../lib/MetaContext';

function signInMessage(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.kind === 'unauthorized') return err.detail ?? 'Name or access code not accepted.';
    if (err.kind === 'forbidden') return err.detail ?? 'Attending sign-in is disabled on this server.';
    if (err.kind === 'rate_limited') return `${err.detail ?? 'Too many sign-in attempts.'} Wait a minute before trying again.`;
  }
  return errorMessage(err);
}

export function SignInDialog() {
  const { dialogOpen, closeDialog, signInGuest, signInAttending } = useAuth();
  const meta = useMeta();
  const ref = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState('');
  const [code, setCode] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const titleId = useId();
  const attendingEnabled = meta.status !== 'ok' || meta.data.attending_sign_in_enabled;

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (dialogOpen && !d.open) {
      setError(null);
      setName('');
      setCode(''); // never keep or prefill credentials
      d.showModal();
    } else if (!dialogOpen && d.open) {
      d.close();
    }
  }, [dialogOpen]);

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      setCode('');
      closeDialog();
    } catch (e) {
      setError(signInMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !code) {
      setError('Enter your name and access code.');
      return;
    }
    void run(() => signInAttending(name.trim(), code));
  };

  return (
    <dialog ref={ref} className="dialog" aria-labelledby={titleId} onClose={closeDialog} onCancel={closeDialog}>
      <div className="dialog__head">
        <h2 id={titleId}>Sign in</h2>
        <button type="button" className="btn btn--ghost btn--small" onClick={closeDialog} aria-label="Close sign-in dialog">
          ✕
        </button>
      </div>

      <section className="dialog__section" aria-label="Guest access">
        <h3>Guest</h3>
        <p className="muted">Read-only. Browse evidence, cases and run slice analysis.</p>
        <button type="button" className="btn" disabled={busy} onClick={() => void run(signInGuest)}>
          Continue as guest
        </button>
      </section>

      <form className="dialog__section" onSubmit={onSubmit} aria-label="Attending sign-in" autoComplete="off" noValidate>
        <h3>Attending</h3>
        {!attendingEnabled ? (
          <p className="muted">Attending sign-in is disabled on this server (no access code is configured).</p>
        ) : (
          <>
            <p className="muted">Needed for 3D upload and the audit log.</p>
            <div className="field">
              <label htmlFor="signin-name">Name</label>
              <input id="signin-name" name="name" type="text" autoComplete="off" value={name} onChange={(e) => setName(e.target.value)} required />
            </div>
            <div className="field">
              <label htmlFor="signin-code">Access code</label>
              <input id="signin-code" name="access_code" type="password" autoComplete="off" value={code} onChange={(e) => setCode(e.target.value)} required />
            </div>
            <button type="submit" className="btn btn--primary" disabled={busy}>
              {busy ? 'Signing in…' : 'Sign in as attending'}
            </button>
          </>
        )}
      </form>

      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
      <p className="small muted">The session is kept in this browser tab only and expires after 8 hours.</p>
    </dialog>
  );
}
