import { useState } from 'react';
import { api } from '../api/client';
import { useAuth } from '../auth/AuthContext';
import { Callout, ErrorBlock, Loading } from '../components/Status';
import { useAsync } from '../lib/useAsync';
import { useTitle } from '../lib/useTitle';

function AuditTable() {
  const [limit, setLimit] = useState(50);
  const state = useAsync((s) => api.audit(limit, s), [limit]);
  return (
    <>
      <div className="toolbar">
        <label>
          Show{' '}
          <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
            {[25, 50, 100, 200].map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>{' '}
          most recent events
        </label>
        <button type="button" className="btn btn--small" onClick={state.reload}>
          Refresh
        </button>
      </div>
      {state.status === 'loading' && <Loading label="Loading audit log…" />}
      {state.status === 'error' && <ErrorBlock error={state.error} onRetry={state.reload} />}
      {state.status === 'ok' &&
        (state.data.events.length === 0 ? (
          <p className="muted">No audit events recorded.</p>
        ) : (
          <div className="table-wrap">
            <table className="table table--audit">
              <thead>
                <tr>
                  <th scope="col">Time</th>
                  <th scope="col">Event</th>
                  <th scope="col">Actor</th>
                  <th scope="col">Details</th>
                </tr>
              </thead>
              <tbody>
                {state.data.events.map((ev, i) => (
                  <tr key={`${ev.timestamp}-${i}`}>
                    <td className="nowrap">
                      <time dateTime={ev.timestamp} title={ev.timestamp}>
                        {new Date(ev.timestamp).toLocaleString()}
                      </time>
                    </td>
                    <td className="mono">{ev.event_type}</td>
                    <td>{ev.actor_id}</td>
                    <td>
                      <code className="details">{Object.keys(ev.details).length ? JSON.stringify(ev.details) : '—'}</code>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
    </>
  );
}

export default function Admin() {
  useTitle('Audit log');
  const { session, openDialog } = useAuth();
  return (
    <div className="page">
      <header className="page-head">
        <h1>Audit log</h1>
        <p className="lede">Sign-ins, analyses and uploads recorded by the server.</p>
      </header>
      {session?.role === 'attending' ? (
        <AuditTable />
      ) : (
        <Callout title="Attending sign-in required">
          <p>The audit log is only visible to attending users.</p>
          <button type="button" className="btn btn--primary" onClick={openDialog}>
            Sign in
          </button>
        </Callout>
      )}
    </div>
  );
}
