import { useState } from 'react';
import { readMockSettings, writeMockSettings, type MockSettings } from '../mock/settings';

/** Only rendered when VITE_MOCK=1: switches fixture scenarios so every UI state can be checked. */
export function MockPanel() {
  const [s, setS] = useState<MockSettings>(() => readMockSettings());
  const update = (patch: Partial<MockSettings>) => {
    const next = { ...s, ...patch };
    setS(next);
    writeMockSettings(next);
    window.location.reload();
  };
  return (
    <details className="mock-panel">
      <summary className="container">
        <span className="tag tag--mock">MOCK</span> Responses come from in-browser fixtures, not the real API or model. Scenario controls
      </summary>
      <div className="container mock-panel__body">
        <label>
          3D model status{' '}
          <select value={s.model3d} onChange={(e) => update({ model3d: e.target.value as MockSettings['model3d'] })}>
            <option value="not_trained">not_trained</option>
            <option value="active">active</option>
          </select>
        </label>
        <label>
          Case library{' '}
          <select value={s.cases} onChange={(e) => update({ cases: e.target.value as MockSettings['cases'] })}>
            <option value="mock">one synthetic case</option>
            <option value="empty">empty</option>
          </select>
        </label>
        <label>
          Evidence pipeline_3d{' '}
          <select value={s.evidence3d} onChange={(e) => update({ evidence3d: e.target.value as MockSettings['evidence3d'] })}>
            <option value="null">null</option>
            <option value="mock">mock rows</option>
          </select>
        </label>
        <span className="small muted">Mock attending sign-in: any name, an access code of 4+ characters (not “0000”).</span>
      </div>
    </details>
  );
}
