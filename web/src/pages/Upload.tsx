import { useEffect, useState, type FormEvent } from 'react';
import { Link } from 'react-router';
import { api, errorMessage } from '../api/client';
import type { Job, Sex } from '../api/types';
import { useAuth } from '../auth/AuthContext';
import { Callout, ErrorBlock, Loading } from '../components/Status';
import { model3d, useMeta } from '../lib/MetaContext';
import { useTitle } from '../lib/useTitle';

const SEQS = [
  { key: 't1', label: 'T1' },
  { key: 't1ce', label: 'T1 with contrast (T1ce)' },
  { key: 't2', label: 'T2' },
  { key: 'flair', label: 'FLAIR' },
] as const;
type SeqKey = (typeof SEQS)[number]['key'];

const POLL_MS = 2000;
const STEPS: Job['status'][] = ['queued', 'running', 'done'];

function JobProgress({ jobId }: { jobId: string }) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    let timer: number | undefined;
    const ctrl = new AbortController();
    const poll = async () => {
      try {
        const j = await api.job(jobId, ctrl.signal);
        setJob(j);
        setError(null);
        if (j.status === 'queued' || j.status === 'running') timer = window.setTimeout(poll, POLL_MS);
      } catch (e) {
        if (ctrl.signal.aborted) return;
        setError(e);
        timer = window.setTimeout(poll, POLL_MS * 2);
      }
    };
    void poll();
    return () => {
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [jobId]);

  const current = job?.status ?? 'queued';
  return (
    <section className="panel" aria-labelledby="job-title">
      <h2 id="job-title">
        Job <span className="mono">{jobId}</span>
      </h2>
      <ol className="steps" aria-live="polite">
        {STEPS.map((s) => {
          const idx = STEPS.indexOf(s), cur = STEPS.indexOf(current === 'failed' ? 'running' : current);
          const state = current === 'failed' && s === 'done' ? 'failed' : idx < cur || current === 'done' ? 'complete' : idx === cur ? 'current' : 'pending';
          return (
            <li key={s} className={`steps__item is-${state}`} aria-current={state === 'current' ? 'step' : undefined}>
              {s === 'done' && current === 'failed' ? 'failed' : s}
            </li>
          );
        })}
      </ol>
      {error != null && <p className="form-error">Status check failed: {errorMessage(error)} Retrying…</p>}
      {job?.status === 'failed' && <ErrorBlock error={new Error(job.error ?? 'The job failed.')} />}
      {job?.status === 'done' && job.case_id && (
        <p>
          Finished. <Link to={`/cases/${encodeURIComponent(job.case_id)}`}>Open case {job.case_id}</Link>
        </p>
      )}
    </section>
  );
}

export default function Upload() {
  useTitle('3D upload');
  const meta = useMeta();
  const { session, openDialog } = useAuth();
  const [files, setFiles] = useState<Partial<Record<SeqKey, File>>>({});
  const [age, setAge] = useState('');
  const [sex, setSex] = useState<Sex | ''>('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [jobId, setJobId] = useState<string | null>(null);

  const head = (
    <header className="page-head">
      <h1>3D upload</h1>
      <p className="lede">Submit the four MRI sequences of one glioma case for the 3D pipeline. Use de-identified research data only.</p>
    </header>
  );

  if (meta.status === 'loading') return <div className="page">{head}<Loading /></div>;
  if (meta.status === 'error') return <div className="page">{head}<ErrorBlock error={meta.error} /></div>;

  const m3d = model3d(meta.data);
  if (m3d?.status !== 'active') {
    return (
      <div className="page">
        {head}
        <Callout title="3D upload is not available">
          <p>
            The 3D glioma model ({m3d ? <span className="mono">{m3d.model_id}</span> : 'none registered'}) has status{' '}
            <strong>{m3d?.status.replace('_', ' ') ?? 'missing'}</strong>. Upload opens once the model is trained and evaluated. Until
            then, try <Link to="/slice">slice analysis</Link>.
          </p>
        </Callout>
      </div>
    );
  }
  if (session?.role !== 'attending') {
    return (
      <div className="page">
        {head}
        <Callout title="Attending sign-in required">
          <p>{session ? 'Guest sessions are read-only.' : 'You are not signed in.'} Sign in as attending to submit a case.</p>
          <button type="button" className="btn btn--primary" onClick={openDialog}>
            Sign in
          </button>
        </Callout>
      </div>
    );
  }

  const ageNum = Number(age);
  const ageValid = age !== '' && Number.isInteger(ageNum) && ageNum >= 0 && ageNum <= 120;
  const complete = SEQS.every((s) => files[s.key]) && ageValid && sex !== '';

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!complete) return;
    setBusy(true);
    setError(null);
    try {
      const r = await api.createJob(files as Record<SeqKey, File>, ageNum, sex as Sex);
      setJobId(r.job_id);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      {head}
      {jobId ? (
        <JobProgress jobId={jobId} />
      ) : (
        <form className="panel upload-form" onSubmit={submit} noValidate>
          <fieldset>
            <legend>Sequences (NIfTI, .nii or .nii.gz)</legend>
            {SEQS.map((s) => (
              <div className="field" key={s.key}>
                <label htmlFor={`f-${s.key}`}>{s.label}</label>
                <input
                  id={`f-${s.key}`}
                  type="file"
                  accept=".nii,.nii.gz,.gz"
                  required
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    setFiles((cur) => ({ ...cur, [s.key]: f }));
                  }}
                />
              </div>
            ))}
          </fieldset>
          <fieldset className="row-fields">
            <legend>Demographics</legend>
            <div className="field">
              <label htmlFor="age">Age (years)</label>
              <input id="age" type="number" min={0} max={120} step={1} inputMode="numeric" value={age} onChange={(e) => setAge(e.target.value)} aria-invalid={age !== '' && !ageValid} required />
            </div>
            <div className="field">
              <label htmlFor="sex">Sex</label>
              <select id="sex" value={sex} onChange={(e) => setSex(e.target.value as Sex | '')} required>
                <option value="">Select…</option>
                <option value="F">Female</option>
                <option value="M">Male</option>
              </select>
            </div>
          </fieldset>
          {error != null && <ErrorBlock error={error} />}
          <button type="submit" className="btn btn--primary" disabled={!complete || busy}>
            {busy ? 'Uploading…' : 'Submit case'}
          </button>
          {!complete && <p className="small muted">All four sequences, age and sex are required.</p>}
        </form>
      )}
    </div>
  );
}
