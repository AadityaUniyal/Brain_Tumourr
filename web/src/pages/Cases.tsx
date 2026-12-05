import { Link } from 'react-router';
import { api } from '../api/client';
import { ErrorBlock, Loading } from '../components/Status';
import { useAsync } from '../lib/useAsync';
import { useTitle } from '../lib/useTitle';

export default function Cases() {
  useTitle('Case library');
  const state = useAsync((s) => api.cases(s), []);
  return (
    <div className="page">
      <header className="page-head">
        <h1>Case library</h1>
        <p className="lede">
          Precomputed 3D glioma cases from a public external test set. Open a case to see the prediction first; ground truth is
          hidden until you reveal it.
        </p>
      </header>
      {state.status === 'loading' && <Loading label="Loading cases…" />}
      {state.status === 'error' && <ErrorBlock error={state.error} onRetry={state.reload} />}
      {state.status === 'ok' && state.data.cases.length === 0 && (
        <div className="empty-state">
          <h2>No cases yet</h2>
          <p>
            The 3D pipeline has not been trained yet, so there are no precomputed cases to show. Cases will appear here once the
            patient-matched model has been trained and evaluated on its external test set.
          </p>
          <p>
            Meanwhile you can try <Link to="/slice">slice analysis</Link> (works today) or read the <Link to="/evidence">evidence</Link>.
          </p>
        </div>
      )}
      {state.status === 'ok' && state.data.cases.length > 0 && (
        <ul className="case-grid">
          {state.data.cases.map((c) => (
            <li key={c.case_id}>
              <Link to={`/cases/${encodeURIComponent(c.case_id)}`} className="case-card">
                <img src={c.thumbnail_png} alt="" width={128} height={128} className="case-card__thumb" />
                <div className="case-card__body">
                  <h2 className="case-card__id mono">{c.case_id}</h2>
                  <p className="small muted">{c.source}</p>
                  <p className="small">
                    {c.age} y · {c.sex === 'M' ? 'male' : 'female'}
                  </p>
                  {c.integrated_diagnosis.abstained ? (
                    <p className="pred pred--abstained">
                      <span className="tag tag--abstain">abstained</span> no integrated diagnosis offered
                    </p>
                  ) : (
                    <p className="pred">
                      <span className="small muted">Predicted:</span> {c.integrated_diagnosis.label}
                    </p>
                  )}
                </div>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
