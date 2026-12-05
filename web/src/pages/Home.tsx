import { Link } from 'react-router';
import { useMeta } from '../lib/MetaContext';
import { useTitle } from '../lib/useTitle';
import type { ModelStatus } from '../api/types';

const STATUS_TEXT: Record<ModelStatus, string> = { active: 'active', not_trained: 'not trained yet', withdrawn: 'withdrawn' };

export default function Home() {
  useTitle('');
  const meta = useMeta();
  return (
    <div className="home">
      <section className="hero">
        <p className="eyebrow">Brain tumour MRI · research prototype</p>
        <h1>Look at a slice, see what the model thinks, and see when it declines to answer.</h1>
        <p className="lede">
          Sulcus classifies a single 2D contrast-enhanced T1 MRI slice as meningioma, glioma or pituitary tumour, outlines the
          tumour, and measures it. Each answer comes with calibrated probabilities, a conformal prediction set and an
          out-of-distribution check. When the model is unsure or the image looks unfamiliar, it <strong>abstains</strong> instead of
          guessing.
        </p>
      </section>

      <section className="entry-grid" aria-label="Start here">
        <Link to="/slice" className="entry-card">
          <span className="entry-card__status tag tag--accent">works today</span>
          <h2>Slice analysis</h2>
          <p>Upload a 2D slice or use a bundled sample. See the mask, attention map, RANO diameters, probabilities and the accept/abstain decision.</p>
          <span className="entry-card__cta" aria-hidden="true">Open slice analysis →</span>
        </Link>
        <Link to="/cases" className="entry-card">
          <span className="entry-card__status tag">in development</span>
          <h2>Case library</h2>
          <p>Precomputed 3D glioma cases from a public external test set, with a 4-sequence viewer, volumes and integrated diagnosis. Empty until the 3D pipeline is trained.</p>
          <span className="entry-card__cta" aria-hidden="true">Open case library →</span>
        </Link>
      </section>

      <section className="withdrawn-note" aria-labelledby="withdrawn-title">
        <h2 id="withdrawn-title">What was withdrawn, and why</h2>
        <p>
          An earlier "virtual biopsy" model reported IDH, 1p/19q and survival predictions on TCGA patients. Those results were
          invalid: the imaging features came from <em>different</em> patients and were randomly attached to the TCGA labels, and the
          cohort label was given to the model as an input. The model is withdrawn and its numbers must not be cited. A
          patient-matched 3D pipeline is being built to replace it. <Link to="/evidence">Read the evidence and limitations</Link>.
        </p>
      </section>

      <section aria-labelledby="models-title">
        <h2 id="models-title">Models</h2>
        {meta.status === 'ok' ? (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Task</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {meta.data.models.map((m) => (
                  <tr key={m.model_id}>
                    <td className="mono">{m.model_id}</td>
                    <td>{m.task === '2d_slice' ? '2D slice classification + segmentation' : m.task === '3d_glioma_pipeline' ? '3D glioma pipeline' : m.task}</td>
                    <td>
                      <span className={`tag tag--status-${m.status}`}>{STATUS_TEXT[m.status]}</span>
                    </td>
                  </tr>
                ))}
                {meta.data.withdrawn.map((w) => (
                  <tr key={w.model_id}>
                    <td className="mono">{w.model_id}</td>
                    <td>radiogenomics / survival</td>
                    <td>
                      <span className="tag tag--status-withdrawn">withdrawn</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : meta.status === 'error' ? (
          <p className="muted">Model status is unavailable (the API could not be reached).</p>
        ) : (
          <p className="muted">Loading model status…</p>
        )}
      </section>
    </div>
  );
}
