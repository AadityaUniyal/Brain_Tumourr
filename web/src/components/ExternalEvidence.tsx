import type { ExternalEvidence as T, MetricCI } from '../api/types';
import { num, pct, withCI } from '../lib/format';

type Row = { label: string; internal: number | null | undefined; external: MetricCI | number; target?: number; asNum?: boolean };

/** The deployed model, read once on Kaggle images after the Figshare copies in them were removed. */
export function ExternalEvidence({ x }: { x: T }) {
  const t = x.tumour;
  const n = x.no_tumour;
  const i = x.internal;
  const rows: Row[] = [
    { label: 'Accuracy', internal: i.accuracy, external: t.accuracy },
    { label: 'Balanced accuracy', internal: i.balanced_accuracy, external: t.balanced_accuracy },
    { label: 'Conformal set contains the true class', internal: i.conformal_coverage, external: t.conformal_coverage, target: 0.95 },
    { label: 'Answered (not abstained)', internal: i.selective_coverage, external: t.answered },
    { label: 'Accuracy when it answers', internal: i.selective_accuracy, external: t.selective_accuracy, target: 0.95 },
    { label: 'Flagged as unfamiliar', internal: i.ood_false_rejection, external: t.rejected_as_unfamiliar },
    { label: 'Calibration error (ECE)', internal: i.ece, external: t.ece, asNum: true },
  ];
  const fmtInternal = (r: Row) => (r.internal == null ? '—' : r.asNum ? num(r.internal, 3) : pct(r.internal));
  const fmtExternal = (r: Row) =>
    typeof r.external === 'number' ? (r.asNum ? num(r.external, 3) : pct(r.external)) : withCI(r.external, !r.asNum);
  const answeredAs = n ? Object.entries(n.answered_as).filter(([, c]) => c > 0) : [];
  const removed = x.images - x.removal.reduce((s, r) => s + r.kept, 0);

  return (
    <section className="panel" aria-labelledby="ext-ev" data-testid="external-evidence">
      <h2 id="ext-ev">External test (Kaggle images)</h2>
      <p>
        The model was read once on {x.dataset}: {x.images.toLocaleString('en-GB')} images, including a &ldquo;no tumour&rdquo; class the
        model was never trained on. {x.figshare_slices_in_dataset.toLocaleString('en-GB')} of the {x.figshare_slices_total.toLocaleString('en-GB')}{' '}
        Figshare slices this model learnt from are in it, most of them rotated, flipped or re-cropped, so they and the set&rsquo;s own repeats
        were removed first ({removed.toLocaleString('en-GB')} images). Same model file, same calibration, nothing refitted.
      </p>
      <div className="table-wrap">
        <table className="table">
          <caption>What was removed</caption>
          <thead>
            <tr>
              <th scope="col">Class</th>
              <th scope="col" className="num">Images</th>
              <th scope="col" className="num">Figshare copies</th>
              <th scope="col" className="num">Re-cropped</th>
              <th scope="col" className="num" title="Images repeated within the Kaggle set">Repeats</th>
              <th scope="col" className="num">Kept</th>
            </tr>
          </thead>
          <tbody>
            {x.removal.map((r) => (
              <tr key={r.name}>
                <th scope="row">{r.name}</th>
                <td className="num">{r.images.toLocaleString('en-GB')}</td>
                <td className="num">{r.figshare_copies.toLocaleString('en-GB')}</td>
                <td className="num">{r.recropped_copies.toLocaleString('en-GB')}</td>
                <td className="num">{r.internal_copies.toLocaleString('en-GB')}</td>
                <td className="num">{r.kept.toLocaleString('en-GB')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="table-wrap">
        <table className="table">
          <caption>The {t.n} tumour images left, against the internal test set</caption>
          <thead>
            <tr>
              <th scope="col">Measure</th>
              <th scope="col" className="num">Target</th>
              <th scope="col" className="num">Internal test</th>
              <th scope="col" className="num">External (95% CI)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <th scope="row">{r.label}</th>
                <td className="num">{r.target != null ? pct(r.target, 0) : '—'}</td>
                <td className="num">{fmtInternal(r)}</td>
                <td className="num">{fmtExternal(r)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="callout callout--abstain">
        <p className="callout__title">It does not transfer</p>
        <p>
          On images from other sources the model is less accurate, more confident than it should be, and its uncertainty sets miss their
          target. What limits the damage is that it declines most of them: it answered {t.answered_count} of {t.n} tumour images and got{' '}
          {t.answered_correct} right. The internal numbers above describe Figshare-like images only.
        </p>
      </div>
      <ul className="bullets small">
        <li>
          Recall by class:{' '}
          {Object.entries(t.recall)
            .map(([k, v]) => `${k} ${pct(v)} (n = ${t.n_per_class[k] ?? '?'})`)
            .join(', ')}
          {t.macro_auroc != null && `; macro AUROC ${num(t.macro_auroc, 3)}`}.
        </li>
        {n && (
          <li>
            Of {n.n} tumour-free scans it refused {withCI(n.refused)}.{' '}
            {n.answered_count > 0 && (
              <>
                The <strong>{n.answered_count}</strong> it answered were all reported as a tumour (
                {answeredAs.map(([k, c]) => `${k} ${c}`).join(', ')})
                {n.mean_confidence_when_answered != null && `, at mean confidence ${pct(n.mean_confidence_when_answered, 0)}`}, with an
                outline drawn on {n.outline_drawn_when_answered_count}. It cannot say &ldquo;no tumour&rdquo;.
              </>
            )}
          </li>
        )}
        <li>
          The unfamiliar-image check refuses clean post-contrast T1 tumour slices from this set as well as the T2, FLAIR and CT images: it
          flags an unfamiliar source, not only the wrong kind of scan.
        </li>
      </ul>
      <ul className="bullets small muted">
        {x.caveats.map((c) => (
          <li key={c}>{c}</li>
        ))}
      </ul>
    </section>
  );
}
