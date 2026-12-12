import type { FailureRow, SegmentationFailures } from '../api/types';
import { num as fmtNum, pct as fmtPct } from '../lib/format';

const num = (v: number | null | undefined, d = 2) => (v === null || v === undefined ? '—' : fmtNum(v, d));
const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? '—' : fmtPct(v, d));

const ci = (c?: [number, number] | null, asPct = false) =>
  c ? ` (${asPct ? pct(c[0], 1) : num(c[0], 2)}–${asPct ? pct(c[1], 1) : num(c[1], 2)})` : '';

function FailureTable({ rows, caption, label }: { rows: FailureRow[]; caption: string; label: string }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <caption className="small muted">{caption}</caption>
        <thead>
          <tr>
            <th scope="col">{label}</th>
            <th scope="col" className="num">Slices</th>
            <th scope="col" className="num">Mean Dice (95% CI)</th>
            <th scope="col" className="num">No outline at all (95% CI)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <th scope="row">{r.name}</th>
              <td className="num">{r.n}</td>
              <td className="num">{num(r.dice_mean, 2)}{ci(r.dice_ci)}</td>
              <td className="num">{pct(r.empty_rate, 1)}{ci(r.empty_ci, true)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function OutlineFailures({ f }: { f: SegmentationFailures }) {
  const logit = f.out_of_fold.logistic && typeof f.out_of_fold.logistic === 'object' ? f.out_of_fold.logistic : null;
  return (
    <section className="panel" aria-labelledby="seg-fail-ev" data-testid="outline-failures">
      <h2 id="seg-fail-ev">Where the outline fails</h2>
      <p className="small">
        Out-of-fold predictions on all {f.out_of_fold.n.toLocaleString()} training-pool slices: each slice is outlined by a model
        that never trained on it. Contrast is the lesion&apos;s mean brightness divided by that of a 7 px ring of tissue around
        it; lesions that do not brighten with contrast agent are outlined much worse.
        {logit && (
          <> In a logistic model of &ldquo;no outline at all&rdquo;, contrast weighs more than size (standardised coefficients{' '}
            {num(logit.contrast, 2)} vs {num(logit.log_area, 2)}).</>
        )}
      </p>
      <FailureTable rows={f.out_of_fold.by_contrast} label="Lesion vs surroundings" caption="By lesion contrast (out-of-fold)" />
      <FailureTable rows={f.out_of_fold.by_size} label="Lesion size (256 px grid)" caption="By lesion size (out-of-fold)" />
      {f.test && (
        <FailureTable rows={f.test.by_contrast} label="Lesion vs surroundings"
          caption={`Held-out test split (${f.test.n} slices), same bins; read only, never used to choose anything`} />
      )}
      {f.threshold && f.threshold.best !== null && (
        <p className="small">
          Lowering the mask threshold does not fix it: the best threshold on out-of-fold data ({f.threshold.best}) moves mean Dice
          from {num(f.threshold.dice_at_current, 3)} to {num(f.threshold.dice_at_best, 3)}. On these lesions the model is
          confidently wrong, not under-confident, so the deployed threshold stays at {f.threshold.current}.
        </p>
      )}
      {f.fix_trials.map((t) => (
        <div key={t.name} className="stack" data-testid="fix-trial">
          <h3>Tried: {t.name}</h3>
          <p className="small">{t.change}</p>
          <div className="table-wrap">
            <table className="table">
              <caption className="small muted">Mean Dice by lesion contrast, 5-fold out-of-fold, same seeds</caption>
              <thead>
                <tr><th scope="col">Lesion vs surroundings</th><th scope="col" className="num">v3 recipe</th><th scope="col" className="num">With the change</th></tr>
              </thead>
              <tbody>
                {t.by_contrast.map((r) => {
                  const base = t.baseline_by_contrast.find((b) => b.name === r.name);
                  return (
                    <tr key={r.name}>
                      <th scope="row">{r.name}</th>
                      <td className="num">{num(base?.dice_mean ?? null, 3)}</td>
                      <td className="num">{num(r.dice_mean, 3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {t.classification_accuracy && (
            <p className="small muted">
              Classification accuracy (out-of-fold): {pct(t.classification_accuracy.baseline, 1)} → {pct(t.classification_accuracy.candidate, 1)}.
            </p>
          )}
          <p className="small"><strong>Verdict:</strong> {t.verdict}</p>
        </div>
      ))}
    </section>
  );
}
