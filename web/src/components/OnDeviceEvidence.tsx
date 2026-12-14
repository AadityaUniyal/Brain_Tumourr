import type { OnDeviceEvidence as T } from '../api/types';
import { pct, shortHash } from '../lib/format';

const ROWS: [keyof T['test_metrics']['fp32'], string][] = [
  ['accuracy', 'Accuracy'],
  ['answered', 'Answered (not abstained)'],
  ['accuracy_when_answered', 'Accuracy when it answers'],
  ['conformal_coverage', 'Conformal coverage (target 95%)'],
  ['mean_dice', 'Outline Dice'],
  ['ood_flagged', 'Flagged as unfamiliar'],
];

/** The int8 browser model against the fp32 server model on the same held-out slices. */
export function OnDeviceEvidence({ d }: { d: T }) {
  const fmt = (k: string, v: number) => (k === 'mean_dice' ? v.toFixed(3) : pct(v));
  return (
    <section className="panel" aria-labelledby="dev-ev">
      <h2 id="dev-ev">On-device model</h2>
      <p>
        So a scan never has to leave the user's device, the browser runs an int8 copy of the model ({d.size_mb.int8} MB instead of{' '}
        {d.size_mb.fp32} MB). Same calibration, same decision rule, same {d.n_slices} held-out test slices. The calibration was fitted on
        the fp32 model, so the copy is not guaranteed to behave identically; this is what it actually does.
      </p>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Test set ({d.n_slices} slices)</th>
              <th scope="col">Server, fp32</th>
              <th scope="col">Browser, int8</th>
            </tr>
          </thead>
          <tbody>
            {ROWS.map(([k, label]) => (
              <tr key={k}>
                <th scope="row">{label}</th>
                <td className="mono">{fmt(k, d.test_metrics.fp32[k])}</td>
                <td className="mono">{fmt(k, d.test_metrics.int8[k])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ul className="bullets small">
        <li>
          Same top class on {pct(d.agreement.same_label)} of slices; same answer-or-abstain decision on {pct(d.agreement.same_answer_or_abstain)}; outlines
          overlap at Dice {d.agreement.mask_dice_vs_fp32_mean.toFixed(3)}.
        </li>
        <li>
          Of the {d.n_disagreements} slices where the decisions differ, the browser abstains on {d.new_abstentions} the server answers, and answers{' '}
          <strong>{d.new_wrong_answers}</strong> wrongly where the server would have abstained.
        </li>
        <li className="muted">
          Method: {d.method}. Measured on the int8 file with hash {shortHash(d.model_sha256)}.{' '}
          {d.served_is_measured === true &&
            'This deployment serves exactly that file; the browser checks the hash before use, and it is shown with every result.'}
          {d.served_is_measured === false && (
            <>
              <strong>This deployment serves a different build ({shortHash(d.served_model_sha256)})</strong>, re-made from the same
              checkpoint with other library versions, so these figures are for the measured file and have not been repeated for this one.
            </>
          )}
        </li>
      </ul>
    </section>
  );
}
