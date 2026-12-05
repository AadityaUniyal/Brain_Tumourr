import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import type { Explorer, ExplorerRecord } from '../api/types';
import { meta } from './fixtures';
import { renderRoute, stubFetch } from './utils';

const rec = (id: number, truth: string, pred: string, accepted: boolean, covered = true): ExplorerRecord => ({
  id,
  patient: `P0${id}`,
  truth,
  pred,
  probs: { Meningioma: 0.1, Glioma: 0.8, Pituitary: 0.1 },
  confidence: 0.8,
  conformal_set: accepted ? [pred] : [pred, truth],
  accepted,
  reasons: accepted ? [] : ['conformal set has 2 classes'],
  ood_score: 40,
  is_ood: false,
  correct: truth === pred,
  covered,
  dice: 0.6,
  native_size: [512, 512],
});

const explorer: Explorer = {
  description: 'test',
  source: 'Figshare.',
  model: { model_id: 'neurovision-dualhead-v2', sha256: 'abc' },
  classes: ['Meningioma', 'Glioma', 'Pituitary'],
  thresholds: { confidence: 0.34, ood: 118, coverage_target: 0.95 },
  summary: { n: 3, patients: 3, accuracy: 0.667, conformal_coverage: 0.667, answered: 0.667, accuracy_when_answered: 0.5, mean_dice: 0.6, png_roundtrip_agreement: 0.99 },
  analysis: {
    reliability: [{ lo: 0.75, hi: 0.83, n: 3, confidence: 0.8, accuracy: 0.67 }],
    risk_coverage: { curve: [{ coverage: 0.33, accuracy: 1, threshold: 0.8 }, { coverage: 1, accuracy: 0.67, threshold: 0.8 }], operating_point: { coverage: 0.667, accuracy: 0.5 } },
    per_class: {
      Meningioma: { n: 1, conformal_coverage: 0.5, recall: 0, answered: 1, accuracy_when_answered: 0, mean_dice: 0.6 },
      Glioma: { n: 1, conformal_coverage: 1, recall: 1, answered: 1, accuracy_when_answered: 1, mean_dice: 0.6 },
      Pituitary: { n: 1, conformal_coverage: 1, recall: 1, answered: 0, accuracy_when_answered: null, mean_dice: 0.6 },
    },
    dice_histogram: { edges: [0, 0.5, 1], counts: [0, 3] },
    ood_histogram: { edges: [0, 118, 236], counts: [3, 0] },
  },
  records: [rec(0, 'Glioma', 'Glioma', true), rec(1, 'Meningioma', 'Glioma', true, false), rec(2, 'Pituitary', 'Pituitary', false)],
};

describe('Test-set explorer', () => {
  it('lists slices with outcome filters and surfaces the per-class coverage gap', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/explorer') return { status: 200, body: explorer };
      return undefined;
    });
    const user = userEvent.setup();
    renderRoute('/explorer');
    const grid = await screen.findByRole('list', { name: '3 slices' });
    expect(within(grid).getAllByRole('button')).toHaveLength(3);
    // Meningioma coverage (50%) is below the 95% target, so the page must say the guarantee is uneven.
    expect(screen.getByText(/coverage guarantee is uneven/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Wrong answers/ }));
    const filtered = await screen.findByRole('list', { name: '1 slices' });
    expect(within(filtered).getByRole('button', { name: /slice 1: true Meningioma/ })).toBeInTheDocument();
  });

  it('shows an error with retry when the explorer is unavailable', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/explorer') return { status: 404, body: { detail: 'Test-set explorer has not been built' } };
      return undefined;
    });
    renderRoute('/explorer');
    expect(await screen.findByRole('alert')).toHaveTextContent('has not been built');
  });
});
