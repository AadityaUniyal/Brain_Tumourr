import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { ModelHistoryEntry } from '../api/types';
import { Progress } from '../components/Progress';
import { uncalibrate, setThreshold } from '../components/Readout';

const history: ModelHistoryEntry[] = [
  { model_id: 'v2', label: 'v2', summary: 'old', test: { accuracy: 0.882, recall_meningioma: 0.761, dice_mean: 0.53 } },
  { model_id: 'v3', label: 'v3', summary: 'new', test: { accuracy: 0.95, recall_meningioma: 0.9, dice_mean: 0.71 } },
];

describe('Progress (v2 → v3)', () => {
  it('shows each metric before and after with a signed change', () => {
    render(<Progress history={history} />);
    const row = screen.getByRole('row', { name: /^Accuracy/ });
    expect(within(row).getByText('88.2%')).toBeInTheDocument();
    expect(within(row).getByText('95.0%')).toBeInTheDocument();
    expect(within(row).getByText(/\+6\.8 pts/)).toBeInTheDocument();
    const dice = screen.getByRole('row', { name: /Segmentation Dice/ });
    expect(within(dice).getByText(/\+0\.18/)).toBeInTheDocument();
    // metrics missing from either model are not shown
    expect(screen.queryByRole('row', { name: /Balanced accuracy/ })).not.toBeInTheDocument();
  });
});

describe('Progress (v2 → v3 → v3.1)', () => {
  const three: ModelHistoryEntry[] = [
    { model_id: 'v2', label: 'v2', summary: 'old', test: { accuracy: 0.882, ece: 0.045 } },
    { model_id: 'v3', label: 'v3', summary: 'retrained', test: { accuracy: 0.911, ece: 0.053 } },
    { model_id: 'v3', label: 'v3.1', summary: 'recalibrated', test: { accuracy: 0.911, ece: 0.03 } },
  ];
  it('shows every version as a column and names the middle step', () => {
    render(<Progress history={three} />);
    expect(screen.getAllByRole('columnheader').map((c) => c.textContent)).toEqual(['Metric', 'v2', 'v3', 'v3.1', 'Change']);
    expect(screen.getByText(/retrained/)).toBeInTheDocument();
  });
  it('treats a fall in calibration error as an improvement', () => {
    render(<Progress history={three} />);
    const row = screen.getByRole('row', { name: /Calibration error/ });
    expect(within(row).getByText('0.053')).toBeInTheDocument();
    const change = within(row).getByText(/−0\.015/);
    expect(change.closest('td')).toHaveClass('up');
  });
});

describe('readout maths', () => {
  it('recovers raw softmax from calibrated probabilities (p_raw ∝ p_cal^T)', () => {
    const raw = uncalibrate({ a: 0.8, b: 0.2 }, 2);
    expect(raw.a).toBeCloseTo(0.64 / 0.68, 6);
    expect(raw.a! + raw.b!).toBeCloseTo(1, 9);
  });
  it('turns per-class and marginal conformal thresholds into probability cut-offs', () => {
    expect(setThreshold({ Glioma: 0.7 }, 'Glioma')).toBeCloseTo(0.3);
    expect(setThreshold(0.6, 'Glioma')).toBeCloseTo(0.4);
    expect(setThreshold(undefined, 'Glioma')).toBeUndefined();
  });
});
