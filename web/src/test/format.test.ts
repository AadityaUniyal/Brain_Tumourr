import { describe, expect, it } from 'vitest';
import { normalisePipeline3d, withCI } from '../lib/format';

const row = { model: 'logreg', metric: 'auroc', value: 0.8, ci_low: 0.7, ci_high: 0.9, split: 'external_tcga' };

describe('normalisePipeline3d', () => {
  it('accepts the shape written by src/pipeline/evaluation/report.py ({rows: [...]} per task)', () => {
    expect(normalisePipeline3d({ tasks: { idh: { rows: [row], reliability: {} } } } as never)).toEqual({ idh: [row] });
  });
  it('accepts bare row arrays', () => {
    expect(normalisePipeline3d({ tasks: { idh: [row] } })).toEqual({ idh: [row] });
  });
});

describe('withCI', () => {
  it('formats a value with its interval, or alone when bounds are missing', () => {
    expect(withCI({ value: 0.8819, ci_low: 0.8101, ci_high: 0.9366 })).toBe('88.2% (81.0%–93.7%)');
    expect(withCI({ value: 0.5276, ci_low: null, ci_high: null }, false)).toBe('0.528');
  });
});
