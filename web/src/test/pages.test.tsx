import { fireEvent, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { api } from '../api/client';
import { evidenceFixture, meta, sliceResult } from './fixtures';
import { renderRoute, stubFetch } from './utils';

describe('Evidence page', () => {
  it('shows "not yet available" when pipeline_3d is null', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/evidence') return { status: 200, body: { ...evidenceFixture, pipeline_3d: null } };
      return undefined;
    });
    renderRoute('/evidence');
    expect(await screen.findByTestId('pipeline3d-empty')).toHaveTextContent(/not yet available/i);
    expect(screen.queryByTestId('pipeline3d-results')).toBeNull();
    expect(screen.getAllByText('88.2% (81.0%–93.7%)')).toHaveLength(2); // test-set table + baseline table's deployed row
    // The measured conformal coverage (91.6%) is below its 95% target, so the page must say so.
    expect(screen.getByTestId('uncertainty-evidence')).toHaveTextContent(/targets not met/i);
    expect(screen.getByTestId('ood-evidence')).toHaveTextContent(/synthetic shapes/i);
    expect(screen.getByText('neurovision-radiogenomics-deepsurv-v3')).toBeInTheDocument();
    // Outline failures by lesion contrast, with the threshold finding stated.
    const fails = screen.getByTestId('outline-failures');
    expect(fails).toHaveTextContent(/darker \(<0\.95\)/);
    expect(fails).toHaveTextContent('0.62 (0.58–0.67)');
    expect(fails).toHaveTextContent(/confidently wrong/);
    const trial = screen.getByTestId('fix-trial');
    expect(trial).toHaveTextContent(/Tried: Outline loss x2/);
    expect(trial).toHaveTextContent('0.624');
    expect(trial).toHaveTextContent('0.623');
    expect(trial).toHaveTextContent(/Rejected/);
    // The external test: the drop, the image-level CI and the no-tumour finding are stated, not hidden.
    const ext = screen.getByTestId('external-evidence');
    expect(ext).toHaveTextContent('3,038 of the 3,064');
    expect(ext).toHaveTextContent('63.1% (56.3%–69.4%)');
    expect(ext).toHaveTextContent(/answered 25 of 222 tumour images and got 21 right/);
    expect(ext).toHaveTextContent(/The 19 it answered were all reported as a tumour \(Glioma 19\)/);
    expect(screen.getByRole('link', { name: 'External test' })).toHaveAttribute('href', '#ext-ev');
    // Classical baselines: the paired gap with its CI, and the verdict that the gap is not significant.
    const base = screen.getByTestId('baseline-evidence');
    expect(base).toHaveTextContent('87.8% (78.4%–95.1%)');
    expect(base).toHaveTextContent('−3.4 points (−12.1 to +4.9)');
    expect(base).toHaveTextContent(/cannot show that the deep model is better/);
    expect(screen.queryByText(/no external test set/)).toBeNull();
  });

  it('leaves the external test out when an older API has none', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/evidence')
        return {
          status: 200,
          body: { ...evidenceFixture, slice_model: { ...evidenceFixture.slice_model, external: undefined, baselines: undefined } },
        };
      return undefined;
    });
    renderRoute('/evidence');
    expect(await screen.findByTestId('uncertainty-evidence')).toBeInTheDocument();
    expect(screen.queryByTestId('external-evidence')).toBeNull();
    expect(screen.queryByTestId('baseline-evidence')).toBeNull();
    expect(screen.queryByRole('link', { name: 'External test' })).toBeNull();
    expect(screen.getByText(/no external test set/)).toBeInTheDocument();
  });

  it('renders a results table with confidence intervals when pipeline_3d is present', async () => {
    const pipeline_3d = {
      tasks: {
        'IDH status': [
          { model: 'sulcus-glioma-3d-v1', metric: 'AUROC', value: 0.81, ci_low: 0.74, ci_high: 0.88, split: 'external_tcga' },
          { model: 'age-only baseline', metric: 'AUROC', value: 0.7, ci_low: null, ci_high: null, split: 'internal_cv' },
        ],
      },
    };
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/evidence') return { status: 200, body: { ...evidenceFixture, pipeline_3d } };
      return undefined;
    });
    renderRoute('/evidence');
    const results = await screen.findByTestId('pipeline3d-results');
    expect(results).toHaveTextContent('IDH status');
    expect(results).toHaveTextContent('0.740 – 0.880');
    expect(results).toHaveTextContent('External test (TCGA)');
    expect(results).toHaveTextContent('not reported');
    expect(screen.queryByTestId('pipeline3d-empty')).toBeNull();
  });
});

describe('Case library', () => {
  it('shows an honest empty state when there are no cases', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/cases') return { status: 200, body: { cases: [] } };
      return undefined;
    });
    const { container } = renderRoute('/cases');
    expect(await screen.findByText(/The 3D pipeline has not been trained yet/)).toBeInTheDocument();
    expect(container.querySelector('.case-grid')).toBeNull();
  });

  it('shows an error with retry when the API fails', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/cases') return { status: 500, body: { detail: 'Case store unavailable' } };
      return undefined;
    });
    renderRoute('/cases');
    expect(await screen.findByRole('alert')).toHaveTextContent('Case store unavailable');
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });
});

describe('3D upload', () => {
  it('explains that upload is unavailable while the 3D model is not trained', async () => {
    stubFetch((url) => (url.pathname === '/api/v2/meta' ? { status: 200, body: meta } : undefined));
    renderRoute('/upload');
    expect(await screen.findByText('3D upload is not available')).toBeInTheDocument();
    expect(screen.queryByLabelText('FLAIR')).toBeNull();
    expect(screen.queryByRole('link', { name: '3D upload' })).toBeNull();
  });
});

describe('Slice analysis', () => {
  it('opens on a worked sample instead of an empty viewport', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname.endsWith('/samples/glioma_sample.png')) return { status: 200, body: 'png' };
      return undefined;
    });
    // jsdom's FormData rejects Node's Blob, so the upload itself is stubbed at the client.
    const analyze = vi.spyOn(api, 'analyzeSlice').mockResolvedValue(sliceResult(true));
    renderRoute('/slice');
    expect(await screen.findByRole('heading', { level: 2, name: 'Glioma' })).toBeInTheDocument();
    expect(analyze).toHaveBeenCalledTimes(1);
    expect(analyze.mock.calls[0]?.[1]).toBe('glioma_sample.png');
    expect(screen.getByRole('button', { name: /Glioma/ })).toHaveAttribute('aria-pressed', 'true');
    analyze.mockRestore();
  });
});

describe('Phone navigation', () => {
  it('opens and closes the menu from its button', async () => {
    stubFetch((url) => (url.pathname === '/api/v2/meta' ? { status: 200, body: meta } : undefined));
    renderRoute('/cases');
    const toggle = await screen.findByRole('button', { name: 'Menu' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(toggle);
    expect(screen.getByRole('button', { name: 'Close' })).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('navigation', { name: 'Main' })).toHaveClass('is-open');
    // The 3D model is not trained in this fixture, so its empty case library is not offered in the nav.
    expect(screen.queryByRole('link', { name: 'Case library' })).toBeNull();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.getByRole('button', { name: 'Menu' })).toHaveAttribute('aria-expanded', 'false');
  });
});
