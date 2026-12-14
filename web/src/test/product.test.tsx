import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { api } from '../api/client';
import type { OnDeviceEvidence as OnDevice } from '../api/types';
import { OnDeviceEvidence } from '../components/OnDeviceEvidence';
import { clearAnalyses, listAnalyses } from '../lib/workspace';
import { meta, sliceResult } from './fixtures';
import { renderRoute, stubFetch } from './utils';

// jsdom has no WebAssembly worker or OffscreenCanvas, so the engine is replaced at its client boundary.
const engine = vi.hoisted(() => ({
  analyseOnDevice: vi.fn(),
  info: { modelId: 'neurovision-dualhead-v3-int8', modelSha256: 'abc', calibration: 'v3.1', threads: 2, loadMs: 900, bytes: 24_000_000 },
}));
vi.mock('../engine/client', async (orig) => {
  const real = await orig<typeof import('../engine/client')>();
  return {
    ...real,
    engineSupported: () => true,
    analyseOnDevice: engine.analyseOnDevice,
    prepareEngine: vi.fn().mockResolvedValue(engine.info),
    useEngine: () => ({ status: 'ready', info: engine.info }),
  };
});

const stubMeta = () => stubFetch((url) => (url.pathname === '/api/v2/meta' ? { status: 200, body: meta } : undefined));

function pick(file: File) {
  fireEvent.change(screen.getByLabelText('Upload a slice'), { target: { files: [file] } });
  fireEvent.click(screen.getByRole('button', { name: 'Analyse slice' }));
}

afterEach(async () => {
  vi.restoreAllMocks();
  engine.analyseOnDevice.mockReset();
  localStorage.clear();
  await clearAnalyses();
});

describe('analysis on the device', () => {
  it('runs a PNG in the browser, uploads nothing, and keeps it in this device’s history', async () => {
    stubMeta();
    const server = vi.spyOn(api, 'analyzeSlice');
    engine.analyseOnDevice.mockResolvedValue({ result: sliceResult(true), timings: { decodeMs: 5, inferMs: 300, postMs: 40 }, info: engine.info });
    renderRoute('/slice?blank');
    expect(await screen.findByRole('button', { name: 'On this device' })).toHaveAttribute('aria-pressed', 'true');

    pick(new File(['x'], 'my_slice.png', { type: 'image/png' }));
    expect(await screen.findByText('Ran on this device')).toBeInTheDocument();
    expect(screen.getByText(/image not uploaded/)).toBeInTheDocument();
    expect(server).not.toHaveBeenCalled();
    expect(engine.analyseOnDevice.mock.calls[0]?.[1]).toEqual({ pixelSpacingMm: 0.8 });

    const saved = await screen.findByRole('link', { name: /Saved to history/ });
    fireEvent.click(saved);
    expect(await screen.findByRole('heading', { level: 1, name: 'my_slice.png' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Printable report' })).toBeInTheDocument();
  });

  it('asks before sending a format the browser cannot read, and warns about DICOM headers', async () => {
    stubMeta();
    const server = vi.spyOn(api, 'analyzeSlice').mockResolvedValue(sliceResult(false));
    renderRoute('/slice?blank');
    await screen.findByRole('button', { name: 'On this device' });

    pick(new File(['x'], 'IM0001.dcm'));
    expect(await screen.findByRole('heading', { name: 'Send IM0001.dcm to the server?' })).toBeInTheDocument();
    expect(screen.getByText(/DICOM headers can hold names/)).toBeInTheDocument();
    expect(server).not.toHaveBeenCalled();
    expect(engine.analyseOnDevice).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Send to server' }));
    expect(await screen.findByText('Ran on the server')).toBeInTheDocument();
    expect(server).toHaveBeenCalledTimes(1);
  });

  it('cancelling the server request sends nothing', async () => {
    stubMeta();
    const server = vi.spyOn(api, 'analyzeSlice');
    renderRoute('/slice?blank');
    await screen.findByRole('button', { name: 'On this device' });
    pick(new File(['x'], 'brain.nii.gz'));
    fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('heading', { name: /to the server\?/ })).toBeNull();
    expect(server).not.toHaveBeenCalled();
  });

  it('server mode uploads directly, and the choice is remembered', async () => {
    stubMeta();
    const server = vi.spyOn(api, 'analyzeSlice').mockResolvedValue(sliceResult(true));
    renderRoute('/slice?blank');
    fireEvent.click(await screen.findByRole('button', { name: 'On the server' }));
    expect(localStorage.getItem('sulcus.where')).toBe('server');
    pick(new File(['x'], 'scan.png', { type: 'image/png' }));
    expect(await screen.findByText('Ran on the server')).toBeInTheDocument();
    expect(server).toHaveBeenCalledTimes(1);
    expect(engine.analyseOnDevice).not.toHaveBeenCalled();
  });
});

describe('history', () => {
  it('lists saved analyses and erases them only after confirmation', async () => {
    stubMeta();
    engine.analyseOnDevice.mockResolvedValue({ result: sliceResult(false), timings: { decodeMs: 1, inferMs: 1, postMs: 1 }, info: engine.info });
    renderRoute('/slice?blank');
    await screen.findByRole('button', { name: 'On this device' });
    pick(new File(['x'], 'first.png', { type: 'image/png' }));
    fireEvent.click(await screen.findByRole('link', { name: /Saved to history/ }));
    await screen.findByRole('heading', { level: 1, name: 'first.png' });
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('link', { name: 'History' }));

    await screen.findByRole('heading', { level: 1, name: 'History' });
    const list = await screen.findByRole('list', { name: 'Saved analyses' });
    expect(list).toHaveTextContent('first.png');
    expect(list).toHaveTextContent('Abstained');
    fireEvent.click(screen.getByRole('button', { name: 'Erase everything' }));
    expect(screen.getByText(/This cannot be undone/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Erase' }));
    await waitFor(() => expect(screen.queryByText('first.png')).toBeNull());
    expect(screen.getByText(/Nothing here yet/)).toBeInTheDocument();
  });

  it('does not save when history is switched off', async () => {
    stubMeta();
    localStorage.setItem('sulcus.history', '0');
    engine.analyseOnDevice.mockResolvedValue({ result: sliceResult(true), timings: { decodeMs: 1, inferMs: 1, postMs: 1 }, info: engine.info });
    renderRoute('/slice?blank');
    await screen.findByRole('button', { name: 'On this device' });
    pick(new File(['x'], 'private.png', { type: 'image/png' }));
    expect(await screen.findByText('Ran on this device')).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Saved to history/ })).toBeNull();
  });
});

describe('privacy page', () => {
  it('states where a scan goes in each mode', async () => {
    stubMeta();
    renderRoute('/privacy');
    expect(await screen.findByRole('heading', { level: 1, name: 'Where your scan goes' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'On this device' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'On the server' })).toBeInTheDocument();
    expect(screen.getByText(/No request carries the image or the result/)).toBeInTheDocument();
  });
});

describe('on-device evidence', () => {
  const m = { accuracy: 0.91, answered: 0.89, accuracy_when_answered: 0.96, conformal_coverage: 0.94, mean_dice: 0.78, ood_flagged: 0.05 };
  const d: OnDevice = {
    method: 'quantize_dynamic',
    size_mb: { fp32: 89.6, int8: 22.6 },
    agreement: { same_label: 0.987, same_answer_or_abstain: 0.962, same_conformal_set: 0.97, same_ood_flag: 0.98, max_prob_diff_median: 0, max_prob_diff_p95: 0.04, mask_dice_vs_fp32_mean: 0.97 },
    test_metrics: { fp32: m, int8: m },
    n_slices: 474,
    n_disagreements: 21,
    new_wrong_answers: 2,
    new_abstentions: 12,
    model_sha256: 'a'.repeat(64),
  };

  it('says when the deployment serves exactly the measured file', () => {
    render(<OnDeviceEvidence d={{ ...d, served_model_sha256: d.model_sha256, served_is_measured: true }} />);
    expect(screen.getByText(/This deployment serves exactly that file/)).toBeInTheDocument();
  });

  it('warns when the deployment serves a different build', () => {
    render(<OnDeviceEvidence d={{ ...d, served_model_sha256: 'b'.repeat(64), served_is_measured: false }} />);
    expect(screen.getByText(/This deployment serves a different build \(bbbbbbbbbbbb…\)/)).toBeInTheDocument();
    expect(screen.queryByText(/serves exactly that file/)).toBeNull();
  });
});

describe('landing page', () => {
  it('runs a dropped PNG on the device and replays the sequence on it, uploading nothing', async () => {
    stubMeta();
    vi.stubGlobal('scrollTo', vi.fn());
    const server = vi.spyOn(api, 'analyzeSlice');
    engine.analyseOnDevice.mockResolvedValue({ result: sliceResult(false), timings: { decodeMs: 5, inferMs: 300, postMs: 40 }, info: engine.info });
    renderRoute('/');
    expect(await screen.findByRole('heading', { level: 1, name: /knows when to say/ })).toBeInTheDocument();
    fireEvent.drop(document.body, { dataTransfer: { types: ['Files'], files: [new File(['x'], 'brain.png', { type: 'image/png' })] } });
    expect(await screen.findByText(/YOUR SCAN/)).toBeInTheDocument();
    expect(screen.getByText(/INT8 · THIS DEVICE/)).toBeInTheDocument();
    expect(screen.getByText(/345 MS/)).toBeInTheDocument();
    expect(screen.getByText('It hands it over.')).toBeInTheDocument(); // an abstention is a hand-over, never an answer
    expect(engine.analyseOnDevice).toHaveBeenCalledTimes(1);
    expect(server).not.toHaveBeenCalled();
    await waitFor(async () => expect((await listAnalyses()).map((a) => [a.name, a.where])).toEqual([['brain.png', 'device']]));
  });

  it('sends a DICOM dropped on the landing page to Slice analysis, which asks before uploading', async () => {
    stubMeta();
    vi.stubGlobal('scrollTo', vi.fn());
    const server = vi.spyOn(api, 'analyzeSlice');
    renderRoute('/');
    expect(await screen.findByRole('heading', { level: 1, name: /knows when to say/ })).toBeInTheDocument();
    fireEvent.drop(document.body, { dataTransfer: { types: ['Files'], files: [new File(['x'], 'IM0001.dcm')] } });
    expect(await screen.findByRole('heading', { name: 'Send IM0001.dcm to the server?' })).toBeInTheDocument();
    expect(server).not.toHaveBeenCalled();
    expect(engine.analyseOnDevice).not.toHaveBeenCalled();
  });
});
