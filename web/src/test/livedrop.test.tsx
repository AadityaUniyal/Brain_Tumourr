import { act, fireEvent, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { api } from '../api/client';
import { deliverFile, isScanFile, takePendingFile } from '../lib/liveDrop';
import { meta, sliceResult } from './fixtures';
import { renderRoute, stubFetch } from './utils';

describe('live drop', () => {
  it('accepts scan formats by type or extension and rejects others', () => {
    expect(isScanFile(new File(['x'], 'a.png', { type: 'image/png' }))).toBe(true);
    expect(isScanFile(new File(['x'], 'IM0001.dcm'))).toBe(true);
    expect(isScanFile(new File(['x'], 'vol.nii.gz'))).toBe(true);
    expect(isScanFile(new File(['x'], 'case.mat'))).toBe(true);
    expect(isScanFile(new File(['x'], 'notes.txt', { type: 'text/plain' }))).toBe(false);
    expect(isScanFile(new File(['x'], 'photo.gif', { type: 'image/gif' }))).toBe(false);
  });

  it('parks a file when no page claims it, and hands it over once', () => {
    const f = new File(['x'], 'a.png', { type: 'image/png' });
    expect(deliverFile(f)).toBe(false);
    expect(takePendingFile()).toBe(f);
    expect(takePendingFile()).toBeNull();
  });

  it('a scan dropped on a page that cannot analyse it opens Slice analysis and runs it', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/cases') return { status: 200, body: { cases: [], status: 'not_trained' } };
      return undefined;
    });
    const analyze = vi.spyOn(api, 'analyzeSlice').mockResolvedValue(sliceResult(true));
    renderRoute('/cases');
    await screen.findByRole('button', { name: 'Menu' });
    const file = new File(['x'], 'my_scan.png', { type: 'image/png' });
    const dataTransfer = { types: ['Files'], files: [file] };
    act(() => {
      fireEvent.dragEnter(window, { dataTransfer });
    });
    expect(document.querySelector('.dropveil')).toHaveClass('is-on');
    act(() => {
      fireEvent.drop(document.body, { dataTransfer });
    });
    expect(await screen.findByRole('heading', { level: 2, name: 'Glioma' })).toBeInTheDocument();
    expect(analyze).toHaveBeenCalledTimes(1);
    expect(analyze.mock.calls[0]?.[1]).toBe('my_scan.png');
    expect(screen.getByText('my_scan.png')).toBeInTheDocument();
    analyze.mockRestore();
  });
});

describe('landing sequence', () => {
  it('replays on a scan dropped on the landing page, using the live analysis', async () => {
    stubFetch((url) => (url.pathname === '/api/v2/meta' ? { status: 200, body: meta } : undefined));
    vi.stubGlobal('scrollTo', vi.fn());
    const analyze = vi.spyOn(api, 'analyzeSlice').mockResolvedValue(sliceResult(false));
    renderRoute('/');
    expect(await screen.findByRole('heading', { level: 1, name: /knows when to say/ })).toBeInTheDocument();
    const file = new File(['x'], 'brain.png', { type: 'image/png' });
    act(() => {
      fireEvent.drop(document.body, { dataTransfer: { types: ['Files'], files: [file] } });
    });
    expect(await screen.findByText(/YOUR SCAN/)).toBeInTheDocument();
    expect(analyze).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/brain\.png/)).toBeInTheDocument();
    // an abstention is shown as a hand-over, never as an answer
    expect(screen.getByText('It hands it over.')).toBeInTheDocument();
    expect(screen.getByText(/ABSTAIN → HUMAN/)).toBeInTheDocument();
    analyze.mockRestore();
  });
});
