import { describe, expect, it } from 'vitest';
import { api } from '../api/client';
import { sliceResult } from './fixtures';
import { stubFetch } from './utils';

const analyses = (fetch: ReturnType<typeof stubFetch>) =>
  fetch.mock.calls.map(([u]) => String(u)).filter((u) => /\/explorer\/\d+\/analyze/.test(u));

describe('held-out slice analysis requests', () => {
  it('one request serves every component that shows the same slice, with one measured round trip', async () => {
    const fetch = stubFetch((url) => (url.pathname === '/api/v2/explorer/395/analyze' ? { status: 200, body: sliceResult(true) } : undefined));
    const [a, b, c] = await Promise.all([api.runExplorerSlice(395), api.analyzeExplorerSlice(395), api.runExplorerSlice(395)]);
    const later = await api.runExplorerSlice(395);
    expect(analyses(fetch)).toHaveLength(1);
    expect(b).toBe(a.analysis);
    expect(c).toBe(a);
    expect(later.ms).toBe(a.ms);
    expect(a.ms).toBeGreaterThanOrEqual(0);
  });

  it('different slices are separate requests', async () => {
    const fetch = stubFetch((url) => (url.pathname.endsWith('/analyze') ? { status: 200, body: sliceResult(true) } : undefined));
    await Promise.all([api.analyzeExplorerSlice(1), api.analyzeExplorerSlice(2)]);
    expect(analyses(fetch)).toHaveLength(2);
  });

  it('a failed request is not kept, so trying again asks the server again', async () => {
    let fail = true;
    const fetch = stubFetch((url) =>
      url.pathname === '/api/v2/explorer/7/analyze' ? (fail ? { status: 503, body: { detail: 'starting' } } : { status: 200, body: sliceResult(false) }) : undefined,
    );
    await expect(api.analyzeExplorerSlice(7)).rejects.toMatchObject({ kind: 'unavailable' });
    fail = false;
    await expect(api.analyzeExplorerSlice(7)).resolves.toMatchObject({ decision: sliceResult(false).decision });
    expect(analyses(fetch)).toHaveLength(2);
  });

  it('keeps only the most recent slices', async () => {
    const fetch = stubFetch((url) => (url.pathname.endsWith('/analyze') ? { status: 200, body: sliceResult(true) } : undefined));
    for (let id = 0; id < 9; id++) await api.analyzeExplorerSlice(id); // 0 is the oldest and is dropped
    await api.analyzeExplorerSlice(8);
    await api.analyzeExplorerSlice(0);
    expect(analyses(fetch)).toHaveLength(10);
  });
});
