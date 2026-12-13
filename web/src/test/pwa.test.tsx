import { act, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { api } from '../api/client';
import { SHARE_CACHE, SHARE_KEY, takeSharedFile } from '../lib/pwa';
import { meta, sliceResult } from './fixtures';
import { renderRoute, stubFetch } from './utils';

/** A minimal CacheStorage holding one parked share, as the service worker leaves it. */
function stubShareCache(file: File | null) {
  const store = new Map<string, Response>();
  if (file)
    store.set(SHARE_KEY, new Response('abc', { headers: { 'content-type': file.type, 'x-file-name': encodeURIComponent(file.name) } }));
  const opened: string[] = [];
  vi.stubGlobal('caches', {
    open: async (name: string) => {
      opened.push(name);
      return {
        match: async (k: string) => store.get(k),
        delete: async (k: string) => store.delete(k),
      };
    },
  });
  return { store, opened };
}

const stubMeta = () =>
  stubFetch((url) => (url.pathname === '/api/v2/meta' ? { status: 200, body: meta } : undefined));

afterEach(() => {
  vi.unstubAllGlobals();
  window.history.replaceState(null, '', '/');
});

describe('installed app', () => {
  it('hands over a shared scan once, with its name', async () => {
    const { store, opened } = stubShareCache(new File(['abc'], 'shared scan.png', { type: 'image/png' }));
    const f = await takeSharedFile();
    expect(opened).toContain(SHARE_CACHE);
    expect(f?.name).toBe('shared scan.png');
    expect(f?.type).toBe('image/png');
    expect(store.size).toBe(0);
    expect(await takeSharedFile()).toBeNull();
  });

  it('a scan shared to the app opens in Slice analysis and runs on the model', async () => {
    stubShareCache(new File(['abc'], 'from_gallery.png', { type: 'image/png' }));
    stubMeta();
    const analyze = vi.spyOn(api, 'analyzeSlice').mockResolvedValue(sliceResult(false));
    window.history.replaceState(null, '', '/slice?shared=1');
    renderRoute('/slice?shared=1');
    await waitFor(() => expect(analyze).toHaveBeenCalled());
    expect(analyze.mock.calls[0]?.[1]).toBe('from_gallery.png');
    expect(window.location.search).toBe('');
  });

  it('shows an offline notice while the connection is down', async () => {
    stubMeta();
    renderRoute('/evidence');
    await screen.findByRole('button', { name: 'Menu' });
    expect(screen.queryByText(/Offline\./)).toBeNull();
    act(() => {
      vi.spyOn(navigator, 'onLine', 'get').mockReturnValue(false);
      window.dispatchEvent(new Event('offline'));
    });
    expect(screen.getByText(/Offline\./)).toBeInTheDocument();
    act(() => {
      window.dispatchEvent(new Event('online'));
    });
    expect(screen.queryByText(/Offline\./)).toBeNull();
  });

  it('offers an install button only when the browser allows it', async () => {
    stubMeta();
    renderRoute('/evidence');
    await screen.findByRole('button', { name: 'Menu' });
    expect(screen.queryByRole('button', { name: 'Install app' })).toBeNull();
    const prompt = vi.fn().mockResolvedValue(undefined);
    const evt = Object.assign(new Event('beforeinstallprompt', { cancelable: true }), {
      prompt,
      userChoice: Promise.resolve({ outcome: 'accepted' as const }),
    });
    act(() => {
      window.dispatchEvent(evt);
    });
    const btn = screen.getByRole('button', { name: 'Install app' });
    await act(async () => {
      btn.click();
    });
    expect(prompt).toHaveBeenCalled();
    expect(screen.queryByRole('button', { name: 'Install app' })).toBeNull();
  });
});
