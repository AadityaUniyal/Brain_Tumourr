import { describe, expect, it, vi } from 'vitest';
import { api, ApiError, errorMessage, request } from './client';
import { readSession, writeSession } from './session';

function respond(status: number, body: unknown, json = true) {
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(json ? JSON.stringify(body) : String(body), {
          status,
          headers: { 'Content-Type': json ? 'application/json' : 'text/plain' },
        }),
    ),
  );
}

describe('api client', () => {
  it('returns parsed JSON on success', async () => {
    respond(200, { cases: [] });
    await expect(api.cases()).resolves.toEqual({ cases: [] });
  });

  it.each([
    [401, 'unauthorized'],
    [403, 'forbidden'],
    [404, 'not_found'],
    [410, 'gone'],
    [429, 'rate_limited'],
    [503, 'unavailable'],
    [500, 'server'],
  ] as const)('maps HTTP %i to kind %s and keeps the server detail', async (status, kind) => {
    respond(status, { detail: `detail ${status}` });
    const err = await request('/api/v2/meta').catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(status);
    expect((err as ApiError).kind).toBe(kind);
    expect((err as ApiError).detail).toBe(`detail ${status}`);
  });

  it('falls back to a plain message when the error body is not JSON', async () => {
    respond(502, '<html>Bad gateway</html>', false);
    const err = (await request('/api/v2/meta').catch((e: unknown) => e)) as ApiError;
    expect(err.kind).toBe('server');
    expect(err.detail).toBeNull();
    expect(errorMessage(err)).toMatch(/server hit an error/i);
  });

  it('summarises FastAPI validation errors (array detail)', async () => {
    respond(422, { detail: [{ loc: ['body', 'age'], msg: 'bad' }] });
    const err = (await request('/api/v2/jobs').catch((e: unknown) => e)) as ApiError;
    expect(err.kind).toBe('unprocessable');
    expect(errorMessage(err)).toBe('The request had invalid fields.');
  });

  it('reports network failures as kind "network"', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))));
    const err = (await api.meta().catch((e: unknown) => e)) as ApiError;
    expect(err.kind).toBe('network');
    expect(err.status).toBe(0);
  });

  it('attaches the bearer token and clears the session on 401', async () => {
    writeSession({ token: 'tok-123', role: 'attending', name: 'A', expiresAt: Date.now() + 60_000 });
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ detail: 'expired' }), { status: 401 }));
    vi.stubGlobal('fetch', fetchMock);
    await expect(api.audit(10)).rejects.toBeInstanceOf(ApiError);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/v2/audit?limit=10');
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer tok-123');
    expect(readSession()).toBeNull();
  });

  it('does not send a token to the sign-in endpoint', async () => {
    writeSession({ token: 'old', role: 'viewer', name: 'G', expiresAt: Date.now() + 60_000 });
    const fetchMock = vi.fn(
      async () => new Response(JSON.stringify({ session_token: 't', role: 'viewer', name: 'Guest', expires_in_seconds: 10 })),
    );
    vi.stubGlobal('fetch', fetchMock);
    await api.createSession({ is_guest: true });
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect((init.headers as Record<string, string>).Authorization).toBeUndefined();
    expect(init.body).toBe('{"is_guest":true}');
  });

  it('ignores expired stored sessions', () => {
    writeSession({ token: 'x', role: 'viewer', name: 'G', expiresAt: Date.now() - 1 });
    expect(readSession()).toBeNull();
  });
});
