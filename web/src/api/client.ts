// The single place that talks HTTP: base path, auth header, error normalisation.
import { readSession, writeSession } from './session';
import type {
  Explorer,
  AuditLog,
  CaseDetail,
  CaseList,
  Evidence,
  Job,
  JobCreated,
  Meta,
  SessionRequest,
  SessionResponse,
  Sex,
  SliceAnalysis,
} from './types';

export const API_BASE = '/api/v2';

export type ApiErrorKind =
  | 'network'
  | 'bad_request'
  | 'unauthorized'
  | 'forbidden'
  | 'not_found'
  | 'gone'
  | 'too_large'
  | 'unprocessable'
  | 'rate_limited'
  | 'unavailable'
  | 'server'
  | 'invalid_response';

export class ApiError extends Error {
  readonly status: number; // 0 for network failures
  readonly kind: ApiErrorKind;
  readonly detail: string | null;

  constructor(status: number, kind: ApiErrorKind, detail: string | null, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.kind = kind;
    this.detail = detail;
  }
}

function kindFor(status: number): ApiErrorKind {
  switch (status) {
    case 400: return 'bad_request';
    case 401: return 'unauthorized';
    case 403: return 'forbidden';
    case 404: return 'not_found';
    case 410: return 'gone';
    case 413: return 'too_large';
    case 422: return 'unprocessable';
    case 429: return 'rate_limited';
    case 503: return 'unavailable';
    default: return status >= 500 ? 'server' : 'bad_request';
  }
}

const FALLBACK: Record<ApiErrorKind, string> = {
  network: 'Could not reach the Sulcus server. Check that the API is running.',
  bad_request: 'The request was not accepted.',
  unauthorized: 'You need to sign in (or your session has expired).',
  forbidden: 'Your role does not allow this action. Sign in as attending.',
  not_found: 'Not found.',
  gone: 'This feature has been withdrawn.',
  too_large: 'The file is too large.',
  unprocessable: 'The input could not be processed.',
  rate_limited: 'Too many attempts. Wait a minute and try again.',
  unavailable: 'This service is not available yet.',
  server: 'The server hit an error. Try again later.',
  invalid_response: 'The server sent an unexpected response.',
};

/** A user-facing message: the server's `detail` when present, else a plain fallback. */
export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.kind === 'rate_limited') return err.detail ? `${err.detail} (rate limited)` : FALLBACK.rate_limited;
    return err.detail ?? FALLBACK[err.kind];
  }
  if (err instanceof Error) return err.message;
  return 'Unexpected error.';
}

export interface RequestOptions {
  method?: 'GET' | 'POST';
  query?: Record<string, string | number | undefined>;
  json?: unknown;
  form?: FormData;
  auth?: boolean; // attach bearer token if a session exists (default true)
  signal?: AbortSignal;
}

export async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const { method = 'GET', query, json, form, auth = true, signal } = opts;
  let url = path.startsWith('/') ? path : `${API_BASE}/${path}`;
  if (query) {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(query)) if (v !== undefined) qs.set(k, String(v));
    const s = qs.toString();
    if (s) url += `?${s}`;
  }
  const headers: Record<string, string> = { Accept: 'application/json' };
  const session = auth ? readSession() : null;
  if (session) headers.Authorization = `Bearer ${session.token}`;
  let body: BodyInit | undefined;
  if (json !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(json);
  } else if (form) {
    body = form; // browser sets multipart boundary
  }

  let res: Response;
  try {
    res = await fetch(url, { method, headers, body, signal });
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError(0, 'network', null, FALLBACK.network);
  }

  if (!res.ok) {
    let detail: string | null = null;
    try {
      const data: unknown = await res.json();
      if (data && typeof data === 'object' && 'detail' in data) {
        const d = (data as { detail: unknown }).detail;
        // FastAPI validation errors put an array in `detail`.
        detail = typeof d === 'string' ? d : Array.isArray(d) ? 'The request had invalid fields.' : null;
      }
    } catch {
      /* non-JSON error body */
    }
    const kind = kindFor(res.status);
    // A 401 on an authenticated call means the stored token is no longer valid.
    if (kind === 'unauthorized' && session) writeSession(null);
    throw new ApiError(res.status, kind, detail, detail ?? FALLBACK[kind]);
  }

  try {
    return (await res.json()) as T;
  } catch {
    throw new ApiError(res.status, 'invalid_response', null, FALLBACK.invalid_response);
  }
}

/**
 * A held-out test slice's analysis depends only on the slice and the deployed model, and the landing page shows the same
 * slice three ways (scan sequence, light box, decision story). One request per slice serves them all; `ms` is that request's
 * measured round trip, so every caller shows a real latency. The last few results are kept; a failed request is not.
 */
export type ExplorerRun = { analysis: SliceAnalysis; ms: number };
const explorerRuns = new Map<number, Promise<ExplorerRun>>();
const EXPLORER_RUNS_KEPT = 8;

function runExplorerSlice(id: number): Promise<ExplorerRun> {
  const kept = explorerRuns.get(id);
  if (kept) {
    explorerRuns.delete(id); // most recently used goes last
    explorerRuns.set(id, kept);
    return kept;
  }
  const t0 = performance.now();
  const run = request<SliceAnalysis>(`${API_BASE}/explorer/${id}/analyze`, { method: 'POST' }).then((analysis) => ({
    analysis,
    ms: Math.round(performance.now() - t0),
  }));
  explorerRuns.set(id, run);
  run.catch(() => {
    if (explorerRuns.get(id) === run) explorerRuns.delete(id);
  });
  for (const k of explorerRuns.keys()) {
    if (explorerRuns.size <= EXPLORER_RUNS_KEPT) break;
    explorerRuns.delete(k);
  }
  return run;
}

/** For tests: forget kept explorer analyses. */
export function forgetExplorerRuns() {
  explorerRuns.clear();
}

export const api = {
  meta: (signal?: AbortSignal) => request<Meta>(`${API_BASE}/meta`, { signal }),
  evidence: (signal?: AbortSignal) => request<Evidence>(`${API_BASE}/evidence`, { signal }),
  analyzeSlice: (file: Blob, fileName: string, pixelSpacingMm?: number, sliceThicknessMm?: number) => {
    const form = new FormData();
    form.append('file', file, fileName);
    return request<SliceAnalysis>(`${API_BASE}/slice/analyze`, {
      method: 'POST',
      form,
      query: { pixel_spacing_mm: pixelSpacingMm, slice_thickness_mm: sliceThicknessMm },
    });
  },
  explorer: (signal?: AbortSignal) => request<Explorer>(`${API_BASE}/explorer`, { signal }),
  analyzeExplorerSlice: (id: number) => runExplorerSlice(id).then((r) => r.analysis),
  /** The same shared request, with its measured round trip. */
  runExplorerSlice,
  cases: (signal?: AbortSignal) => request<CaseList>(`${API_BASE}/cases`, { signal }),
  caseDetail: (id: string, signal?: AbortSignal) =>
    request<CaseDetail>(`${API_BASE}/cases/${encodeURIComponent(id)}`, { signal }),
  createJob: (files: { t1: File; t1ce: File; t2: File; flair: File }, age: number, sex: Sex) => {
    const form = new FormData();
    (Object.keys(files) as (keyof typeof files)[]).forEach((k) => form.append(k, files[k], files[k].name));
    form.append('age', String(age));
    form.append('sex', sex);
    return request<JobCreated>(`${API_BASE}/jobs`, { method: 'POST', form });
  },
  job: (id: string, signal?: AbortSignal) => request<Job>(`${API_BASE}/jobs/${encodeURIComponent(id)}`, { signal }),
  createSession: (body: SessionRequest) =>
    request<SessionResponse>(`${API_BASE}/auth/session`, { method: 'POST', json: body, auth: false }),
  audit: (limit = 50, signal?: AbortSignal) => request<AuditLog>(`${API_BASE}/audit`, { query: { limit }, signal }),
};
