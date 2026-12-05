// Tiny fetch shim for VITE_MOCK=1. Intercepts /api/v2/* and /health; everything else goes to the network.
// Only imported dynamically when VITE_MOCK === '1', so none of this ships in a production build.
import type { Job, SliceAnalysis } from '../api/types';
import { caseDetailFixture, caseSummaryFixture, evidenceFixture, metaFixture, MOCK_CASE_ID, MOCK_SHA, pipeline3dMock } from './fixtures';
import { readMockSettings } from './settings';
import t1Url from './assets/t1.nii.gz?url';
import t1ceUrl from './assets/t1ce.nii.gz?url';
import t2Url from './assets/t2.nii.gz?url';
import flairUrl from './assets/flair.nii.gz?url';
import segUrl from './assets/seg.nii.gz?url';
import thumbUrl from './assets/thumb.png?url';

const FILES: Record<string, string> = {
  't1.nii.gz': t1Url,
  't1ce.nii.gz': t1ceUrl,
  't2.nii.gz': t2Url,
  'flair.nii.gz': flairUrl,
  'seg.nii.gz': segUrl,
};

type RealFetch = typeof fetch;
const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));

// In-memory state for the session.
const tokens = new Map<string, { role: 'viewer' | 'attending'; name: string }>();
const audit: { timestamp: string; event_type: string; actor_id: string; details: Record<string, unknown> }[] = [];
const jobs = new Map<string, { created: number; age: number; sex: string }>();
let failedAttempts = 0;
let thumbDataUrl: string | null = null;

function log(event_type: string, actor_id: string, details: Record<string, unknown> = {}) {
  audit.unshift({ timestamp: new Date().toISOString(), event_type, actor_id, details: { ...details, mock: true } });
}

function roleOf(init?: RequestInit) {
  const h = new Headers(init?.headers);
  const auth = h.get('Authorization');
  if (!auth?.startsWith('Bearer ')) return null;
  return tokens.get(auth.slice(7)) ?? null;
}

function requireAttending(init?: RequestInit): Response | null {
  const who = roleOf(init);
  if (!who) return json(401, { detail: 'Sign in required (mock).' });
  if (who.role !== 'attending') return json(403, { detail: 'Attending role required (mock).' });
  return null;
}

async function blobToDataUrl(b: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(r.error);
    r.readAsDataURL(b);
  });
}

interface Scenario {
  label: string;
  probabilities: Record<string, number>;
  conformal_set: string[];
  accepted: boolean;
  reasons: string[];
  distance: number;
  ellipse: { cx: number; cy: number; a: number; b: number; theta: number } | null;
}

function scenarioFor(fileName: string): Scenario {
  const n = fileName.toLowerCase();
  if (n.includes('corrupt') || n.includes('ood'))
    return {
      label: 'Glioma',
      probabilities: { Meningioma: 0.31, Glioma: 0.41, Pituitary: 0.28 },
      conformal_set: ['Meningioma', 'Glioma', 'Pituitary'],
      accepted: false,
      reasons: ['out of distribution', 'conformal set has 3 classes', 'confidence below threshold'],
      distance: 2140,
      ellipse: null,
    };
  if (n.includes('meningioma'))
    return {
      label: 'Meningioma',
      probabilities: { Meningioma: 0.58, Glioma: 0.37, Pituitary: 0.05 },
      conformal_set: ['Meningioma', 'Glioma'],
      accepted: false,
      reasons: ['conformal set has 2 classes', 'confidence below threshold'],
      distance: 96,
      ellipse: { cx: 42, cy: 40, a: 15, b: 11, theta: 0.5 },
    };
  if (n.includes('pituitary'))
    return {
      label: 'Pituitary',
      probabilities: { Meningioma: 0.01, Glioma: 0.02, Pituitary: 0.97 },
      conformal_set: ['Pituitary'],
      accepted: true,
      reasons: [],
      distance: 61,
      ellipse: { cx: 64, cy: 74, a: 9, b: 7, theta: 0.1 },
    };
  if (n.includes('glioma'))
    return {
      label: 'Glioma',
      probabilities: { Meningioma: 0.02, Glioma: 0.95, Pituitary: 0.03 },
      conformal_set: ['Glioma'],
      accepted: true,
      reasons: [],
      distance: 74,
      ellipse: { cx: 78, cy: 52, a: 13, b: 9, theta: -0.6 },
    };
  // Any other uploaded image: a fixed abstained response (mock mode has no model).
  return {
    label: 'Glioma',
    probabilities: { Meningioma: 0.34, Glioma: 0.44, Pituitary: 0.22 },
    conformal_set: ['Meningioma', 'Glioma'],
    accepted: false,
    reasons: ['conformal set has 2 classes', 'mock mode: uploaded files get a fixed response'],
    distance: 180,
    ellipse: { cx: 64, cy: 60, a: 12, b: 8, theta: 0 },
  };
}

function canvas128() {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('Canvas not available');
  return { c, ctx };
}

async function analyzeSlice(url: URL, init?: RequestInit): Promise<Response> {
  const form = init?.body;
  if (!(form instanceof FormData)) return json(422, { detail: 'Expected multipart form with "file".' });
  const file = form.get('file');
  if (!(file instanceof Blob)) return json(422, { detail: 'Missing "file".' });
  const fileName = file instanceof File ? file.name : 'upload';
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    return json(422, { detail: 'Mock mode can only read PNG/JPG images (the real API also accepts DICOM, NIfTI and MAT).' });
  }
  const spacingRaw = Number(url.searchParams.get('pixel_spacing_mm') ?? '0.8');
  const spacing = Number.isFinite(spacingRaw) && spacingRaw > 0 ? spacingRaw : 0.8;
  const s = scenarioFor(fileName);
  const factor = bitmap.width / 128; // mm per 128-space pixel = spacing * factor

  const slice = canvas128();
  slice.ctx.filter = 'grayscale(1)';
  slice.ctx.drawImage(bitmap, 0, 0, 128, 128);
  slice.ctx.filter = 'none';
  slice.ctx.fillStyle = 'rgba(255,255,255,0.85)';
  slice.ctx.font = 'bold 9px sans-serif';
  slice.ctx.fillText('MOCK', 3, 124);

  const mask = canvas128();
  mask.ctx.fillStyle = '#000';
  mask.ctx.fillRect(0, 0, 128, 128);
  const cam = canvas128();
  if (s.ellipse) {
    const e = s.ellipse;
    mask.ctx.fillStyle = '#fff';
    mask.ctx.beginPath();
    mask.ctx.ellipse(e.cx, e.cy, e.a, e.b, e.theta, 0, Math.PI * 2);
    mask.ctx.fill();
    const g = cam.ctx.createRadialGradient(e.cx + 3, e.cy - 2, 1, e.cx, e.cy, e.a * 2.2);
    g.addColorStop(0, 'rgb(255,60,30)');
    g.addColorStop(0.35, 'rgb(255,210,40)');
    g.addColorStop(0.7, 'rgb(40,170,220)');
    g.addColorStop(1, 'rgb(20,30,140)');
    cam.ctx.fillStyle = g;
  } else {
    cam.ctx.fillStyle = 'rgb(20,30,140)';
  }
  cam.ctx.fillRect(0, 0, 128, 128);

  let rano: SliceAnalysis['measurements']['rano'] = null;
  let area = 0;
  if (s.ellipse) {
    const { cx, cy, a, b, theta } = s.ellipse;
    const mm = spacing * factor;
    const cos = Math.cos(theta), sin = Math.sin(theta);
    rano = {
      major_mm: +(2 * a * mm).toFixed(1),
      minor_mm: +(2 * b * mm).toFixed(1),
      product_cm2: +((2 * a * mm * 2 * b * mm) / 100).toFixed(2),
      major_line: [
        [+(cx - a * cos).toFixed(1), +(cy - a * sin).toFixed(1)],
        [+(cx + a * cos).toFixed(1), +(cy + a * sin).toFixed(1)],
      ],
      minor_line: [
        [+(cx + b * sin).toFixed(1), +(cy - b * cos).toFixed(1)],
        [+(cx - b * sin).toFixed(1), +(cy + b * cos).toFixed(1)],
      ],
    };
    area = +(Math.PI * a * b * mm * mm).toFixed(1);
  }

  const body: SliceAnalysis = {
    prediction: { label: s.label, probabilities: s.probabilities, conformal_set: s.conformal_set, coverage_target: 0.95 },
    decision: { accepted: s.accepted, reasons: s.reasons, ood: { method: 'mahalanobis', score: s.distance, threshold: 118, is_ood: s.distance > 118, energy: -3 } },
    measurements: { pixel_spacing_mm: spacing, spacing_from_dicom: false, area_mm2: area, rano },
    images: { size: [128, 128], slice_png: slice.c.toDataURL('image/png'), mask_png: mask.c.toDataURL('image/png'), cam_png: cam.c.toDataURL('image/png') },
    model: { model_id: 'neurovision-dualhead-v2 (MOCK fixture)', sha256: MOCK_SHA },
  };
  return json(200, body);
}

async function handle(url: URL, init: RequestInit | undefined, realFetch: RealFetch): Promise<Response> {
  const p = url.pathname;
  const method = (init?.method ?? 'GET').toUpperCase();
  const settings = readMockSettings();

  if (p === '/health') return json(200, { status: 'ok', mock: true });
  if (p === '/api/v2/meta') return json(200, metaFixture(settings.model3d));
  if (p === '/api/v2/evidence')
    return json(200, { ...evidenceFixture, pipeline_3d: settings.evidence3d === 'mock' ? pipeline3dMock : null });

  if (p === '/api/v2/auth/session' && method === 'POST') {
    const body = JSON.parse(String(init?.body ?? '{}')) as { is_guest?: boolean; name?: string; access_code?: string };
    if (failedAttempts >= 5) return json(429, { detail: 'Too many sign-in attempts. Try again in a minute.' });
    if (body.is_guest) {
      const token = `mock-viewer-${crypto.randomUUID()}`;
      tokens.set(token, { role: 'viewer', name: 'Guest' });
      log('auth.session', 'guest', { role: 'viewer' });
      return json(200, { session_token: token, role: 'viewer', name: 'Guest', expires_in_seconds: 28800 });
    }
    // Mock rule: any non-empty name and an access code of 4+ characters is accepted, except "0000".
    const name = (body.name ?? '').trim();
    const code = body.access_code ?? '';
    if (!name || code.length < 4 || code === '0000') {
      failedAttempts++;
      log('auth.failed', name || 'unknown', {});
      return json(401, { detail: 'Name or access code not accepted.' });
    }
    failedAttempts = 0;
    const token = `mock-attending-${crypto.randomUUID()}`;
    tokens.set(token, { role: 'attending', name });
    log('auth.session', name, { role: 'attending' });
    return json(200, { session_token: token, role: 'attending', name, expires_in_seconds: 28800 });
  }

  if (p === '/api/v2/slice/analyze' && method === 'POST') {
    const r = await analyzeSlice(url, init);
    log('slice.analyze', roleOf(init)?.name ?? 'anonymous', { status: r.status });
    return r;
  }

  if (p === '/api/v2/cases') {
    if (settings.cases === 'empty') return json(200, { cases: [] });
    if (!thumbDataUrl) thumbDataUrl = await blobToDataUrl(await (await realFetch(thumbUrl)).blob());
    return json(200, { cases: [caseSummaryFixture(thumbDataUrl)] });
  }
  const fileMatch = p.match(/^\/api\/v2\/cases\/([^/]+)\/files\/([a-z0-9_]+\.nii\.gz)$/);
  if (fileMatch) {
    const asset = fileMatch[1] === MOCK_CASE_ID ? FILES[fileMatch[2] ?? ''] : undefined;
    if (!asset) return json(404, { detail: 'File not found (mock).' });
    const bytes = await (await realFetch(asset)).arrayBuffer();
    return new Response(bytes, { status: 200, headers: { 'Content-Type': 'application/gzip' } });
  }
  const caseMatch = p.match(/^\/api\/v2\/cases\/([^/]+)$/);
  if (caseMatch) {
    if (decodeURIComponent(caseMatch[1] ?? '') !== MOCK_CASE_ID || settings.cases === 'empty')
      return json(404, { detail: 'Case not found.' });
    return json(200, caseDetailFixture());
  }

  if (p === '/api/v2/jobs' && method === 'POST') {
    const denied = requireAttending(init);
    if (denied) return denied;
    if (settings.model3d !== 'active') return json(503, { detail: '3D pipeline not trained yet' });
    const form = init?.body instanceof FormData ? init.body : null;
    for (const k of ['t1', 't1ce', 't2', 'flair']) if (!(form?.get(k) instanceof Blob)) return json(422, { detail: `Missing file "${k}".` });
    const job_id = `mock-job-${crypto.randomUUID().slice(0, 8)}`;
    jobs.set(job_id, { created: Date.now(), age: Number(form?.get('age')), sex: String(form?.get('sex')) });
    log('job.create', roleOf(init)?.name ?? '?', { job_id });
    return json(202, { job_id });
  }
  const jobMatch = p.match(/^\/api\/v2\/jobs\/([^/]+)$/);
  if (jobMatch) {
    const id = decodeURIComponent(jobMatch[1] ?? '');
    const j = jobs.get(id);
    if (!j) return json(404, { detail: 'Job not found.' });
    const t = Date.now() - j.created;
    const job: Job =
      t < 2500
        ? { job_id: id, status: 'queued', case_id: null, error: null }
        : t < 7000
          ? { job_id: id, status: 'running', case_id: null, error: null }
          : { job_id: id, status: 'done', case_id: MOCK_CASE_ID, error: null };
    return json(200, job);
  }

  if (p === '/api/v2/audit') {
    const denied = requireAttending(init);
    if (denied) return denied;
    const limit = Number(url.searchParams.get('limit') ?? '50');
    return json(200, { events: audit.slice(0, limit) });
  }

  return json(404, { detail: `No mock handler for ${method} ${p}` });
}

export function installMockFetch(): void {
  const realFetch: RealFetch = window.fetch.bind(window);
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const url = new URL(raw, window.location.href);
    if (url.origin !== window.location.origin || !(url.pathname.startsWith('/api/v2/') || url.pathname === '/health')) {
      return realFetch(input, init);
    }
    await delay(url.pathname.includes('/files/') ? 50 : 220);
    return handle(url, init, realFetch);
  };
  log('mock.start', 'system');
  console.info('[sulcus] MOCK mode: /api/v2 is served by in-browser fixtures.');
}
