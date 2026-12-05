import type { Pipeline3dRow, Pipeline3dSummary } from '../api/types';

export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
export const num = (v: number, digits = 2) => v.toFixed(digits);
/** "88.2% (81.0–93.7%)" or "0.528 (0.455–0.592)"; the CI part is omitted when bounds are missing. */
export function withCI(m: { value: number; ci_low: number | null; ci_high: number | null }, asPct = true, digits = asPct ? 1 : 3) {
  const f = (v: number) => (asPct ? pct(v, digits) : num(v, digits));
  return m.ci_low != null && m.ci_high != null ? `${f(m.value)} (${f(m.ci_low)}–${f(m.ci_high)})` : f(m.value);
}
export const shortHash = (h: string | null | undefined) => (h ? `${h.slice(0, 12)}…` : 'none');

/** Accepts `{tasks: {...}}` or a bare `{task: rows}` object (see ASSUMPTION in api/types.ts). */
export function normalisePipeline3d(p: Pipeline3dSummary | Record<string, Pipeline3dRow[]> | null): Record<string, Pipeline3dRow[]> | null {
  if (!p) return null;
  const tasks = 'tasks' in p && p.tasks && !Array.isArray(p.tasks) ? (p as Pipeline3dSummary).tasks : (p as Record<string, Pipeline3dRow[]>);
  const out: Record<string, Pipeline3dRow[]> = {};
  for (const [k, v] of Object.entries(tasks)) {
    if (Array.isArray(v)) out[k] = v;
    // src/pipeline/evaluation/report.py writes {"rows": [...], "reliability": ..., "decision_curve": ...} per task.
    else if (v && typeof v === 'object' && Array.isArray((v as { rows?: unknown }).rows)) out[k] = (v as { rows: Pipeline3dRow[] }).rows;
  }
  return out;
}

export const isMock = import.meta.env.VITE_MOCK === '1';
