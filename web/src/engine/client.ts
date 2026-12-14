/**
 * Main-thread side of the on-device engine: one worker, loaded on first use, with a small store the UI subscribes to.
 */
import { useSyncExternalStore } from 'react';
import type { SliceAnalysis } from '../api/types';
import type { EngineInfo, FromWorker, Timings, ToWorker } from './protocol';

export type { EngineInfo, Timings } from './protocol';

export type EngineState =
  | { status: 'idle' }
  | { status: 'loading'; loaded: number; total: number }
  | { status: 'ready'; info: EngineInfo }
  | { status: 'error'; message: string };

/** Formats the browser can decode itself. DICOM, NIfTI and MAT need the server's readers. */
export function canRunOnDevice(file: { name: string; type: string }): boolean {
  return /\.(png|jpe?g|bmp)$/i.test(file.name) || /^image\/(png|jpeg|bmp)$/.test(file.type);
}

export function engineSupported(): boolean {
  return (
    typeof Worker !== 'undefined' &&
    typeof WebAssembly === 'object' &&
    typeof OffscreenCanvas !== 'undefined' &&
    typeof createImageBitmap === 'function' &&
    typeof crypto !== 'undefined' &&
    !!crypto.subtle
  );
}

let state: EngineState = { status: 'idle' };
const listeners = new Set<() => void>();
const set = (s: EngineState) => {
  state = s;
  listeners.forEach((l) => l());
};

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<number, { resolve: (v: { result: SliceAnalysis; timings: Timings; info: EngineInfo }) => void; reject: (e: Error) => void }>();
let readyWaiters: { resolve: (i: EngineInfo) => void; reject: (e: Error) => void }[] = [];

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module', name: 'sulcus-engine' });
  worker.onmessage = (e: MessageEvent<FromWorker>) => {
    const m = e.data;
    if (m.type === 'progress') {
      if (state.status !== 'ready') set({ status: 'loading', loaded: m.loaded, total: m.total });
    } else if (m.type === 'ready') {
      set({ status: 'ready', info: m.info });
      readyWaiters.forEach((w) => w.resolve(m.info));
      readyWaiters = [];
    } else if (m.type === 'result') {
      set({ status: 'ready', info: m.info });
      pending.get(m.id)?.resolve({ result: m.result, timings: m.timings, info: m.info });
      pending.delete(m.id);
    } else if (m.type === 'error') {
      const err = new Error(m.message);
      if (m.id !== undefined) {
        pending.get(m.id)?.reject(err);
        pending.delete(m.id);
        if (state.status === 'loading') set({ status: 'error', message: m.message });
      } else {
        set({ status: 'error', message: m.message });
        readyWaiters.forEach((w) => w.reject(err));
        readyWaiters = [];
      }
    }
  };
  worker.onerror = (e) => {
    const err = new Error(e.message || 'The on-device engine stopped.');
    set({ status: 'error', message: err.message });
    pending.forEach((p) => p.reject(err));
    pending.clear();
    readyWaiters.forEach((w) => w.reject(err));
    readyWaiters = [];
    worker?.terminate();
    worker = null;
  };
  return worker;
}

const send = (m: ToWorker) => getWorker().postMessage(m);

/** Downloads (once; the service worker keeps it) and starts the on-device model. */
export function prepareEngine(): Promise<EngineInfo> {
  if (state.status === 'ready') return Promise.resolve(state.info);
  return new Promise((resolve, reject) => {
    readyWaiters.push({ resolve, reject });
    if (state.status !== 'loading') set({ status: 'loading', loaded: 0, total: 0 });
    send({ type: 'load' });
  });
}

export function analyseOnDevice(
  file: Blob,
  opts: { pixelSpacingMm: number; sliceThicknessMm?: number },
): Promise<{ result: SliceAnalysis; timings: Timings; info: EngineInfo }> {
  const id = ++seq;
  if (state.status !== 'ready') set({ status: 'loading', loaded: 0, total: 0 });
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    send({ type: 'analyse', id, file, pixelSpacingMm: opts.pixelSpacingMm, sliceThicknessMm: opts.sliceThicknessMm ?? 3 });
  });
}

export function useEngine(): EngineState {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => state,
    () => state,
  );
}
