/**
 * History of analyses, kept in this browser only (IndexedDB). Nothing here is sent to the server.
 * Without IndexedDB (private windows in some browsers, tests) it falls back to memory for the session.
 */
import { useEffect, useState } from 'react';
import type { SliceAnalysis } from '../api/types';

export type Where = 'device' | 'server';

const WHERE_KEY = 'sulcus.where';
/** Where the visitor chose to run analyses of their own scans: this device unless they picked the server. */
export function preferredWhere(): Where {
  try {
    return localStorage.getItem(WHERE_KEY) === 'server' ? 'server' : 'device';
  } catch {
    return 'device';
  }
}
export function setPreferredWhere(w: Where): void {
  try {
    localStorage.setItem(WHERE_KEY, w);
  } catch {
    // private mode: the choice lasts for this page
  }
}

export interface SavedAnalysis {
  id: string;
  createdAt: number;
  name: string;
  where: Where;
  ms: number | null;
  note: string;
  result: SliceAnalysis;
}

const DB = 'sulcus';
const STORE = 'analyses';
const HISTORY_KEY = 'sulcus.history';

const memory = new Map<string, SavedAnalysis>();
const listeners = new Set<() => void>();
const changed = () => listeners.forEach((l) => l());

function hasIdb(): boolean {
  return typeof indexedDB !== 'undefined';
}

let dbp: Promise<IDBDatabase> | null = null;
function db(): Promise<IDBDatabase> {
  if (dbp) return dbp;
  dbp = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => {
      const s = req.result.createObjectStore(STORE, { keyPath: 'id' });
      s.createIndex('createdAt', 'createdAt');
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Could not open on-device storage'));
  });
  return dbp;
}

async function tx<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const d = await db();
  return new Promise((resolve, reject) => {
    const t = d.transaction(STORE, mode);
    const req = fn(t.objectStore(STORE));
    t.oncomplete = () => resolve(req.result);
    t.onerror = () => reject(t.error ?? new Error('On-device storage failed'));
  });
}

export function historyEnabled(): boolean {
  try {
    return localStorage.getItem(HISTORY_KEY) !== '0';
  } catch {
    return true;
  }
}

export function setHistoryEnabled(on: boolean) {
  try {
    localStorage.setItem(HISTORY_KEY, on ? '1' : '0');
  } catch {
    // storage blocked: the setting lasts for this page only
  }
  changed();
}

const newId = () => (typeof crypto !== 'undefined' && 'randomUUID' in crypto ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`);

export async function saveAnalysis(a: Omit<SavedAnalysis, 'id' | 'createdAt' | 'note'>): Promise<SavedAnalysis> {
  const rec: SavedAnalysis = { ...a, id: newId(), createdAt: Date.now(), note: '' };
  if (hasIdb()) await tx('readwrite', (s) => s.put(rec));
  else memory.set(rec.id, rec);
  changed();
  return rec;
}

export async function listAnalyses(): Promise<SavedAnalysis[]> {
  const all = hasIdb() ? await tx('readonly', (s) => s.getAll() as IDBRequest<SavedAnalysis[]>) : [...memory.values()];
  return all.sort((a, b) => b.createdAt - a.createdAt);
}

export async function getAnalysis(id: string): Promise<SavedAnalysis | null> {
  if (!hasIdb()) return memory.get(id) ?? null;
  return (await tx('readonly', (s) => s.get(id) as IDBRequest<SavedAnalysis | undefined>)) ?? null;
}

export async function updateNote(id: string, note: string): Promise<void> {
  const rec = await getAnalysis(id);
  if (!rec) return;
  const next = { ...rec, note };
  if (hasIdb()) await tx('readwrite', (s) => s.put(next));
  else memory.set(id, next);
  changed();
}

export async function deleteAnalysis(id: string): Promise<void> {
  if (hasIdb()) await tx('readwrite', (s) => s.delete(id));
  else memory.delete(id);
  changed();
}

export async function clearAnalyses(): Promise<void> {
  if (hasIdb()) await tx('readwrite', (s) => s.clear());
  else memory.clear();
  changed();
}

export function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

/** The saved analyses, newest first; `null` while loading. Re-reads after any change. */
export function useHistory(): { items: SavedAnalysis[] | null; error: unknown } {
  const [items, setItems] = useState<SavedAnalysis[] | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    let live = true;
    const load = () =>
      listAnalyses().then(
        (v) => live && setItems(v),
        (e: unknown) => live && setError(e),
      );
    void load();
    const off = subscribe(() => void load());
    return () => {
      live = false;
      off();
    };
  }, []);
  return { items, error };
}
