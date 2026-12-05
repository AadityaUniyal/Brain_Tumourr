import type { Role } from './types';

// Session is kept in sessionStorage only (cleared when the tab closes). Never in localStorage.
const KEY = 'sulcus.session';

export interface StoredSession {
  token: string;
  role: Role;
  name: string;
  expiresAt: number; // epoch ms
}

type Listener = (s: StoredSession | null) => void;
const listeners = new Set<Listener>();

export function readSession(now = Date.now()): StoredSession | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    if (!raw) return null;
    const s = JSON.parse(raw) as StoredSession;
    if (typeof s.token !== 'string' || typeof s.expiresAt !== 'number' || s.expiresAt <= now) {
      sessionStorage.removeItem(KEY);
      return null;
    }
    return s;
  } catch {
    return null;
  }
}

export function writeSession(s: StoredSession | null): void {
  if (s) sessionStorage.setItem(KEY, JSON.stringify(s));
  else sessionStorage.removeItem(KEY);
  listeners.forEach((l) => l(s));
}

export function onSessionChange(l: Listener): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}
