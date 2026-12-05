import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';
import { api } from '../api/client';
import { onSessionChange, readSession, writeSession, type StoredSession } from '../api/session';

interface AuthValue {
  session: StoredSession | null;
  signInGuest: () => Promise<void>;
  signInAttending: (name: string, accessCode: string) => Promise<void>;
  signOut: () => void;
  dialogOpen: boolean;
  openDialog: () => void;
  closeDialog: () => void;
}

const AuthContext = createContext<AuthValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<StoredSession | null>(() => readSession());
  const [dialogOpen, setDialogOpen] = useState(false);

  useEffect(() => onSessionChange(setSession), []);
  // Expire the session client-side when its lifetime ends.
  useEffect(() => {
    if (!session) return;
    const ms = session.expiresAt - Date.now();
    const t = window.setTimeout(() => writeSession(null), Math.max(0, Math.min(ms, 2 ** 31 - 1)));
    return () => window.clearTimeout(t);
  }, [session]);

  const store = (r: Awaited<ReturnType<typeof api.createSession>>) =>
    writeSession({ token: r.session_token, role: r.role, name: r.name, expiresAt: Date.now() + r.expires_in_seconds * 1000 });

  const signInGuest = useCallback(async () => store(await api.createSession({ is_guest: true })), []);
  const signInAttending = useCallback(
    async (name: string, accessCode: string) => store(await api.createSession({ is_guest: false, name, access_code: accessCode })),
    [],
  );
  const signOut = useCallback(() => writeSession(null), []);

  const value = useMemo<AuthValue>(
    () => ({
      session,
      signInGuest,
      signInAttending,
      signOut,
      dialogOpen,
      openDialog: () => setDialogOpen(true),
      closeDialog: () => setDialogOpen(false),
    }),
    [session, signInGuest, signInAttending, signOut, dialogOpen],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthValue {
  const v = useContext(AuthContext);
  if (!v) throw new Error('useAuth must be used inside <AuthProvider>');
  return v;
}
