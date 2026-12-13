import { useEffect, useState } from 'react';

/** Registers the service worker in production builds only (never in dev, tests or mock mode). */
export function registerServiceWorker() {
  if (!import.meta.env.PROD || import.meta.env.VITE_MOCK === '1') return;
  if (!('serviceWorker' in navigator)) return;
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js').catch(() => {
      // The app works without it; installing and offline fallback are extras.
    });
  });
}

interface InstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed' }>;
}

/** The browser's install prompt, when it offers one. `install` is null when the app cannot be installed (or already is). */
export function useInstallPrompt(): { install: (() => Promise<void>) | null } {
  const [evt, setEvt] = useState<InstallPromptEvent | null>(null);
  useEffect(() => {
    const onPrompt = (e: Event) => {
      e.preventDefault();
      setEvt(e as InstallPromptEvent);
    };
    const onInstalled = () => setEvt(null);
    window.addEventListener('beforeinstallprompt', onPrompt);
    window.addEventListener('appinstalled', onInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', onPrompt);
      window.removeEventListener('appinstalled', onInstalled);
    };
  }, []);
  if (!evt) return { install: null };
  return {
    install: async () => {
      await evt.prompt();
      await evt.userChoice.catch(() => undefined);
      setEvt(null);
    },
  };
}

export function useOnline(): boolean {
  const [online, setOnline] = useState(() => (typeof navigator === 'undefined' ? true : navigator.onLine));
  useEffect(() => {
    const up = () => setOnline(true);
    const down = () => setOnline(false);
    window.addEventListener('online', up);
    window.addEventListener('offline', down);
    return () => {
      window.removeEventListener('online', up);
      window.removeEventListener('offline', down);
    };
  }, []);
  return online;
}

export const SHARE_CACHE = 'sulcus-share';
export const SHARE_KEY = '/__shared-scan__';

/** A scan shared to the installed app (the service worker parks it in the cache). Read once, then removed. */
export async function takeSharedFile(): Promise<File | null> {
  if (typeof caches === 'undefined') return null;
  try {
    const cache = await caches.open(SHARE_CACHE);
    const res = await cache.match(SHARE_KEY);
    if (!res) return null;
    await cache.delete(SHARE_KEY);
    const name = decodeURIComponent(res.headers.get('x-file-name') ?? 'shared-scan');
    const blob = await res.blob();
    return new File([blob], name, { type: res.headers.get('content-type') ?? blob.type });
  } catch {
    return null;
  }
}
