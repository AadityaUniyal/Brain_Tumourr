/* Sulcus service worker.
 * - Pages: network first, so a deploy is picked up at once; the cached shell is the offline fallback.
 * - /assets/*: content-hashed, so cache first.
 * - Samples, icons: stale while revalidate.
 * - On-device model files (/model/*?v=sha): cache first, older versions of the same file dropped.
 * - API calls are never cached: every analysis runs on the live model.
 * - Share target: a scan shared to the installed app is parked here and opened in Slice analysis.
 */
const VERSION = 'sulcus-v2';
const SHELL = `${VERSION}-shell`;
const ASSETS = `${VERSION}-assets`;
const MEDIA = `${VERSION}-media`;
const SHARE = 'sulcus-share';
// The on-device model: large, versioned by ?v=<sha>, kept across app versions so an update does not re-download it.
const ENGINE = 'sulcus-engine';
const PRECACHE = ['/', '/favicon.svg', '/manifest.webmanifest', '/icons/icon-192.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(SHELL)
      .then((c) => c.addAll(PRECACHE))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k.startsWith('sulcus-v') && !k.startsWith(VERSION)).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

async function share(request) {
  try {
    const form = await request.formData();
    const file = form.getAll('scan').find((f) => f && typeof f === 'object' && 'size' in f);
    if (file) {
      const cache = await caches.open(SHARE);
      await cache.put(
        '/__shared-scan__',
        new Response(file, {
          headers: { 'content-type': file.type || 'application/octet-stream', 'x-file-name': encodeURIComponent(file.name || 'shared-scan') },
        }),
      );
    }
  } catch (e) {
    // Fall through: Slice analysis opens empty rather than failing.
  }
  return Response.redirect('/slice?shared=1', 303);
}

async function networkFirst(request) {
  const cache = await caches.open(SHELL);
  try {
    const res = await fetch(request);
    if (res.ok) cache.put('/', res.clone());
    return res;
  } catch (e) {
    return (await cache.match('/')) || Response.error();
  }
}

async function cacheFirst(request) {
  const cache = await caches.open(ASSETS);
  const hit = await cache.match(request);
  if (hit) return hit;
  const res = await fetch(request);
  if (res.ok) cache.put(request, res.clone());
  return res;
}

async function engineFile(event) {
  const { request } = event;
  const cache = await caches.open(ENGINE);
  const hit = await cache.match(request);
  if (hit) return hit;
  const res = await fetch(request);
  if (res.ok) {
    // Store in the background so the page streams the download (and its progress) as it arrives.
    const copy = res.clone();
    event.waitUntil(
      (async () => {
        const path = new URL(request.url).pathname;
        for (const old of await cache.keys()) if (new URL(old.url).pathname === path) await cache.delete(old);
        await cache.put(request, copy);
      })(),
    );
  }
  return res;
}

async function staleWhileRevalidate(request) {
  const cache = await caches.open(MEDIA);
  const hit = await cache.match(request);
  const fresh = fetch(request)
    .then((res) => {
      if (res.ok) cache.put(request, res.clone());
      return res;
    })
    .catch(() => hit || Response.error());
  return hit || fresh;
}

self.addEventListener('fetch', (event) => {
  const { request } = event;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  if (request.method === 'POST' && url.pathname === '/share-target') {
    event.respondWith(share(request));
    return;
  }
  if (request.method !== 'GET') return;
  if (url.pathname.startsWith('/api/') || url.pathname === '/health' || url.pathname.startsWith('/docs')) return;

  if (request.mode === 'navigate') event.respondWith(networkFirst(request));
  else if (url.pathname.startsWith('/assets/')) event.respondWith(cacheFirst(request));
  else if (url.pathname.startsWith('/model/') && url.searchParams.has('v')) event.respondWith(engineFile(event));
  else if (/^\/(samples|icons)\//.test(url.pathname) || url.pathname === '/favicon.svg') event.respondWith(staleWhileRevalidate(request));
});
