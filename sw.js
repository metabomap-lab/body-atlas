// Keeps a copy of the website, so that it works without a connection after the first visit. It works on GitHub Pages only.
// With a connection, the newest files are always used. Raise the number when you add or remove a file.
const NAME = 'body-atlas-2';
const FILES = ['./', 'index.html', 'style.css', 'manifest.webmanifest', 'assets/icon-192.png', 'assets/atkinson-latin-400.woff2', 
  'assets/atkinson-latin-700.woff2', 'assets/atkinson-latin-ext-400.woff2', 'assets/atkinson-latin-ext-700.woff2', 'vendor/three.min.js', 'src/notes.js', 'data/organs.js', 
  'data/places.js', 'data/regions/upper-limb.js', 'data/regions/lower-limb.js', 'data/regions/head-neck.js', 'data/regions/trunk.js', 'data/regions/muscles.js', 
  'data/spaces.js', 'data/joints.js', 'data/moves.js', 'data/sections.js', 'data/fascia.js', 'data/places2.js', 
  'data/bones.js', 'data/small.js', 'data/groups.js', 'data/looks.js', 'src/body.js', 'src/ui.js', 'data/parts.json', 
  'data/near.json', 'data/spots.json', 'data/body.bin.gz'];
self.addEventListener('install', e => e.waitUntil(caches.open(NAME).then(c => c.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n.startsWith('body-atlas-') && n !== NAME).map(n => caches.delete(n)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.open(NAME).then(async c => {
    try { const r = await fetch(e.request); if (r.ok) c.put(e.request, r.clone()); return r; } catch (err) { return (await c.match(e.request, { ignoreSearch: true })) || Response.error(); }
  }));
});
