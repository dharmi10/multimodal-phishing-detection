// Hand-written service worker, because of one thing a generated one cannot do:
// receive the POST that Android's share sheet sends to /share.
//
// The frontend is static (Vercel), so there is no server to POST to. The share
// target therefore aims at this worker: it reads the multipart body, parks the
// payload in Cache Storage, and 303s the browser to GET /share, which the SPA
// picks up. Everything else here reproduces what generateSW used to emit -
// precache by content hash, navigation fallback to index.html, fonts cached -
// so switching strategies did not quietly drop the offline shell.

import { clientsClaim } from "workbox-core";
import { createHandlerBoundToURL, precacheAndRoute } from "workbox-precaching";
import { NavigationRoute, registerRoute } from "workbox-routing";
import { CacheFirst, NetworkOnly } from "workbox-strategies";
import { ExpirationPlugin } from "workbox-expiration";
import { CacheableResponsePlugin } from "workbox-cacheable-response";

import { SHARE_CACHE, SHARE_FILE_PREFIX, SHARE_META_URL } from "./lib/shareTarget.js";

// registerType: "autoUpdate" in the plugin config only arranges for the page to
// reload; with a custom worker the activation half is ours to write.
self.skipWaiting();
clientsClaim();

// Replaced at build time with the hashed asset list (injectManifest).
precacheAndRoute(self.__WB_MANIFEST);

// The analyze API must never be cached: a verdict is about one specific
// message, and a replayed one would be actively misleading. NetworkOnly is
// registered explicitly rather than relying on "no rule matches, so nothing
// caches it" - this way the intent survives someone later adding a broad
// runtime rule.
const API_BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/+$/, "");
const apiOrigin = API_BASE ? new URL(API_BASE).origin : self.location.origin;
const isApi = ({ url }) => url.origin === apiOrigin && url.pathname.startsWith("/api/");
registerRoute(isApi, new NetworkOnly(), "GET");
registerRoute(isApi, new NetworkOnly(), "POST");

// Standalone launches hit start_url directly and /share is a deep link, so
// every navigation resolves to the one HTML file this SPA has.
registerRoute(
  new NavigationRoute(createHandlerBoundToURL("index.html"), {
    denylist: [/^\/api\//],
  }),
);

// The fonts come from Google in index.html; without this the installed app
// drops to system fonts the moment it is offline.
registerRoute(
  ({ url }) => /^https:\/\/fonts\.(googleapis|gstatic)\.com$/.test(url.origin),
  new CacheFirst({
    cacheName: "google-fonts",
    plugins: [
      new ExpirationPlugin({ maxEntries: 20, maxAgeSeconds: 60 * 60 * 24 * 365 }),
      new CacheableResponsePlugin({ statuses: [0, 200] }),
    ],
  }),
);

// The share target itself.
self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "POST" || url.pathname !== "/share") return;

  // The whole store has to finish before the redirect is returned, otherwise
  // the page can load and look for a payload that is still being written.
  event.respondWith(
    (async () => {
      try {
        await storeShare(await event.request.formData());
      } catch {
        // A failed store is not worth a broken-looking share: /share finds
        // nothing and sends the user to the form, which is recoverable.
      }
      return Response.redirect("/share", 303);
    })(),
  );
});

async function storeShare(formData) {
  // One share at a time. Deleting the cache first means a previous payload
  // cannot leak into this analysis if the page never read it.
  await caches.delete(SHARE_CACHE);
  const cache = await caches.open(SHARE_CACHE);

  const files = formData
    .getAll("images")
    .filter((f) => f && typeof f === "object" && f.size > 0);

  const written = [];
  for (const [i, file] of files.entries()) {
    const key = `${SHARE_FILE_PREFIX}${i}`;
    await cache.put(key, new Response(file, { headers: { "content-type": file.type || "image/*" } }));
    written.push({ key, name: file.name || `shared-${i + 1}.jpg`, type: file.type || "image/jpeg" });
  }

  await cache.put(
    SHARE_META_URL,
    new Response(
      JSON.stringify({
        title: formData.get("title") ?? "",
        text: formData.get("text") ?? "",
        url: formData.get("url") ?? "",
        files: written,
        at: Date.now(),
      }),
      { headers: { "content-type": "application/json" } },
    ),
  );
}
