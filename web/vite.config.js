import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { VitePWA } from "vite-plugin-pwa";

// /api goes to the FastAPI server started with uvicorn on port 8000.
const apiTarget = "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),

    // Installable to the home screen, and the shell keeps working offline.
    //
    // Workbox generates the service worker rather than it being hand-written,
    // for one specific reason: the build emits hashed filenames, so a
    // hand-rolled cache-first worker has no way to know which old entries to
    // evict and will happily serve last deploy's JavaScript forever. The
    // generated worker precaches by content hash and cleans up on activate.
    VitePWA({
      // The page reloads onto the new worker on its own. The alternative is a
      // "new version available" prompt, which is not worth the UI on a
      // single-screen tool.
      registerType: "autoUpdate",

      // iOS never reads the manifest, so this one is referenced from the HTML
      // and has to be told explicitly to ship.
      includeAssets: ["icons/apple-touch-icon.png"],

      manifest: {
        name: "Smishing Check",
        // What fits under the launcher icon before it is truncated.
        short_name: "Smish Check",
        description:
          "Check whether a text message is smishing. The sender ID is checked against the registered headers, and every link is opened and scored.",
        id: "/",
        start_url: "/",
        scope: "/",
        // The whole point of the exercise: no browser chrome once installed.
        display: "standalone",
        orientation: "portrait",
        // Shown while the app is starting, so it matches --color-paper rather
        // than flashing white.
        background_color: "#f4f6f4",
        theme_color: "#17202a",
        categories: ["utilities", "security"],
        icons: [
          { src: "icons/icon-192.png", sizes: "192x192", type: "image/png" },
          { src: "icons/icon-512.png", sizes: "512x512", type: "image/png" },
          // Android crops to the launcher's own shape; this one has the glyph
          // pulled into the safe zone so the crop takes nothing off it.
          {
            src: "icons/icon-maskable-512.png",
            sizes: "512x512",
            type: "image/png",
            purpose: "maskable",
          },
        ],
      },

      workbox: {
        globPatterns: ["**/*.{js,css,html,png,svg,woff2}", "demo/samples.json"],

        // Standalone launches hit start_url directly, and any deep link has to
        // resolve to the one HTML file this SPA has.
        navigateFallback: "index.html",

        runtimeCaching: [
          {
            // The fonts are loaded from Google in index.html. Without this the
            // installed app falls back to system fonts the moment it is
            // offline, which is a visible change rather than a subtle one.
            urlPattern: /^https:\/\/fonts\.(googleapis|gstatic)\.com\//,
            handler: "CacheFirst",
            options: {
              cacheName: "google-fonts",
              expiration: { maxEntries: 20, maxAgeSeconds: 60 * 60 * 24 * 365 },
              cacheableResponse: { statuses: [0, 200] },
            },
          },
        ],
      },

      // The dev server does not get a service worker. A stale precache during
      // development is a debugging trap, and the install prompt only needs to
      // work on the deployed site.
      devOptions: { enabled: false },
    }),
  ],
  server: {
    port: 5173,
    proxy: { "/api": apiTarget },
  },
  preview: {
    port: 4173,
    proxy: { "/api": apiTarget },
  },
});
