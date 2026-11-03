import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { VitePWA } from "vite-plugin-pwa";
import { readFileSync } from "node:fs";

// /api goes to the FastAPI server started with uvicorn on port 8000.
const apiTarget = "http://127.0.0.1:8000";

// dev/share-test.html posts the same multipart body Android's share sheet
// sends. It is a test fixture, so it is served by the dev server and emitted
// only by a non-production build (npm run preview:share) - never by the
// production build that goes to Vercel.
function shareTestPage() {
  const source = new URL("./dev/share-test.html", import.meta.url);
  return {
    name: "share-test-page",
    // Served always in dev; emitted by a build only when the mode is not
    // production, which is what preview:share passes.
    apply: (_config, { command, mode }) => command === "serve" || mode !== "production",
    configureServer(server) {
      server.middlewares.use("/share-test.html", (_req, res) => {
        res.setHeader("content-type", "text/html");
        res.end(readFileSync(source));
      });
    },
    generateBundle() {
      this.emitFile({
        type: "asset",
        fileName: "share-test.html",
        source: readFileSync(source, "utf8"),
      });
    },
  };
}

export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
    shareTestPage(),

    // Installable to the home screen, and the shell keeps working offline.
    //
    // The worker is written by hand (src/sw.js) but its precache list is still
    // generated: the build emits hashed filenames, so a hand-rolled cache-first
    // worker has no way to know which old entries to evict and would happily
    // serve last deploy's JavaScript forever. injectManifest gives us both -
    // Workbox stamps in the hashed asset list, and the file is ours, which it
    // has to be: the Android share target POSTs to /share and only a worker we
    // control can receive that on a static host.
    VitePWA({
      strategies: "injectManifest",
      srcDir: "src",
      filename: "sw.js",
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

        // Puts the app in Android's share sheet. The POST has no server to
        // land on - the frontend is static - so src/sw.js intercepts it,
        // stores the payload and redirects to GET /share.
        share_target: {
          action: "/share",
          method: "POST",
          enctype: "multipart/form-data",
          params: {
            title: "title",
            text: "text",
            url: "url",
            files: [{ name: "images", accept: ["image/*"] }],
          },
        },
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

      // Only the precache list is generated now. Navigation fallback, the
      // font cache and the never-cache rule for /api live in src/sw.js, which
      // is where the rest of the worker's behaviour is.
      injectManifest: {
        // share-test.html is matched by this too, in the non-production build
        // that emits it. That is deliberate: every navigation falls back to
        // index.html, so a page the worker does not know about is unreachable
        // once the worker is in control. It does not exist in a production
        // build, so there is nothing to exclude there.
        globPatterns: ["**/*.{js,css,html,png,svg,woff2}", "demo/samples.json"],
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
