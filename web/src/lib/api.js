// Talks to the FastAPI wrapper, with a cached fallback for the sample messages.
//
// Layer 2 fetches live URLs, so a request can take several seconds or fail on
// venue wifi. When the API cannot be reached, the three precomputed samples are
// still available, and nothing else is: a typed message needs the live
// pipeline, and the page says so instead of guessing.

// A check has to survive the worst realistic case, which is not the analysis
// itself: the API is on Render's free tier and spins down after ~15 minutes
// idle, so the first request after a pause pays roughly 50s of cold start
// BEFORE any work starts. On top of that a warm image check measures ~17s
// (OCR plus the live URL fetches), and a phone on mobile data still has to
// upload the image. At the old 30s this aborted mid-wake and the page then
// told the user to "start the API", which was both wrong and unactionable -
// the API was up, it was being woken.
const REQUEST_TIMEOUT_MS = 120000;

// The health probe is deliberately slow to give up too. It is not on the
// critical path (nothing waits for it), and the request itself is what wakes a
// sleeping instance, so a short timeout bought nothing except a false
// "Examples only" label on exactly the visit where the user is about to need
// the live check. While it is unresolved apiLive stays null, which renders
// neither label - better than confidently showing the wrong one.
const HEALTH_TIMEOUT_MS = 60000;

// Where the API lives. Empty means "same origin", which is right in dev - the
// Vite proxy in vite.config.js forwards /api to the local uvicorn - and right
// for any deploy that serves both halves together. It is NOT right on Vercel,
// where this page is static and the API is a separate Render service, so
// VITE_API_BASE is set in the Vercel project and baked in at build time.
// Vite only exposes vars prefixed VITE_, and only at build time: changing it
// needs a redeploy, not just a page reload.
const API_BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/+$/, "");

// Stays relative: the samples file is a static asset shipped with the page
// (web/public/demo/), not something the API serves. It is what keeps the three
// examples working when the API is unreachable.
const SAMPLES_URL = "/demo/samples.json";

export class AnalyzeError extends Error {
  constructor(message, { offline = false } = {}) {
    super(message);
    this.name = "AnalyzeError";
    this.offline = offline;
  }
}

let samplesPromise = null;

export function loadSamples() {
  if (!samplesPromise) {
    samplesPromise = fetch(SAMPLES_URL)
      .then((r) => {
        if (!r.ok) throw new Error(`samples ${r.status}`);
        return r.json();
      })
      .catch(() => ({ samples: [] }));
  }
  return samplesPromise;
}

export async function checkApiHealth() {
  try {
    const r = await fetch(`${API_BASE}/api/health`, {
      signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
    });
    return r.ok;
  } catch {
    return false;
  }
}

function findCachedSample(samples, sender, text) {
  const normalisedSender = (sender || "").trim();
  const normalisedText = text.trim();
  return samples.find(
    (s) => (s.sender || "") === normalisedSender && s.text === normalisedText,
  );
}

export async function analyze({ sender, text, files = [] }) {
  const form = new FormData();
  form.append("sender", sender?.trim() || "");
  form.append("text", text.trim());
  for (const file of files) form.append("images", file, file.name);

  let response;
  try {
    response = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
  } catch {
    return fromCache(sender, text, files, "The live check is not reachable.");
  }

  if (response.status === 422) {
    const data = await response.json().catch(() => null);
    const detail = Array.isArray(data?.detail)
      ? data.detail.map((d) => d.msg).join(" ")
      : data?.detail;
    throw new AnalyzeError(detail || "The message could not be read.");
  }

  if (!response.ok) {
    return fromCache(sender, text, files, "The live check did not return a result.");
  }

  return { result: await response.json(), source: "live" };
}

async function fromCache(sender, text, files, reason) {
  const { samples } = await loadSamples();
  const cached = files.length === 0 && findCachedSample(samples, sender, text);
  if (cached) {
    return { result: cached.result, source: "cached", reason };
  }
  // "Start the API" was the right instruction when this only ran on a laptop
  // with uvicorn in another terminal. Deployed, nobody reading this can start
  // anything, and the usual cause is the free instance waking up rather than
  // anything being broken - so say the thing that actually helps: wait and
  // retry.
  throw new AnalyzeError(
    `${reason} Only the three examples work without it. It sleeps when it has not been used for a while, so try again in a minute.`,
    { offline: true },
  );
}

// --- The spoken explanation ------------------------------------------------
// Separate from analyze() and deliberately so: nothing here is on the path to a
// verdict. A failure means the audio button does not work, and the written
// explanation on the page is unaffected, so every failure below resolves to a
// value the UI can render rather than throwing.

// Synthesis is a translation plus a TTS call, both to free endpoints, on a
// server that may be waking up. Long enough to survive that, well short of the
// analyze timeout, because a person waiting to hear something will give up long
// before two minutes.
const SPEAK_TIMEOUT_MS = 45000;

let languagesPromise = null;

// The fallback list is English alone. It is what lets the picker render at all
// when the API is unreachable, and English is the one language the page is
// already written in, so offering it promises nothing new.
const ENGLISH_ONLY = {
  languages: [
    { code: "en", name: "English", native: "English", spoken: true, voice_is_approximate: false },
  ],
  default: "en",
};

export function loadLanguages() {
  if (!languagesPromise) {
    languagesPromise = fetch(`${API_BASE}/api/languages`, {
      signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
    })
      .then((r) => {
        if (!r.ok) throw new Error(`languages ${r.status}`);
        return r.json();
      })
      .catch(() => ENGLISH_ONLY);
  }
  return languagesPromise;
}

export async function speak({ narration, language }) {
  const form = new FormData();
  form.append("narration", narration);
  form.append("language", language);

  let response;
  try {
    response = await fetch(`${API_BASE}/api/speak`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(SPEAK_TIMEOUT_MS),
    });
  } catch {
    return { ok: false, reason: "unreachable" };
  }

  if (!response.ok) return { ok: false, reason: "failed" };

  const data = await response.json().catch(() => null);
  if (!data) return { ok: false, reason: "failed" };

  // The server answers 200 with ok false when it could not translate - a free
  // endpoint rate-limiting is an expected outcome, not an error - so the body
  // is what decides, not the status.
  return data;
}

// An MP3, base64 in JSON, turned into something <audio> can play.
//
// A blob URL rather than a data: URI because these run to ~700 KB: Safari has
// historically refused long data: URIs in a media element, and a blob can be
// revoked when the player is replaced, which a data: URI cannot.
export function audioUrl(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }));
}
