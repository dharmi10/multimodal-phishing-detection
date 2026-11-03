// The handoff between the service worker (which receives the Android share)
// and the /share page (which analyses it). Both sides import this file, so the
// cache keys cannot drift apart.

export const SHARE_CACHE = "share-target-v1";
export const SHARE_META_URL = "/__share/meta";
export const SHARE_FILE_PREFIX = "/__share/file/";

// A share older than this is stale: the worker stored it, the page never
// opened, and the user has since launched the app themselves. Analysing a
// message they shared yesterday would be confusing rather than helpful.
const MAX_AGE_MS = 5 * 60 * 1000;

/**
 * Read the pending shared payload and delete it, so a reload or a later launch
 * does not re-run the same analysis.
 *
 * @returns {Promise<{ text: string, files: File[] } | null>}
 */
export async function takeSharedPayload() {
  if (!("caches" in window)) return null;

  let cache;
  try {
    // has() first: open() would create the cache on an ordinary visit to
    // /share, leaving an empty one behind on every launch.
    if (!(await caches.has(SHARE_CACHE))) return null;
    cache = await caches.open(SHARE_CACHE);
  } catch {
    return null;
  }

  const metaResponse = await cache.match(SHARE_META_URL);
  if (!metaResponse) return null;

  const meta = await metaResponse.json().catch(() => null);
  const files = [];
  if (meta) {
    for (const entry of meta.files ?? []) {
      const fileResponse = await cache.match(entry.key);
      if (!fileResponse) continue;
      const blob = await fileResponse.blob();
      files.push(new File([blob], entry.name, { type: entry.type || blob.type }));
    }
  }

  // Consumed either way: a payload that could not be parsed is not worth
  // keeping around to fail again.
  await caches.delete(SHARE_CACHE);

  if (!meta) return null;
  if (meta.at && Date.now() - meta.at > MAX_AGE_MS) return null;

  const text = mergeSharedText(meta);
  if (!text && files.length === 0) return null;
  return { text, files };
}

/**
 * Fold title/text/url into one message body.
 *
 * Which field an SMS app uses is up to the app: some put the whole message in
 * `text`, some put it in `title` and repeat it in `text`, and some split the
 * link out into `url` while also leaving it inside `text`. Concatenating all
 * three blindly duplicates the content, and layer 1 scores wording - a message
 * pasted in twice is not the message the user saw.
 */
export function mergeSharedText({ title, text, url }) {
  const parts = [];
  for (const raw of [title, text, url]) {
    const value = (raw ?? "").trim();
    if (!value) continue;
    // Already present, either as its own part or inside a longer one.
    if (parts.some((part) => part.includes(value))) continue;
    // The new part contains an earlier one (text that contains the title):
    // keep the fuller version.
    const index = parts.findIndex((part) => value.includes(part));
    if (index !== -1) parts[index] = value;
    else parts.push(value);
  }
  return parts.join("\n").trim();
}
