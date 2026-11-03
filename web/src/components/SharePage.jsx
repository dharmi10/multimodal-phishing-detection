import { useEffect, useMemo, useRef, useState } from "react";
import { analyze, AnalyzeError } from "../lib/api.js";
import { takeSharedPayload } from "../lib/shareTarget.js";
import { Result } from "./Result.jsx";

// Matches the API's own limits (api/main.py), so a long share is trimmed here
// rather than coming back as a 422 the user cannot act on.
const MAX_TEXT = 1000;
const MAX_IMAGES = 5;

const SLOW_CHECK_MS = 12000;

// StrictMode mounts effects twice in development, and reading the payload is
// destructive - the second read would find an empty cache and bounce the user
// home. Resolving once per page load is the only thing that makes this safe.
let payloadPromise = null;
function readPayloadOnce() {
  payloadPromise ??= takeSharedPayload();
  return payloadPromise;
}

// Where a share from another app lands. No form, no button: whatever Android
// handed over is analysed on arrival, because the user already expressed the
// intent by choosing this app in the share sheet.
export function SharePage() {
  const [shared, setShared] = useState(null);
  const [sender, setSender] = useState("");
  const [busy, setBusy] = useState(true);
  const [slow, setSlow] = useState(false);
  const [error, setError] = useState(null);
  const [outcome, setOutcome] = useState(null);
  const started = useRef(false);

  useEffect(() => {
    if (started.current) return;
    started.current = true;

    readPayloadOnce().then((payload) => {
      // Someone typed /share, or the worker stored nothing. The form is what
      // they want.
      if (!payload) {
        window.location.replace("/");
        return;
      }
      const trimmed = {
        text: payload.text.slice(0, MAX_TEXT),
        files: payload.files.slice(0, MAX_IMAGES),
      };
      setShared(trimmed);
      run(trimmed, "");
    });
  }, []);

  useEffect(() => {
    if (!busy) {
      setSlow(false);
      return;
    }
    const timer = setTimeout(() => setSlow(true), SLOW_CHECK_MS);
    return () => clearTimeout(timer);
  }, [busy]);

  const previews = useMemo(
    () => (shared?.files ?? []).map((file) => URL.createObjectURL(file)),
    [shared],
  );
  useEffect(() => () => previews.forEach((url) => URL.revokeObjectURL(url)), [previews]);

  async function run(payload, senderValue) {
    setBusy(true);
    setError(null);
    try {
      setOutcome(await analyze({ sender: senderValue, text: payload.text, files: payload.files }));
    } catch (err) {
      setError(err instanceof AnalyzeError ? err.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="mx-auto max-w-3xl px-4 pt-10 pb-16 sm:px-6 sm:pt-14">
      <h1 className="font-display text-3xl font-medium tracking-tight sm:text-4xl">
        Shared message
      </h1>

      {shared && (
        <div className="mt-8 rounded-md border border-rule bg-surface px-4 py-3">
          {shared.text && <p className="whitespace-pre-wrap text-sm">{shared.text}</p>}
          {previews.length > 0 && (
            <ul className="mt-3 flex flex-wrap gap-3">
              {previews.map((url, i) => (
                <li key={url}>
                  <img
                    src={url}
                    alt={`Shared image ${i + 1}`}
                    className="h-24 w-24 rounded border border-rule object-cover"
                  />
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {busy && (
        <div className="mt-10 flex items-center gap-4" role="status">
          <span
            aria-hidden="true"
            className="size-5 shrink-0 animate-spin rounded-full border-2 border-rule border-t-ink"
          />
          <p className="text-lg">
            {shared ? "Checking this message" : "Reading the shared message"}
            {slow && (
              <span className="mt-1 block text-sm text-muted">
                Still going. The checker sleeps when it has not been used, and waking it takes about
                a minute.
              </span>
            )}
            {!slow && shared && (
              <span className="mt-1 block text-sm text-muted">
                Links are fetched live, so this can take several seconds.
              </span>
            )}
          </p>
        </div>
      )}

      {error && (
        <div className="mt-10">
          <p role="alert" className="rounded-md border border-risk/30 bg-risk-tint px-4 py-3 text-sm text-risk">
            {error}
          </p>
          <button
            type="button"
            onClick={() => shared && run(shared, sender)}
            className="mt-4 rounded-md bg-ink px-5 py-3 text-base font-medium text-paper hover:bg-ink/85"
          >
            Try again
          </button>
        </div>
      )}

      {outcome && !busy && (
        <>
          <Result
            key={outcome.result.fusion.score + outcome.result.input.raw + sender}
            result={outcome.result}
            source={outcome.source}
            sourceReason={outcome.reason}
          />

          {/* A shared SMS carries the body but not the header it arrived from,
              so layer 3 has nothing to check. It is the layer that catches
              YES8NK-for-YESBNK, so it is worth offering a second pass. */}
          <form
            onSubmit={(event) => {
              event.preventDefault();
              if (shared) run(shared, sender);
            }}
            className="mt-10 rounded-md border border-rule bg-surface px-4 py-5"
          >
            <label htmlFor="shared-sender" className="block text-sm font-medium">
              Sender (if known)
            </label>
            <p className="mt-1 text-sm text-muted">
              Shared text does not include the sender ID. Adding it checks the header against the
              registered list.
            </p>
            <div className="mt-3 flex flex-wrap gap-3">
              <input
                id="shared-sender"
                type="text"
                value={sender}
                maxLength={40}
                onChange={(e) => setSender(e.target.value)}
                placeholder="VM-HDFCBK"
                autoComplete="off"
                spellCheck="false"
                className="min-w-0 flex-1 rounded-md border border-rule bg-paper px-4 py-3 font-mono text-base placeholder:text-muted/60 focus:border-ink"
              />
              <button
                type="submit"
                disabled={!sender.trim()}
                className="rounded-md bg-ink px-5 py-3 text-base font-medium text-paper hover:bg-ink/85 disabled:opacity-50"
              >
                Check again
              </button>
            </div>
          </form>

          <p className="mt-8 text-sm">
            <a href="/" className="font-medium underline underline-offset-2">
              Check another message
            </a>
          </p>
        </>
      )}
    </section>
  );
}
