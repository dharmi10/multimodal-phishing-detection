// The "add to home screen" affordance.
//
// Two browsers, two completely different mechanics, and the difference is not
// cosmetic:
//
//   Chrome / Edge (Android, desktop)  fire `beforeinstallprompt`. The event is
//       the only way to open the install dialog, it can only be used once, and
//       it is only fired when the site already meets the install criteria
//       (manifest, icons, service worker, HTTPS). So the button cannot be
//       rendered until the event arrives - a button that calls nothing is
//       worse than no button.
//
//   Safari (iOS)  fires nothing and exposes no API. Installing is a manual
//       Share -> Add to Home Screen, so the only honest thing to offer is the
//       instruction. Detected by platform rather than by feature, because
//       there is no feature to detect.
//
// In both cases the affordance disappears once the app is actually installed,
// which is what `display-mode: standalone` reports.
import { useEffect, useState } from "react";

const DISMISS_KEY = "smish.install.dismissed";

// localStorage throws, not just returns null, in a locked-down private window.
function wasDismissed() {
  try {
    return localStorage.getItem(DISMISS_KEY) === "1";
  } catch {
    return false;
  }
}

function rememberDismissed() {
  try {
    localStorage.setItem(DISMISS_KEY, "1");
  } catch {
    // Not worth surfacing: the banner simply comes back next visit.
  }
}

function isInstalled() {
  return (
    window.matchMedia?.("(display-mode: standalone)").matches === true ||
    // iOS's own pre-standard flag, still the only signal Safari gives.
    window.navigator.standalone === true
  );
}

function isIosSafari() {
  const ua = window.navigator.userAgent;
  const ios = /iphone|ipad|ipod/i.test(ua);
  // Chrome and Firefox on iOS cannot install to the home screen at all, so
  // showing them the Share-sheet instructions would be a lie.
  const safari = /safari/i.test(ua) && !/crios|fxios|edgios/i.test(ua);
  return ios && safari;
}

export function InstallButton() {
  // The captured beforeinstallprompt event, or null until it fires.
  const [promptEvent, setPromptEvent] = useState(null);
  const [installed, setInstalled] = useState(() => isInstalled());
  const [showIosHelp, setShowIosHelp] = useState(false);
  const [dismissed, setDismissed] = useState(() => wasDismissed());

  useEffect(() => {
    function onBeforeInstallPrompt(event) {
      // Chrome's own mini-infobar would otherwise appear instead of ours.
      event.preventDefault();
      setPromptEvent(event);
    }
    function onInstalled() {
      setInstalled(true);
      setPromptEvent(null);
    }

    window.addEventListener("beforeinstallprompt", onBeforeInstallPrompt);
    window.addEventListener("appinstalled", onInstalled);
    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstallPrompt);
      window.removeEventListener("appinstalled", onInstalled);
    };
  }, []);

  async function install() {
    if (!promptEvent) return;
    promptEvent.prompt();
    await promptEvent.userChoice;
    // The event is single-use whichever way the choice went. Chrome will fire
    // a fresh one on a later visit if the user declined.
    setPromptEvent(null);
  }

  if (installed) return null;

  if (promptEvent) {
    return (
      <button
        type="button"
        onClick={install}
        className="rounded border border-rule px-2.5 py-1 text-xs text-ink transition-colors hover:bg-tint"
      >
        Install app
      </button>
    );
  }

  if (isIosSafari() && !dismissed) {
    return (
      <div className="relative">
        <button
          type="button"
          onClick={() => setShowIosHelp((open) => !open)}
          aria-expanded={showIosHelp}
          className="rounded border border-rule px-2.5 py-1 text-xs text-ink transition-colors hover:bg-tint"
        >
          Add to home screen
        </button>

        {showIosHelp && (
          <div
            role="dialog"
            aria-label="Add to home screen"
            className="absolute right-0 top-full z-20 mt-2 w-64 rounded border border-rule bg-surface p-3 text-xs leading-relaxed text-muted shadow-sm"
          >
            <p className="text-ink">Install on iPhone</p>
            <ol className="mt-1.5 list-decimal space-y-1 pl-4">
              <li>
                Tap <span className="text-ink">Share</span> in the Safari toolbar.
              </li>
              <li>
                Choose <span className="text-ink">Add to Home Screen</span>.
              </li>
            </ol>
            <button
              type="button"
              onClick={() => {
                rememberDismissed();
                setDismissed(true);
                setShowIosHelp(false);
              }}
              className="mt-2.5 underline underline-offset-2 hover:text-ink"
            >
              Don't show this again
            </button>
          </div>
        )}
      </div>
    );
  }

  // Already installed, an unsupported browser, or the criteria are not met
  // yet. Nothing to offer, so show nothing.
  return null;
}
