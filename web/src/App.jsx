import { useEffect, useRef, useState } from "react";
import { analyze, AnalyzeError, checkApiHealth, loadSamples } from "./lib/api.js";
import { Analyzer } from "./components/Analyzer.jsx";
import { Result } from "./components/Result.jsx";
import { InstallButton } from "./components/InstallButton.jsx";
import { SharePage } from "./components/SharePage.jsx";
import { LanguageProvider, LOCALES, useLanguage } from "./lib/i18n.js";

// Two entry points, not two pages: the form, and /share, where Android's share
// sheet drops a message from another app. The path is read once at startup
// rather than through a router - there is nothing to navigate between, and a
// router would be more dependency than the one branch is worth.
export default function App() {
  if (window.location.pathname === "/share") {
    return (
      <Shell>
        <SharePage />
      </Shell>
    );
  }
  return <Home />;
}

// The provider wraps the Shell rather than each page, so the selector in the
// header and the result below it read the same locale, and /share gets it too.
function Shell({ apiLive = null, children }) {
  return (
    <LanguageProvider>
      <Header apiLive={apiLive} />
      <main>{children}</main>
      <Footer />
    </LanguageProvider>
  );
}

// One page, one tool. The analyzer is the first thing on it, and the result
// appears directly under the form that produced it.
function Home() {
  const [samples, setSamples] = useState([]);
  const [apiLive, setApiLive] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [outcome, setOutcome] = useState(null);
  const resultRef = useRef(null);

  useEffect(() => {
    loadSamples().then((data) => setSamples(data.samples ?? []));
    checkApiHealth().then(setApiLive);
  }, []);

  async function run({ sender, text, files }) {
    setBusy(true);
    setError(null);
    try {
      const next = await analyze({ sender, text, files });
      setOutcome(next);
      setApiLive(next.source === "live");
      // Wait a frame so the result is in the DOM before scrolling to it.
      requestAnimationFrame(() => resultRef.current?.scrollIntoView({ block: "start" }));
    } catch (err) {
      setError(err instanceof AnalyzeError ? err.message : "Something went wrong. Try again.");
      if (err instanceof AnalyzeError && err.offline) setApiLive(false);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Shell apiLive={apiLive}>
      <Analyzer
        samples={samples}
        busy={busy}
        error={error}
        apiLive={apiLive}
        onRun={run}
      />
      <div ref={resultRef} className="scroll-mt-20">
        {outcome && (
          <Result
            key={outcome.result.fusion.score + outcome.result.input.raw}
            result={outcome.result}
            source={outcome.source}
            sourceReason={outcome.reason}
          />
        )}
      </div>
    </Shell>
  );
}

function Header({ apiLive }) {
  const { t } = useLanguage();
  return (
    <header className="sticky top-0 z-10 border-b border-rule bg-paper/90 backdrop-blur">
      <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-4 py-4 sm:px-6">
        <a href="#top" className="font-display text-xl font-medium tracking-tight">
          {t("ui.appName")}
        </a>
        <nav aria-label="Page sections" className="flex items-center gap-3 text-sm sm:gap-5">
          <StatusPill apiLive={apiLive} />
          <LanguageSelect />
          <InstallButton />
        </nav>
      </div>
    </header>
  );
}

// A plain <select>. On a phone that is the OS language picker, which already
// renders every script correctly and is the control people know - a custom
// dropdown would be more code and less familiar.
function LanguageSelect() {
  const { locale, setLocale, t } = useLanguage();
  return (
    <label className="flex items-center gap-2">
      <span className="sr-only">{t("ui.languageLabel")}</span>
      <select
        value={locale}
        onChange={(e) => setLocale(e.target.value)}
        className="rounded-md border border-rule bg-paper px-2 py-1 text-sm"
      >
        {LOCALES.map((l) => (
          <option key={l.code} value={l.code}>
            {l.name}
          </option>
        ))}
      </select>
    </label>
  );
}

function StatusPill({ apiLive }) {
  if (apiLive === null) return null;
  const live = apiLive === true;
  return (
    <span className="hidden items-center gap-2 text-xs text-muted md:inline-flex">
      <span
        aria-hidden="true"
        className={`size-2 rounded-full ${live ? "bg-ok" : "bg-warn"}`}
      />
      {live ? "Live check" : "Examples only"}
    </span>
  );
}

function Footer() {
  const { t } = useLanguage();
  return (
    <footer className="border-t border-rule">
      <div className="mx-auto max-w-5xl px-4 py-10 text-sm text-muted sm:px-6">
        <p>{t("ui.footerNote")}</p>
      </div>
    </footer>
  );
}
