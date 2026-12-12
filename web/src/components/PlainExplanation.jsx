import { useEffect, useRef, useState } from "react";
import { audioUrl, loadLanguages, speak } from "../lib/api.js";

// The verdict in words, above the evidence rather than below it.
//
// The stages, the log-odds contributions and the arithmetic table are the
// honest account of how the number was reached, and they stay exactly as they
// were - but they answer "how was this computed", and a person holding a
// message asking for their KYC details is asking "what do I do". That question
// gets answered first, in their words, and out loud if they cannot read.
//
// Every sentence on this card is written by src/pipeline/advice.py and arrives
// in the result. None of it is composed here, because the same sentences are
// what get translated and spoken, and a second wording on this side would be
// the one the audio does not match.

const TONE = {
  risk: { text: "text-risk", tint: "bg-risk-tint", border: "border-risk/40" },
  ok: { text: "text-ok", tint: "bg-ok-tint", border: "border-ok/40" },
  warn: { text: "text-warn", tint: "bg-warn-tint", border: "border-warn/40" },
};

// What to say when audio did not happen, per reason the server reported. Each
// one names the cause, because "could not play" tells a reader nothing about
// whether trying again is worth it.
const AUDIO_PROBLEM = {
  no_voice_for_language:
    "There is no recorded voice for this language yet, so there is nothing to play. The translation above is the same explanation in your language.",
  synthesis_failed:
    "The text was translated but the voice service did not answer. The translation above is the full explanation; try playing it again in a moment.",
  translation_failed:
    "The explanation could not be translated into this language just now. Try again in a moment, or read it in English above.",
  unknown_language: "That language is not supported.",
  unreachable:
    "The server could not be reached. The written explanation above is unaffected.",
  failed: "Something went wrong preparing the audio. Try again in a moment.",
};

export function PlainExplanation({ plain, tone }) {
  const colour = TONE[tone] ?? TONE.warn;

  return (
    <section
      aria-labelledby="plain-heading"
      className={`rounded-lg border ${colour.border} ${colour.tint} p-6 sm:p-8`}
    >
      <p className="text-sm font-medium text-muted">In plain words</p>
      <h2
        id="plain-heading"
        className={`mt-2 font-display text-2xl leading-snug font-medium sm:text-3xl ${colour.text}`}
      >
        {plain.headline}
      </h2>

      {plain.why.length > 0 && (
        <div className="mt-6">
          <h3 className="text-sm font-semibold">Why</h3>
          <ul className="mt-2 space-y-2 text-base">
            {plain.why.map((reason) => (
              <li key={reason} className="flex gap-2">
                <span aria-hidden="true" className="text-muted">
                  &middot;
                </span>
                <span className="min-w-0 break-words">{reason}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {plain.redFlags.length > 0 && <RedFlags flags={plain.redFlags} />}

      {plain.crossVerify && (
        <div className="mt-6 rounded-md border border-warn/40 bg-warn-tint p-4">
          <h3 className="text-sm font-semibold text-warn">Worth checking anyway</h3>
          <p className="mt-2 text-base">{plain.crossVerify}</p>
        </div>
      )}

      {plain.whatToDo.length > 0 && (
        <div className="mt-6">
          <h3 className="text-sm font-semibold">What to do</h3>
          <ol className="mt-2 space-y-2 text-base">
            {plain.whatToDo.map((action, i) => (
              <li key={action} className="flex gap-3">
                <span className="shrink-0 tabular-nums text-muted">{i + 1}.</span>
                <span className="min-w-0 break-words">{action}</span>
              </li>
            ))}
          </ol>
        </div>
      )}

      {plain.confidence && (
        <p className="mt-6 border-t border-rule pt-4 text-sm text-muted">
          {plain.confidence}
        </p>
      )}

      {plain.narration && <Listen narration={plain.narration} />}
    </section>
  );
}

// What the message asks for, with the words it used.
//
// Folded away by default. These are observations about the message and not
// evidence - a real bank's SMS says "immediately" too - so they sit one click
// below the reasons rather than competing with them, and the count is on the
// button so a reader knows whether opening it is worth it.
function RedFlags({ flags }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="mt-6 border-t border-rule pt-4">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="text-sm font-semibold underline underline-offset-2"
      >
        {open ? "Hide" : "Show"} what this message is asking for ({flags.length})
      </button>

      {open && (
        <ul className="mt-4 space-y-4">
          {flags.map((flag) => (
            <li key={flag.id}>
              <p className="font-medium">{flag.label}</p>
              <p className="mt-1 text-sm text-muted">
                It says:{" "}
                {flag.quotes.map((quote, i) => (
                  <span key={quote}>
                    {i > 0 && ", "}
                    <span className="font-mono text-ink">&ldquo;{quote}&rdquo;</span>
                  </span>
                ))}
              </p>
              <p className="mt-1 text-sm">{flag.why}</p>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-3 text-xs text-muted">
        These are things the message says, not proof on their own - a real bank
        writes some of them too.
      </p>
    </div>
  );
}

// The explanation, translated and read aloud in the reader's language.
//
// The audio is fetched on demand and never on page load: it is a translation
// plus a TTS call per press, and most readers will not want it. Pressing play
// is the only thing that spends it.
function Listen({ narration }) {
  const [languages, setLanguages] = useState(null);
  const [language, setLanguage] = useState("en");
  const [state, setState] = useState("idle"); // idle | loading | ready | problem
  const [spoken, setSpoken] = useState(null);
  const urlRef = useRef(null);

  useEffect(() => {
    let live = true;
    loadLanguages().then((data) => {
      if (!live) return;
      setLanguages(data.languages);
      setLanguage(data.default ?? "en");
    });
    return () => {
      live = false;
    };
  }, []);

  // A blob URL is a document-lifetime reference. Without revoking it, every
  // language a reader tries leaks another ~700 KB for as long as the tab is
  // open.
  useEffect(
    () => () => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    },
    [],
  );

  function replaceAudio(base64) {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    urlRef.current = base64 ? audioUrl(base64) : null;
    return urlRef.current;
  }

  async function play() {
    setState("loading");
    const result = await speak({ narration, language });

    if (!result.ok) {
      replaceAudio(null);
      setSpoken({ ...result, url: null });
      setState("problem");
      return;
    }

    // ok true with no audio is the honest partial result: the translation
    // worked and only the voice is missing. The text is shown either way, and
    // the reason says which happened.
    const url = replaceAudio(result.audio);
    setSpoken({ ...result, url });
    setState(result.spoken ? "ready" : "problem");
  }

  const chosen = languages?.find((l) => l.code === language);
  const label = state === "loading" ? "Preparing…" : "Listen to this explanation";

  return (
    <div className="mt-6 border-t border-rule pt-5">
      <h3 className="text-sm font-semibold">Listen</h3>
      <p className="mt-1 text-sm text-muted">
        Hear this explanation read out, in your language.
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <label htmlFor="speak-language" className="sr-only">
          Language
        </label>
        <select
          id="speak-language"
          value={language}
          onChange={(e) => {
            setLanguage(e.target.value);
            setState("idle");
            setSpoken(null);
          }}
          disabled={!languages}
          className="rounded-md border border-rule bg-surface px-3 py-2 text-sm"
        >
          {(languages ?? [{ code: "en", native: "English", name: "English" }]).map((l) => (
            <option key={l.code} value={l.code}>
              {l.native === l.name ? l.name : `${l.native} — ${l.name}`}
            </option>
          ))}
        </select>

        <button
          type="button"
          onClick={play}
          disabled={state === "loading"}
          className="rounded-md border border-ink bg-ink px-4 py-2 text-sm font-medium text-surface disabled:opacity-60"
        >
          {label}
        </button>

        {chosen && !chosen.spoken && (
          <span className="text-xs text-muted">No voice for this language yet</span>
        )}
      </div>

      {spoken?.url && (
        <audio
          key={spoken.url}
          controls
          autoPlay
          src={spoken.url}
          className="mt-4 w-full"
        >
          Your browser cannot play audio.
        </audio>
      )}

      {spoken?.voice_is_approximate && (
        <p className="mt-3 text-xs text-muted">
          Read by the {spoken.voice?.toUpperCase()} voice, which reads this script
          but not this language exactly, so the pronunciation is approximate.
        </p>
      )}

      {/* The translation is shown whenever there is one, played or not. For a
          language with no voice it is the entire point of pressing the button,
          and for one with a voice it lets a reader follow along. */}
      {spoken?.ok && spoken.translated && spoken.text && (
        <div className="mt-4 rounded-md border border-rule bg-surface p-4">
          <p className="text-xs font-medium text-muted">{spoken.language_name}</p>
          <p className="mt-2 text-base break-words">{spoken.text}</p>
          <p className="mt-2 text-xs text-muted">
            Translated automatically, so the wording may be rough.
          </p>
        </div>
      )}

      {state === "problem" && spoken?.reason && (
        <p className="mt-3 text-sm text-warn">
          {AUDIO_PROBLEM[spoken.reason] ?? AUDIO_PROBLEM.failed}
        </p>
      )}
    </div>
  );
}
