// UI language: the four languages the detector supports.
//
// This translates the INTERFACE only. It has nothing to do with the language of
// the message being checked - that is detected per message on the server, and a
// Hindi message is read correctly whatever this is set to. The two are
// deliberately independent: someone who reads the app in English may well be
// forwarded a Gujarati scam, and someone who reads it in Gujarati gets English
// spam like everyone else.
//
// IMPORTANT: every non-English string in i18n.json is a machine translation and
// NEEDS NATIVE-SPEAKER REVIEW. Each locale carries a "_review" note saying so.
// The verdict labels and the guidance text are the ones that matter: they tell
// a person what to do about a possible fraud, so a wrong or unclear wording
// there is a safety problem rather than a cosmetic one.
import {
  createContext,
  createElement,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import strings from "./i18n.json";

// Order is the order they appear in the selector. Each name is written in its
// own language - someone looking for Gujarati is looking for "ગુજરાતી", not for
// the word "Gujarati" spelled out in an alphabet they may not be reading.
export const LOCALES = [
  { code: "en", name: "English" },
  { code: "hi", name: "हिंदी" },
  { code: "mr", name: "मराठी" },
  { code: "gu", name: "ગુજરાતી" },
];

export const DEFAULT_LOCALE = "en";

const LOCALE_CODES = LOCALES.map((l) => l.code);
const STORAGE_KEY = "smish.lang";

function isSupported(code) {
  return LOCALE_CODES.includes(code);
}

// navigator.language is a BCP 47 tag, so a phone set to Indian Hindi reports
// "hi-IN" rather than "hi". Only the primary subtag is of interest.
function localeFromBrowser() {
  const tags = [
    ...(Array.isArray(navigator.languages) ? navigator.languages : []),
    navigator.language,
  ];

  for (const tag of tags) {
    const base = String(tag || "").toLowerCase().split("-")[0];
    if (isSupported(base)) return base;
  }
  return DEFAULT_LOCALE;
}

// localStorage throws, not just returns null, in a locked-down private window -
// same reason InstallButton wraps its own access.
function readStored() {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    return isSupported(stored) ? stored : null;
  } catch {
    return null;
  }
}

function writeStored(code) {
  try {
    localStorage.setItem(STORAGE_KEY, code);
  } catch {
    // Not worth surfacing: the choice simply does not survive a reload.
  }
}

export function initialLocale() {
  return readStored() || localeFromBrowser();
}

// Look up "ui.phishingScore" or "verdicts.LEGITIMATE". A missing key falls back
// to English rather than rendering blank: an untranslated string is a gap in
// i18n.json, and showing the English one is always better than showing nothing
// where a verdict or a piece of safety guidance belongs.
function lookup(locale, path) {
  for (const code of [locale, DEFAULT_LOCALE]) {
    const value = path
      .split(".")
      .reduce((node, key) => (node == null ? node : node[key]), strings[code]);
    if (typeof value === "string") return value;
  }
  return null;
}

function fill(template, vars) {
  if (!vars) return template;
  return template.replace(/\{(\w+)\}/g, (whole, key) =>
    key in vars ? String(vars[key]) : whole,
  );
}

export function makeTranslator(locale) {
  // `fallback` is for strings that come from the SERVER rather than from
  // i18n.json - a verdict label this build has no translation for, say. The raw
  // value is shown instead of a key or an empty element.
  return function t(path, vars, fallback = null) {
    const template = lookup(locale, path);
    if (template === null) return fallback;
    return fill(template, vars);
  };
}

const LanguageContext = createContext(null);

export function LanguageProvider({ children }) {
  const [locale, setLocale] = useState(initialLocale);

  useEffect(() => {
    writeStored(locale);
    // Keeps assistive tech and the browser's own text handling in step with
    // what is actually on screen.
    document.documentElement.lang = locale;
  }, [locale]);

  const value = useMemo(
    () => ({ locale, setLocale, t: makeTranslator(locale) }),
    [locale],
  );

  // createElement rather than JSX: everything in lib/ is plain .js, and Vite
  // only compiles JSX in a .jsx file. One element is not worth either renaming
  // this module or making it the only .jsx in here.
  return createElement(LanguageContext.Provider, { value }, children);
}

export function useLanguage() {
  const value = useContext(LanguageContext);
  if (!value) {
    // A component rendered outside the provider would otherwise crash on
    // `t(...)`, which is a worse failure than falling back to English.
    return { locale: DEFAULT_LOCALE, setLocale: () => {}, t: makeTranslator(DEFAULT_LOCALE) };
  }
  return value;
}

// The verdict label, translated. The pipeline's labels are a closed set of six
// (src/pipeline/fusion.py), all of them keys in i18n.json, and an unrecognised
// one falls through to the server's own string rather than disappearing.
export function verdictLabel(t, label) {
  if (!label) return label;
  return t(`verdicts.${label}`, null, label);
}

// A detected language's name, in the reader's own language. The server sends
// it in English ("Hindi/Marathi"), and leaving it that way puts a Latin-script
// word in the middle of a Gujarati sentence. An unknown name falls back to the
// server's own string.
export function languageName(t, name) {
  if (!name) return name;
  return t(`languages.${name}`, null, name);
}

// The "what to do" line for a verdict. Null when there is no guidance for this
// label, so the caller can leave the block out entirely.
export function verdictGuidance(t, label) {
  if (!label) return null;
  return t(`guidance.${label}`, null, null);
}
