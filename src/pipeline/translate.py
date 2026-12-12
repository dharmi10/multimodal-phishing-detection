r"""
Translation step — non-Latin-script messages, on their way to layer 1.

Layer 1 is an English TF-IDF + SVM. Nothing here retrains it; a message in any
other language is translated to English first and the ENGLISH text is what gets
scored. That is the whole design: translate, then score.

Coverage is every scheduled language of India, which is a consequence of the
design rather than a feature added to it: the model is never told which language
a message was in, so adding one costs a Unicode block in SCRIPT_RANGES and a
display label, never a retrain. The thirteen blocks in SCRIPT_RANGES cover all
22 of them; the languages that share a block (Hindi and Marathi, Bengali and
Assamese, Urdu and Kashmiri and Sindhi) are told apart by what the translator
reports detecting, not by their characters - see _language_for_script.

Romanized text - Hinglish and its equivalent in every other language - is Latin
script and goes straight to layer 1 untranslated. See detect_script.

Why it was needed at all: src/preprocessing/clean_text.py strips every
character outside [a-zA-Z0-9\s], so a message in any non-Latin script arrives
at the SVM as whatever Latin fragments it happened to contain. A Hindi KYC phish
cleaned down to "sbi kyc sbi kyc verify tk login", scored 0.34, and came out
LEGITIMATE - a false negative produced by the cleaning step, not by the model.

Where this sits in the flow (and why it cannot sit anywhere else):

    stage 0 extract()  ->  urls, sender_id      read off the ORIGINAL text
                       ->  text  ---------------> HERE -> layer 1

Stage 0 runs first and keeps its own result. The URLs go to layer 2 and the
sender to layer 3 exactly as before, both taken from the untranslated message:
a translated URL is a different URL, and a translated sender header is not a
sender header at all. The URLs are then stripped from the body before it is
sent off, so no link ever leaves this machine inside a translation request.

Providers are all free and keyless, tried in order:
    1. GoogleTranslator   (deep-translator's scrape of the mobile page)
    2. MyMemoryTranslator (fallback)
    3. gtx                (Google's translate_a endpoint - see GTX_URL)

The third one is there because of a measurement, not a preference: from the
deployed Render instance both deep-translator providers answered 429, while the
gtx endpoint answered normally. It is last because the first two are the
documented library path and work locally; it is PRESENT because without it the
server has no working translator at all. gtx is also the only one of the three
that reports which language it detected, which is what lets a Marathi message
be named "Marathi" instead of "Hindi/Marathi" - see _language_for_script.

None of the three is a contract. Any of them can rate-limit or change shape
without notice, which is why every successful translation is written to a disk
cache: once a message has been translated, it never needs the network again.
See scripts/prewarm_translations.py.

When all three fail, this reports failure and layer 1 abstains with the reason
"translation_failed". It must never fall through to scoring the untranslated
text - that text cleans down to a few stray Latin fragments, which reads as a
calm ordinary message and would turn a failed network call into a false
negative of exactly the kind this module exists to remove.
"""
import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

from .extract import URL_PATTERN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "translation_cache.json"

# Bump when the text that gets SENT changes shape (a different URL-stripping
# rule, say), because a cached entry is keyed by that text and served verbatim.
CACHE_VERSION = "1"

# How long to wait for one provider before giving up on it and trying the next.
# Overridable so a prewarm script can be patient and the live API cannot be.
TRANSLATE_TIMEOUT_ENV = "TRANSLATE_TIMEOUT"
DEFAULT_TIMEOUT = 5.0

# MyMemory rejects anything over 500 characters (deep_translator/mymemory.py
# enforces it client-side). The API caps a message at 1000, so a long Hindi SMS
# can exceed it; the fallback gets a truncated copy rather than nothing. Google
# allows 5000 and always sees the whole message.
MYMEMORY_MAX_CHARS = 500

# --- Script ranges ---------------------------------------------------------
# One Unicode block per writing system used by the scheduled languages of
# India. The block is what this module can see for itself; the LANGUAGE is a
# separate question, because several languages share one script and nothing in
# the characters distinguishes them (Hindi and Marathi are both Devanagari,
# Bengali and Assamese share one block, Urdu and Kashmiri both use the Arabic
# block). See _language_for_script for how that is resolved.
#
# Ranges are the primary blocks only. The Devanagari Extended, Vedic Extensions
# and Arabic Supplement blocks are deliberately left out: they carry historical
# and liturgical characters that do not appear in an SMS, and every character
# that does appear in one is in the primary block.
SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F),
    "bengali": (0x0980, 0x09FF),
    "gurmukhi": (0x0A00, 0x0A7F),
    "gujarati": (0x0A80, 0x0AFF),
    "odia": (0x0B00, 0x0B7F),
    "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF),
    "malayalam": (0x0D00, 0x0D7F),
    "sinhala": (0x0D80, 0x0DFF),
    "arabic": (0x0600, 0x06FF),
    "meetei_mayek": (0xABC0, 0xABFF),
    "ol_chiki": (0x1C50, 0x1C7F),
}

# Kept as module constants because callers and tests refer to them by name.
DEVANAGARI = SCRIPT_RANGES["devanagari"]
GUJARATI = SCRIPT_RANGES["gujarati"]

SCRIPT_LATIN = "latin"
SCRIPT_DEVANAGARI = "devanagari"
SCRIPT_GUJARATI = "gujarati"
SCRIPT_BENGALI = "bengali"
SCRIPT_GURMUKHI = "gurmukhi"
SCRIPT_ODIA = "odia"
SCRIPT_TAMIL = "tamil"
SCRIPT_TELUGU = "telugu"
SCRIPT_KANNADA = "kannada"
SCRIPT_MALAYALAM = "malayalam"
SCRIPT_SINHALA = "sinhala"
SCRIPT_ARABIC = "arabic"
SCRIPT_MEETEI_MAYEK = "meetei_mayek"
SCRIPT_OL_CHIKI = "ol_chiki"

LANG_ENGLISH = "English"
LANG_HINDI = "Hindi"
LANG_MARATHI = "Marathi"
LANG_GUJARATI = "Gujarati"
# Used when the text is Devanagari but no provider said which language it was.
# Honest rather than a coin flip: calling a Marathi message "Hindi" in the UI is
# a visible wrong answer, and the two score identically either way.
LANG_HINDI_OR_MARATHI = "Hindi/Marathi"

# The label to show for a script when no provider reported a language. A script
# written by exactly one scheduled language names that language outright; a
# shared script names the candidates, for the same reason Devanagari does.
_SCRIPT_LANGUAGE = {
    SCRIPT_DEVANAGARI: LANG_HINDI_OR_MARATHI,
    SCRIPT_GUJARATI: LANG_GUJARATI,
    SCRIPT_BENGALI: "Bengali/Assamese",
    SCRIPT_GURMUKHI: "Punjabi",
    SCRIPT_ODIA: "Odia",
    SCRIPT_TAMIL: "Tamil",
    SCRIPT_TELUGU: "Telugu",
    SCRIPT_KANNADA: "Kannada",
    SCRIPT_MALAYALAM: "Malayalam",
    SCRIPT_SINHALA: "Sinhala",
    SCRIPT_ARABIC: "Urdu/Kashmiri/Sindhi",
    SCRIPT_MEETEI_MAYEK: "Manipuri",
    SCRIPT_OL_CHIKI: "Santali",
}

# The source code to ask a provider for, per script. The two deep-translator
# providers do NOT take the same codes, which is a thing to get wrong exactly
# once: Google wants a bare ISO code, MyMemory insists on a locale ("hi" is
# rejected outright with LanguageNotSupportedException, "hi-IN" is accepted).
#
# Only the FALLBACK providers need these. GoogleTranslator is asked with
# source="auto" and gtx with sl=auto, so both handle a script absent from this
# table; a script with no MyMemory locale simply skips that one provider and
# goes on to gtx, rather than failing.
_SOURCE_CODE = {
    SCRIPT_DEVANAGARI: "hi",
    SCRIPT_GUJARATI: "gu",
    SCRIPT_BENGALI: "bn",
    SCRIPT_GURMUKHI: "pa",
    SCRIPT_ODIA: "or",
    SCRIPT_TAMIL: "ta",
    SCRIPT_TELUGU: "te",
    SCRIPT_KANNADA: "kn",
    SCRIPT_MALAYALAM: "ml",
    SCRIPT_SINHALA: "si",
    SCRIPT_ARABIC: "ur",
    SCRIPT_MEETEI_MAYEK: "mni",
    SCRIPT_OL_CHIKI: "sat",
}

_MYMEMORY_SOURCE = {
    SCRIPT_DEVANAGARI: "hi-IN",
    SCRIPT_GUJARATI: "gu-IN",
    SCRIPT_BENGALI: "bn-IN",
    SCRIPT_GURMUKHI: "pa-IN",
    SCRIPT_ODIA: "or-IN",
    SCRIPT_TAMIL: "ta-IN",
    SCRIPT_TELUGU: "te-IN",
    SCRIPT_KANNADA: "kn-IN",
    SCRIPT_MALAYALAM: "ml-IN",
    SCRIPT_SINHALA: "si-LK",
    SCRIPT_ARABIC: "ur-PK",
    # Manipuri and Santali have no MyMemory locale. Left out on purpose: an
    # invented code raises LanguageNotSupportedException on every message in
    # that language, which costs a provider attempt and a timeout for nothing.
}

# MyMemory's own code for English; plain "en" is not in its table either.
MYMEMORY_TARGET = "en-GB"

# A provider's own language code, mapped back to the label shown to a person.
# This is the only thing that can name a language exactly rather than by its
# script, so it covers every scheduled language, including the ones whose
# script is shared and the ones (Konkani, Maithili, Dogri, Bodo, Sanskrit,
# Nepali) that would otherwise be reported as "Hindi/Marathi".
_CODE_TO_LANGUAGE = {
    "hi": LANG_HINDI,
    "mr": LANG_MARATHI,
    "gu": LANG_GUJARATI,
    "en": LANG_ENGLISH,
    "bn": "Bengali",
    "as": "Assamese",
    "pa": "Punjabi",
    "or": "Odia",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "si": "Sinhala",
    "ur": "Urdu",
    "ks": "Kashmiri",
    "sd": "Sindhi",
    "ne": "Nepali",
    "sa": "Sanskrit",
    "kok": "Konkani",
    "mai": "Maithili",
    "doi": "Dogri",
    "brx": "Bodo",
    "mni": "Manipuri",
    "mni-Mtei": "Manipuri",
    "sat": "Santali",
}

PROVIDER_CACHE = "cache"
PROVIDER_GOOGLE = "google"
PROVIDER_MYMEMORY = "mymemory"
PROVIDER_GTX = "gtx"

# Google's "gtx" translation endpoint. Free, keyless, and - unlike the two
# deep-translator providers - it answers from a datacentre IP.
GTX_URL = "https://translate.googleapis.com/translate_a/single"

REASON_TRANSLATION_FAILED = "translation_failed"


def timeout_seconds() -> float:
    """Per-attempt wait, from the environment, falling back to the default."""
    try:
        value = float(os.environ.get(TRANSLATE_TIMEOUT_ENV, "").strip())
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if value > 0 else DEFAULT_TIMEOUT


def detect_script(text: str) -> str:
    """
    Which script `text` is written in: one of SCRIPT_RANGES's keys, or latin.

    Decided by counting characters in each block and taking the largest, not by
    first match. A real message mixes scripts constantly - an English bank name
    or a rupee amount inside a Hindi sentence, "KYC" written in Latin - and the
    script carrying the bulk of the text is the one that needs translating.

    Latin is the default rather than a match of its own, so romanized text in
    any of these languages ("aapka account band ho jayega", "ungal kanakku
    mudakkappadum") lands there and goes straight to layer 1 untranslated, which
    is what the English model was already scoring. Romanized Indian-language SMS
    is extremely common and this is the deliberate choice for it: a translator
    handed romanized text returns it near-verbatim, so the round trip would buy
    nothing and cost a network call on every such message.

    Ties go to whichever script SCRIPT_RANGES lists first. A tie only happens on
    a message that is half one script and half another, where either answer is
    as defensible as the other; what matters is that the choice is stable.
    """
    if not isinstance(text, str):
        return SCRIPT_LATIN

    counts = {}
    for char in text:
        code = ord(char)
        for script, (low, high) in SCRIPT_RANGES.items():
            if low <= code <= high:
                counts[script] = counts.get(script, 0) + 1
                break

    if not counts:
        return SCRIPT_LATIN
    return max(counts, key=lambda script: (counts[script], -list(SCRIPT_RANGES).index(script)))


def _language_for_script(script: str, source_code: Optional[str] = None) -> str:
    """
    The language label for a script, refined by a provider's detection when
    there is one.

    `source_code` is what the translator said the source language was. Only gtx
    reports it; deep-translator's GoogleTranslator returns the translated string
    and nothing else, and MyMemory is asked for a language rather than asked to
    detect one. So a message translated by either of the first two providers is
    named by its SCRIPT - exactly for a script only one language writes, and as
    a list of candidates ("Hindi/Marathi", "Bengali/Assamese") for a shared one
    - while one that reached gtx is named exactly.

    An unrecognised code falls back to the script's own label rather than being
    shown raw. The providers are unofficial endpoints and a code they return is
    not a promise; "Hindi/Marathi" is a worse answer than "Maithili" but it is
    never a wrong one, where printing "mai" at a person would be neither.
    """
    if source_code:
        known = _CODE_TO_LANGUAGE.get(source_code.strip())
        if not known:
            known = _CODE_TO_LANGUAGE.get(source_code.strip().lower())
        if known:
            return known

    return _SCRIPT_LANGUAGE.get(script, LANG_ENGLISH)


def strip_urls(text: str) -> str:
    """
    Remove every URL from the text before it is translated.

    Two reasons, and the first is the one that matters: a URL is the most
    sensitive thing in a smishing message, and a translation request is an
    outbound HTTP call to a third party. Stage 0 has already extracted the links
    and handed them to layer 2, so by the time the body reaches here the URLs
    have served their purpose and nothing downstream of this point needs them.

    The second is accuracy. A translator handed "sbi-verify.co.in/login" may
    transliterate it, split it, or drop it, and whatever comes back is no longer
    the link the message contained. Layer 1 never saw URLs anyway -
    clean_pipeline strips them - so removing them here changes no score.

    Deliberately the same URL_PATTERN stage 0 extracts with, so what is removed
    is exactly what was captured, with no third definition of "a URL" in the
    codebase to drift out of step.
    """
    if not isinstance(text, str):
        return ""
    return " ".join(URL_PATTERN.sub(" ", text).split())


def _cache_key(text: str, target: str = "en") -> str:
    """
    The cache key for one translation.

    English keeps the original one-part key, unchanged and deliberately so: the
    on-disk cache was built with it and every entry in it would be orphaned by a
    new scheme, costing a live translation on every message that is currently
    served from disk. Any other target is keyed with the target in it, because
    the same Hindi sentence translated to English and to Tamil are two different
    strings and must not collide.
    """
    salt = f"{CACHE_VERSION}:{text}" if target == "en" else f"{CACHE_VERSION}:{target}:{text}"
    return hashlib.sha256(salt.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _load_cache() -> Dict[str, Dict]:
    """
    Read the on-disk cache once per process.

    A missing, unreadable or corrupt file is not an error - it means nothing is
    cached yet. Translation must never fail because of its own cache.
    """
    if not CACHE_PATH.exists():
        return {}
    try:
        raw = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

    if not isinstance(raw, dict) or raw.get("version") != CACHE_VERSION:
        return {}

    entries = raw.get("entries")
    return entries if isinstance(entries, dict) else {}


def _save_cache(cache: Dict[str, Dict]) -> None:
    """Write the cache back, best-effort."""
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": CACHE_VERSION, "entries": cache}
        CACHE_PATH.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except (OSError, TypeError, ValueError):
        # Unwritable directory, or a result that will not serialise. Neither is
        # worth failing an analysis over.
        pass


def _call_with_timeout(func, seconds: float):
    """
    Run `func()` and stop waiting after `seconds`.

    deep-translator passes no timeout to requests.get, so neither of its two
    providers can be bounded through its own API, and an unanswered socket would
    otherwise hang the whole analysis. A daemon thread is what makes this safe:
    when the wait expires the request is abandoned where it is, and because the
    thread is a daemon a request that never returns cannot hold up interpreter
    shutdown.

    Returns (ok, value). ok is False on timeout or on any exception the provider
    raised - both mean "this provider did not answer", and the caller's job is
    the same either way: try the next one.
    """
    box = {}

    def run():
        try:
            box["value"] = func()
        except BaseException as exc:  # noqa: BLE001 - provider errors are data here
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)

    if thread.is_alive() or "error" in box:
        return False, None
    return True, box.get("value")


def _google(text: str, target: str = "en"):
    """deep-translator's Google scrape. Returns (translated, detected_code)."""
    from deep_translator import GoogleTranslator

    return GoogleTranslator(source="auto", target=target).translate(text), None


def _mymemory(text: str, script: str):
    """MyMemory, the documented fallback. Returns (english, detected_code)."""
    from deep_translator import MyMemoryTranslator

    # MyMemory has no "auto": the langpair must name a real source language, so
    # the script's code is used. hi-IN also handles a Marathi message acceptably
    # for a fallback, which is why Devanagari needs no split here.
    source = _MYMEMORY_SOURCE.get(script)
    if not source:
        raise ValueError(f"no MyMemory source language for script {script!r}")

    english = MyMemoryTranslator(source=source, target=MYMEMORY_TARGET).translate(
        text[:MYMEMORY_MAX_CHARS]
    )
    return english, None


def _gtx(text: str, target: str = "en"):
    """
    Translate via Google's gtx endpoint. Returns (translated, detected_code).

    The response is a nested array, not an object:

        [[["your account closed", "<original>", ...], ...], null, "hi", ...]
         ^ segment list, one per sentence              ^ detected source

    A long message comes back as SEVERAL segments and they have to be joined,
    or only the first sentence survives - which would quietly truncate exactly
    the long smishing messages that carry the most signal.
    """
    import requests

    response = requests.get(
        GTX_URL,
        params={"client": "gtx", "sl": "auto", "tl": target, "dt": "t", "q": text},
        timeout=timeout_seconds(),
    )
    response.raise_for_status()
    payload = response.json()

    segments = payload[0] or []
    translated = "".join(seg[0] for seg in segments if seg and seg[0])

    detected = payload[2] if len(payload) > 2 and isinstance(payload[2], str) else None
    return translated, detected


def translate_to_english(text: str, script: Optional[str] = None,
                         use_cache: bool = True) -> Dict:
    """
    Translate one message body to English.

    `text` must already have had its URLs stripped - call strip_urls first, or
    use translate_for_scoring, which does both.

    Returns:
        ok              : bool - False means no usable English text
        text            : str  - the English text ("" when ok is False)
        provider        : str  - cache / google / mymemory / gtx, None on failure
        source_language : str  - label for the source language
        reason          : str  - "translation_failed" when ok is False
        cached          : bool - served from disk, with no network call
    """
    script = script or detect_script(text)

    def result(ok, english="", provider=None, source_code_used=None, cached=False):
        return {
            "ok": ok,
            "text": english,
            "provider": provider,
            "source_language": _language_for_script(script, source_code_used),
            "reason": None if ok else REASON_TRANSLATION_FAILED,
            "cached": cached,
        }

    stripped = text.strip() if isinstance(text, str) else ""
    if not stripped:
        # Nothing to translate. Not a failure - the caller hands the empty
        # string to layer 1, which has its own answer for empty input.
        return result(True, "")

    cache = _load_cache() if use_cache else {}
    key = _cache_key(stripped)
    if use_cache:
        entry = cache.get(key)
        if isinstance(entry, dict) and entry.get("translated"):
            return result(
                True,
                entry["translated"],
                entry.get("provider") or PROVIDER_CACHE,
                entry.get("source_code"),
                cached=True,
            )

    seconds = timeout_seconds()
    attempts = (
        (PROVIDER_GOOGLE, lambda: _google(stripped)),
        (PROVIDER_MYMEMORY, lambda: _mymemory(stripped, script)),
        (PROVIDER_GTX, lambda: _gtx(stripped)),
    )

    for provider, call in attempts:
        ok, payload = _call_with_timeout(call, seconds)
        if not ok or not payload:
            continue

        english, detected = payload
        if not isinstance(english, str) or not english.strip():
            continue

        english = english.strip()
        if use_cache:
            # Only a code the provider actually REPORTED is stored. The code we
            # ASKED for is derived from the script, and writing that here then
            # reading it back on a cache hit would launder a guess into a
            # detection: every Devanagari message would come back labelled
            # "Hindi" and a Marathi one would be named wrongly.
            cache[key] = {
                "translated": english,
                "provider": provider,
                "source_code": detected,
            }
            _save_cache(cache)
            # The loaded copy is memoised for the life of the process, so drop
            # it: without this, a second identical message in the same process
            # would miss the entry that was just written.
            _load_cache.cache_clear()
        return result(True, english, provider, detected)

    return result(False)


def translate_for_scoring(text: str, use_cache: bool = True) -> Dict:
    """
    Detect, strip URLs, translate — the whole step, as layer 1 consumes it.

    Returns the five language fields the API exposes, plus `ok`/`reason` and the
    text to score:

        detected_language    : the language label shown to a person - named
                               exactly when a provider reported it ("Marathi"),
                               or by script when none did ("Hindi/Marathi")
        original_text        : the text as it arrived
        translated_text      : the English text, or None when none was needed
        translation_used     : was a translation actually scored
        translation_provider : cache / google / mymemory / gtx, or None
        scoring_text         : the text to hand to predict_sms
        ok                   : False only when translation was needed and failed
        reason               : "translation_failed" in that case

    Latin-script text returns immediately with translation_used False and its
    own text as scoring_text, so the English path makes no network call, reads
    no cache, and is byte-for-byte what it was before this module existed.
    """
    original = text if isinstance(text, str) else ""
    script = detect_script(original)

    if script == SCRIPT_LATIN:
        return {
            "detected_language": LANG_ENGLISH,
            "original_text": original,
            "translated_text": None,
            "translation_used": False,
            "translation_provider": None,
            "scoring_text": original,
            "ok": True,
            "reason": None,
        }

    outcome = translate_to_english(strip_urls(original), script=script,
                                   use_cache=use_cache)

    return {
        "detected_language": outcome["source_language"],
        "original_text": original,
        "translated_text": outcome["text"] or None,
        "translation_used": bool(outcome["ok"] and outcome["text"]),
        "translation_provider": outcome["provider"],
        "scoring_text": outcome["text"],
        "ok": outcome["ok"],
        "reason": outcome["reason"],
    }

def translate_from_english(text: str, target: str, use_cache: bool = True) -> Dict:
    """
    Translate English text INTO another language. The reverse of the detection
    path, and the only caller is speech.py.

    This direction exists for the explanation, never for the message. Nothing
    translated here is scored by anything: layer 1 reads English and only
    English, and a verdict is reached and finished before this function is
    reachable. What it carries is the plain explanation of a verdict, on its way
    to being spoken in the reader's own language (see src/pipeline/speech.py).

    Returns:
        ok       : bool - False means no translation was produced
        text     : str  - the translated text, or "" when ok is False
        provider : str  - cache / google / gtx, None on failure
        target   : str  - the language code that was asked for
        cached   : bool - served from disk, with no network call

    MyMemory is not in the chain here. It needs a locale rather than a language
    code in BOTH directions ("en-GB" to "ta-IN"), and its table does not hold
    every language this project supports; Google and gtx take a bare code and
    cover all of them. Two providers is enough for text that is regenerated on
    demand and whose failure costs the reader an audio button, not a verdict.

    An explanation is a far better cache candidate than a message: there are
    only so many ways the pipeline words a verdict, so the same paragraph is
    asked for again and again across different messages.
    """
    stripped = text.strip() if isinstance(text, str) else ""
    target = (target or "").strip().lower()

    if not stripped or not target:
        return {"ok": False, "text": "", "provider": None, "target": target,
                "cached": False}

    # Already in the asked-for language. No call, no cache entry.
    if target in ("en", "en-gb", "en-us"):
        return {"ok": True, "text": stripped, "provider": None, "target": "en",
                "cached": False}

    cache = _load_cache() if use_cache else {}
    key = _cache_key(stripped, target)
    if use_cache:
        entry = cache.get(key)
        if isinstance(entry, dict) and entry.get("translated"):
            return {"ok": True, "text": entry["translated"],
                    "provider": entry.get("provider") or PROVIDER_CACHE,
                    "target": target, "cached": True}

    seconds = timeout_seconds()
    attempts = (
        (PROVIDER_GOOGLE, lambda: _google(stripped, target)),
        (PROVIDER_GTX, lambda: _gtx(stripped, target)),
    )

    for provider, call in attempts:
        ok, payload = _call_with_timeout(call, seconds)
        if not ok or not payload:
            continue

        translated = payload[0]
        if not isinstance(translated, str) or not translated.strip():
            continue

        translated = translated.strip()
        if use_cache:
            cache[key] = {"translated": translated, "provider": provider,
                          "source_code": "en"}
            _save_cache(cache)
            _load_cache.cache_clear()
        return {"ok": True, "text": translated, "provider": provider,
                "target": target, "cached": False}

    return {"ok": False, "text": "", "provider": None, "target": target,
            "cached": False}
