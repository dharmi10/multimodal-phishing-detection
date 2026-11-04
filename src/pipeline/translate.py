r"""
Translation step — non-Latin-script messages, on their way to layer 1.

Layer 1 is an English TF-IDF + SVM. Nothing here retrains it; a Hindi, Marathi
or Gujarati message is translated to English first and the ENGLISH text is what
gets scored. That is the whole design: translate, then score.

Why it was needed at all: src/preprocessing/clean_text.py strips every
character outside [a-zA-Z0-9\s], so a Devanagari or Gujarati message cleaned
down to an empty string and layer 1 abstained on all of it. The message was not
scored as safe, but it was not scored at all.

Where this sits in the flow (and why it cannot sit anywhere else):

    stage 0 extract()  ->  urls, sender_id      read off the ORIGINAL text
                       ->  text  ---------------> HERE -> layer 1

Stage 0 runs first and keeps its own result. The URLs go to layer 2 and the
sender to layer 3 exactly as before, both taken from the untranslated message:
a translated URL is a different URL, and a translated sender header is not a
sender header at all. The URLs are then stripped from the body before it is
sent off, so no link ever leaves this machine inside a translation request.

Providers are all free and keyless, tried in order:
    1. gtx                (Google's translate_a endpoint - see GTX_URL)
    2. GoogleTranslator   (deep-translator's scrape of the mobile page)
    3. MyMemoryTranslator (last resort)

The order was settled by measurement, not preference. From the Render instance
the deep-translator scrape returned 429 and MyMemory returned 429, while gtx
answered in 0.6s - so the two that work from a laptop are exactly the two that
do not work in production, and the order has to put gtx first or the server
spends its whole timeout budget on providers that will refuse it.

None of them is a contract. Any of them can rate-limit or change shape without
notice, which is why every successful translation is written to a disk cache:
once a message has been translated, it never needs the network again. See
scripts/prewarm_translations.py.

When both providers fail, this reports failure and layer 1 abstains with the
reason "translation_failed". It must never fall through to scoring the
untranslated text — that text cleans down to nothing, which would read as a
calm, ordinary message and turn a failed network call into a false negative.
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
# Overridable so the test script can be patient and the live API cannot be.
TRANSLATE_TIMEOUT_ENV = "TRANSLATE_TIMEOUT"
DEFAULT_TIMEOUT = 5.0

# MyMemory rejects anything over 500 characters (deep_translator/mymemory.py
# enforces it client-side). The API caps a message at 1000, so a long Hindi SMS
# can exceed it; the fallback gets a truncated copy rather than nothing. Google,
# the primary, allows 5000 and always sees the whole message.
MYMEMORY_MAX_CHARS = 500

# --- Script ranges ---------------------------------------------------------
# Hindi and Marathi share the Devanagari block, so the script alone cannot tell
# them apart - see _language_for_script.
DEVANAGARI = (0x0900, 0x097F)
GUJARATI = (0x0A80, 0x0AFF)

SCRIPT_LATIN = "latin"
SCRIPT_DEVANAGARI = "devanagari"
SCRIPT_GUJARATI = "gujarati"

LANG_ENGLISH = "English"
LANG_HINDI = "Hindi"
LANG_MARATHI = "Marathi"
LANG_GUJARATI = "Gujarati"
# Used when the text is Devanagari but no provider said which language it was.
# Honest rather than a coin flip: calling a Marathi message "Hindi" in the UI is
# a visible wrong answer, and the two score identically either way.
LANG_HINDI_OR_MARATHI = "Hindi/Marathi"

# The source code to ask a provider for, per script. The two providers do NOT
# take the same codes, which is a thing to get wrong exactly once: Google wants
# a bare ISO code, MyMemory insists on a locale ("hi" is rejected outright with
# LanguageNotSupportedException, "hi-IN" is accepted).
_SOURCE_CODE = {
    SCRIPT_DEVANAGARI: "hi",
    SCRIPT_GUJARATI: "gu",
}

_MYMEMORY_SOURCE = {
    SCRIPT_DEVANAGARI: "hi-IN",
    SCRIPT_GUJARATI: "gu-IN",
}

# MyMemory's own code for English; plain "en" is not in its table either.
MYMEMORY_TARGET = "en-GB"

# A provider's own language code, mapped back to the label shown to a person.
_CODE_TO_LANGUAGE = {
    "hi": LANG_HINDI,
    "mr": LANG_MARATHI,
    "gu": LANG_GUJARATI,
    "en": LANG_ENGLISH,
}

PROVIDER_CACHE = "cache"
PROVIDER_GTX = "gtx"
PROVIDER_GOOGLE = "google"
PROVIDER_MYMEMORY = "mymemory"

# Google's "gtx" translation endpoint. Free, keyless, and - unlike the other
# two - it actually answers from a datacentre IP, which is the only kind this
# code runs on in production. Measured from the Render instance: the page
# deep-translator scrapes returned 429, MyMemory returned 429, and this
# returned a translation in 0.6s. That is why it is tried FIRST; the other two
# stay as fallbacks because they are what works from a laptop.
#
# It also reports the language it detected, which nothing else here does, and
# that is what finally tells Hindi from Marathi instead of labelling both
# "Hindi/Marathi".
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
    Which script `text` is written in: devanagari, gujarati, or latin.

    Decided by counting characters in each block and taking the larger, not by
    first match. A real message mixes scripts constantly - an English bank name
    or a rupee amount inside a Hindi sentence, "KYC" written in Latin - and the
    script carrying the bulk of the text is the one that needs translating.

    Latin is the default rather than a match of its own, so romanized Hinglish
    ("aapka account band ho jayega") lands there and goes straight to layer 1
    untranslated, which is what the English model was already scoring.
    """
    if not isinstance(text, str):
        return SCRIPT_LATIN

    devanagari = gujarati = 0
    for char in text:
        code = ord(char)
        if DEVANAGARI[0] <= code <= DEVANAGARI[1]:
            devanagari += 1
        elif GUJARATI[0] <= code <= GUJARATI[1]:
            gujarati += 1

    if not devanagari and not gujarati:
        return SCRIPT_LATIN
    return SCRIPT_DEVANAGARI if devanagari >= gujarati else SCRIPT_GUJARATI


def _language_for_script(script: str, source_code: Optional[str] = None) -> str:
    """
    The language label for a script, refined by a provider's detection when
    there is one.

    `source_code` is what the translator said the source language was. Neither
    free provider actually reports it - deep-translator's GoogleTranslator
    returns the translated string and nothing else - so in practice Devanagari
    is labelled "Hindi/Marathi". The parameter is here because that is a
    property of today's providers, not of this pipeline: anything that can
    report "mr" gets Marathi named correctly without another change here.
    """
    if source_code:
        known = _CODE_TO_LANGUAGE.get(source_code.strip().lower())
        if known:
            return known

    if script == SCRIPT_GUJARATI:
        return LANG_GUJARATI
    if script == SCRIPT_DEVANAGARI:
        return LANG_HINDI_OR_MARATHI
    return LANG_ENGLISH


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


def _cache_key(text: str) -> str:
    return hashlib.sha256(f"{CACHE_VERSION}:{text}".encode("utf-8")).hexdigest()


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

    deep-translator passes no timeout to requests.get, so neither provider can
    be bounded through its own API, and an unanswered socket would otherwise
    hang the whole analysis. A daemon thread is what makes this safe: when the
    wait expires the request is abandoned where it is, and because the thread is
    a daemon a request that never returns cannot hold up interpreter shutdown.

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


def _gtx(text: str):
    """
    Translate via Google's gtx endpoint. Returns (english, detected_code).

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
        params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": text},
        timeout=timeout_seconds(),
    )
    response.raise_for_status()
    payload = response.json()

    segments = payload[0] or []
    english = "".join(seg[0] for seg in segments if seg and seg[0])

    detected = payload[2] if len(payload) > 2 and isinstance(payload[2], str) else None
    return english, detected


def _google(text: str):
    from deep_translator import GoogleTranslator

    return GoogleTranslator(source="auto", target="en").translate(text), None


def _mymemory(text: str, script: str):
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


def translate_to_english(text: str, script: Optional[str] = None,
                         use_cache: bool = True) -> Dict:
    """
    Translate one message body to English.

    `text` must already have had its URLs stripped - call strip_urls first, or
    use translate_for_scoring, which does both.

    Returns:
        ok              : bool - False means no usable English text
        text            : str  - the English text ("" when ok is False)
        provider        : str  - cache / google / mymemory, None on failure
        source_language : str  - label for the source language
        reason          : str  - "translation_failed" when ok is False
        cached          : bool - served from disk, with no network call
    """
    script = script or detect_script(text)
    source_code = _SOURCE_CODE.get(script, "auto")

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

    # gtx first: it is the one that answers from a server. See GTX_URL.
    attempts = (
        (PROVIDER_GTX, lambda: _gtx(stripped)),
        (PROVIDER_GOOGLE, lambda: _google(stripped)),
        (PROVIDER_MYMEMORY, lambda: _mymemory(stripped, script)),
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
            # asked for is derived from the script and storing that would
            # launder a guess into a detection, labelling every Devanagari
            # message "Hindi" and naming a Marathi one wrongly. gtx reports a
            # real one; the other two report nothing and store None.
            cache[key] = {
                "translated": english,
                "provider": provider,
                "source_code": detected,
            }
            _save_cache(cache)
        return result(True, english, provider, detected)

    return result(False)


def translate_for_scoring(text: str, use_cache: bool = True) -> Dict:
    """
    Detect, strip URLs, translate — the whole step, as layer 1 consumes it.

    Returns the five result fields the API exposes, plus `ok`/`reason` and the
    text to score:

        detected_language    : "English" / "Hindi/Marathi" / "Gujarati"
        original_text        : the text as it arrived
        translated_text      : the English text, or None when none was needed
        translation_used     : was a translation actually scored
        translation_provider : cache / google / mymemory, or None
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
