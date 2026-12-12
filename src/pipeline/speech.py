r"""
The explanation, spoken aloud, in the language the reader picked.

Why this exists: the whole point of the plain explanation in advice.py is that
someone who is not a security researcher can act on it. A written explanation
still asks for one thing the most-targeted people often do not have, which is
the ability to read - and text-message scams land hardest exactly there. A
person who cannot read the SMS cannot read the warning about the SMS either.

So the output is audio, and the audio is in their language, not in English:

    pipeline result
        -> advice.plain_explanation()   the words, in English
        -> advice.narration()           those words as prose for a listener
        -> translate_from_english()     the same prose in their language
        -> gTTS                         an MP3 of it

The translation step is the same one layer 1 uses, run backwards. That is the
whole reason this can cover as many languages as it does: nothing here knows
anything about any language, so adding one is an entry in LANGUAGES.

Three honest limits, all of them reported to the caller rather than hidden:

  Not every language has a voice. gTTS speaks 13 of the languages here. The
  rest return the TRANSLATED TEXT with spoken=False, so a UI can still show it
  in their script, and offer the device's own speech engine - which may have a
  voice Google does not - rather than a silent button.

  A voice can read a script it was not trained for. Several languages with no
  voice of their own are written in a script that does have one: Maithili,
  Dogri, Konkani and Sanskrit are Devanagari like Hindi, Assamese is Bengali's
  script. Those are read by the relative's voice, which pronounces the words
  approximately and intelligibly rather than correctly. VOICE_FALLBACK names
  every one of these and `voice_is_approximate` says so in the response, because
  a reader hearing their language read with another's accent deserves to know
  that is what happened and not conclude the app is broken.

  A translated safety warning is a machine translation. It is produced by the
  same free endpoints that translate the messages, and it can be clumsy. It is
  worth it: a clumsy "do not share your OTP with anyone" in Tamil reaches
  someone that a perfect English sentence does not.

Nothing in this module can change a verdict. It is handed finished text.
"""
import io
from typing import Dict, List, Optional

from .translate import translate_from_english

# --- The languages a reader can pick --------------------------------------
# Every scheduled language of India, plus English. `name` is what an English
# interface calls it, `native` is what it is called in its own script - which is
# the one that matters here, because someone choosing a language they cannot
# read English in needs to recognise it by sight.
#
# `voice` is the gTTS language code, or None when gTTS has no voice at all for
# it. `code` is what the translator is asked for.
LANGUAGES = [
    {"code": "en", "name": "English", "native": "English", "voice": "en"},
    {"code": "hi", "name": "Hindi", "native": "हिन्दी", "voice": "hi"},
    {"code": "bn", "name": "Bengali", "native": "বাংলা", "voice": "bn"},
    {"code": "mr", "name": "Marathi", "native": "मराठी", "voice": "mr"},
    {"code": "te", "name": "Telugu", "native": "తెలుగు", "voice": "te"},
    {"code": "ta", "name": "Tamil", "native": "தமிழ்", "voice": "ta"},
    {"code": "gu", "name": "Gujarati", "native": "ગુજરાતી", "voice": "gu"},
    {"code": "ur", "name": "Urdu", "native": "اردو", "voice": "ur"},
    {"code": "kn", "name": "Kannada", "native": "ಕನ್ನಡ", "voice": "kn"},
    {"code": "ml", "name": "Malayalam", "native": "മലയാളം", "voice": "ml"},
    {"code": "pa", "name": "Punjabi", "native": "ਪੰਜਾਬੀ", "voice": "pa"},
    {"code": "ne", "name": "Nepali", "native": "नेपाली", "voice": "ne"},
    {"code": "or", "name": "Odia", "native": "ଓଡ଼ିଆ", "voice": None},
    {"code": "as", "name": "Assamese", "native": "অসমীয়া", "voice": None},
    {"code": "mai", "name": "Maithili", "native": "मैथिली", "voice": None},
    {"code": "sa", "name": "Sanskrit", "native": "संस्कृतम्", "voice": None},
    {"code": "kok", "name": "Konkani", "native": "कोंकणी", "voice": None},
    {"code": "doi", "name": "Dogri", "native": "डोगरी", "voice": None},
    {"code": "brx", "name": "Bodo", "native": "बड़ो", "voice": None},
    {"code": "sd", "name": "Sindhi", "native": "سنڌي", "voice": None},
    {"code": "ks", "name": "Kashmiri", "native": "کٲشُر", "voice": None},
    {"code": "mni-Mtei", "name": "Manipuri", "native": "ꯃꯩꯇꯩꯂꯣꯟ", "voice": None},
    {"code": "sat", "name": "Santali", "native": "ᱥᱟᱱᱛᱟᱲᱤ", "voice": None},
]

BY_CODE = {language["code"]: language for language in LANGUAGES}

DEFAULT_LANGUAGE = "en"

# A voice that can READ THE SCRIPT a voiceless language is written in.
#
# This is a pronunciation substitution and not a translation: the text stays in
# the language the reader asked for, and another language's voice reads those
# characters. It works because these pairs share a script and most of its
# sound values - a Hindi voice reading Maithili is an accent, not gibberish.
#
# Only same-script pairs are listed. Odia, Manipuri and Santali have scripts
# that nothing in gTTS can read at all, so they get no fallback and no audio;
# an unrelated voice handed their characters produces silence or noise, which is
# worse than an honest "no voice for this language" and a visible translation.
VOICE_FALLBACK = {
    "mai": "hi",        # Maithili - Devanagari
    "sa": "hi",         # Sanskrit - Devanagari
    "kok": "mr",        # Konkani - Devanagari, and Marathi is its closest voice
    "doi": "hi",        # Dogri - Devanagari
    "brx": "hi",        # Bodo - Devanagari
    "as": "bn",         # Assamese - Bengali script, and a close relative
    "sd": "ur",         # Sindhi - Perso-Arabic
    "ks": "ur",         # Kashmiri - Perso-Arabic
}

REASON_UNKNOWN_LANGUAGE = "unknown_language"
REASON_TRANSLATION_FAILED = "translation_failed"
REASON_NO_VOICE = "no_voice_for_language"
REASON_SYNTHESIS_FAILED = "synthesis_failed"


def supported_languages() -> List[Dict]:
    """
    The language list a UI builds its picker from.

    `spoken` answers the only question the picker needs to ask: will pressing
    play produce sound. `voice_is_approximate` is for the note beside it.
    """
    listed = []
    for language in LANGUAGES:
        voice = voice_for(language["code"])
        listed.append({
            "code": language["code"],
            "name": language["name"],
            "native": language["native"],
            "spoken": voice is not None,
            "voice_is_approximate": voice is not None and language["voice"] is None,
        })
    return listed


def voice_for(code: str) -> Optional[str]:
    """
    The gTTS voice to read `code` with, or None when nothing can read it.

    The language's own voice first, then a voice for its script (see
    VOICE_FALLBACK). None means no audio is possible and the caller should fall
    back to showing the text.
    """
    language = BY_CODE.get(code)
    if language is None:
        return None
    return language["voice"] or VOICE_FALLBACK.get(code)


def synthesize(text: str, voice: str) -> bytes:
    """
    One block of text as MP3 bytes, via gTTS.

    gTTS is imported here rather than at module scope on purpose: it is needed
    only when someone presses play, and the import pulls in a network-facing
    client. Importing it at the top would make `import speech` - which
    api/main.py does at startup to serve the language list - depend on a package
    that has nothing to do with answering that request.

    Raises whatever gTTS raises. The caller turns a failure into a reported
    reason rather than a 500; see speak().
    """
    from gtts import gTTS

    buffer = io.BytesIO()
    gTTS(text=text, lang=voice, slow=False).write_to_fp(buffer)
    return buffer.getvalue()


def speak(narration: str, language: str = DEFAULT_LANGUAGE,
          audio: bool = True) -> Dict:
    """
    One plain explanation, translated and spoken.

    `narration` is advice.narration() - English prose written to be heard.
    `language` is a code from LANGUAGES. `audio` False translates only, which is
    what a caller showing the text wants and which costs no synthesis.

    Returns:
        ok                   : bool - was there any usable output at all
        language             : the code that was asked for
        language_name        : its English name
        text                 : the narration in that language ("" on failure)
        translated           : was a translation performed (False for English)
        provider             : which translator answered, or None
        spoken               : is `audio` populated
        audio                : MP3 bytes, or None
        voice                : the gTTS voice used, or None
        voice_is_approximate : the voice belongs to a related language, not this
                               one - it reads the script, see VOICE_FALLBACK
        reason               : why something is missing, or None

    `ok` is about the TEXT, not the audio. A language with no voice still
    returns ok True with the translated text and spoken False, because that
    result is useful - a reader can see their own language on screen - and
    failing it would throw away a good translation over a missing voice.
    """
    language = (language or DEFAULT_LANGUAGE).strip() or DEFAULT_LANGUAGE
    entry = BY_CODE.get(language)

    def result(**overrides) -> Dict:
        base = {
            "ok": False,
            "language": language,
            "language_name": entry["name"] if entry else None,
            "text": "",
            "translated": False,
            "provider": None,
            "spoken": False,
            "audio": None,
            "voice": None,
            "voice_is_approximate": False,
            "reason": None,
        }
        base.update(overrides)
        return base

    if entry is None:
        return result(reason=REASON_UNKNOWN_LANGUAGE)

    if not isinstance(narration, str) or not narration.strip():
        return result(reason=REASON_TRANSLATION_FAILED)

    translation = translate_from_english(narration, entry["code"])
    if not translation["ok"]:
        # The reader asked for their language and got nothing in it. English is
        # NOT substituted here: silently answering in a language someone said
        # they do not read looks like the feature worked when it did not, and
        # the caller can make that choice for itself knowing the reason.
        return result(reason=REASON_TRANSLATION_FAILED)

    text = translation["text"]
    translated = entry["code"] != "en"

    if not audio:
        return result(ok=True, text=text, translated=translated,
                      provider=translation["provider"])

    voice = voice_for(entry["code"])
    if voice is None:
        return result(ok=True, text=text, translated=translated,
                      provider=translation["provider"], reason=REASON_NO_VOICE)

    try:
        mp3 = synthesize(text, voice)
    except Exception:  # noqa: BLE001 - any synthesis failure is one outcome here
        # gTTS reaches Google's TTS endpoint, which can rate-limit or be
        # unreachable from a datacentre IP exactly as the translators can. The
        # text is already in hand and still worth returning.
        return result(ok=True, text=text, translated=translated,
                      provider=translation["provider"],
                      voice=voice, reason=REASON_SYNTHESIS_FAILED)

    return result(ok=True, text=text, translated=translated,
                  provider=translation["provider"], spoken=True, audio=mp3,
                  voice=voice,
                  voice_is_approximate=entry["voice"] is None)
