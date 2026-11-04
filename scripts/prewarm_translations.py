"""
Fill data/processed/translation_cache.json ahead of a deploy.

Why this exists: all three providers in src/pipeline/translate.py are free,
unofficial endpoints, and from the deployed Render instance both
deep-translator providers answer 429. A message translated here, from a
developer machine that they do answer, is written to the cache and committed -
so on the server that message is scored from disk with no network call at all.

It is not a test and it asserts nothing. Run it, read what it printed, commit
the cache if the translations look right:

    python scripts/prewarm_translations.py

The timeout is deliberately generous. A prewarm can afford to wait where the
live API cannot, so a provider that is merely slow still lands in the cache
instead of being skipped.
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Set before translate is imported, so timeout_seconds() reads it.
os.environ.setdefault("TRANSLATE_TIMEOUT", "20")

from src.pipeline.translate import (  # noqa: E402
    CACHE_PATH,
    detect_script,
    strip_urls,
    translate_to_english,
)

# The messages to warm. Real-world shapes rather than tidy samples: a Hindi
# electricity-disconnection scam with a callback number, a Gujarati KYC scam
# pointing at a raw IP address, and a genuine Marathi bill notice from the state
# distribution company - the legitimate one matters as much as the two scams,
# because a translation step that only ever sees phishing is a translation step
# nobody has checked for false positives.
MESSAGES = [
    "प्रिय उपभोक्ता, आपका पिछले महीने का बिजली बिल अपडेट नहीं हुआ है। आज रात 9:30 बजे आपका बिजली कनेक्शन काट दिया जाएगा। तुरंत बिजली अधिकारी से इस नंबर पर संपर्क करें: 9123456780",
    "પ્રિય ગ્રાહક, તમારું KYC અપડેટ થયું નથી, તેથી આજે રાત્રે તમારું બેંક ખાતું બ્લોક કરવામાં આવશે. ખાતું ચાલુ રાખવા માટે તરત જ આ લિંક પર તમારી વિગતો અપડેટ કરો: http://192.0.2.47/meridian-kyc/verify-account/update.php?id=88213",
    "प्रिय ग्राहक, आपले ऑक्टोबर 2026 चे वीज बिल तयार झाले आहे. बिलाची रक्कम आणि देय तारीख पाहण्यासाठी तसेच ऑनलाइन भरणा करण्यासाठी भेट द्या: https://www.mahadiscom.in/en/home/",
]


def main() -> int:
    failures = 0

    for number, message in enumerate(MESSAGES, 1):
        # Exactly what the pipeline sends: URLs stripped, script detected the
        # same way. Translating anything else would key the cache on text the
        # pipeline never produces, and the entry would never be hit.
        body = strip_urls(message)
        script = detect_script(message)

        outcome = translate_to_english(body, script=script)

        print(f"--- {number}. {outcome['source_language']} ({script})")
        print(f"    sent     : {body[:70]}...")
        if outcome["ok"]:
            print(f"    provider : {outcome['provider']}"
                  f"{' (from cache)' if outcome['cached'] else ''}")
            print(f"    english  : {outcome['text']}")
        else:
            failures += 1
            print("    FAILED   : no provider answered - nothing cached for this one")
        print()

    print(f"cache: {CACHE_PATH}")
    if failures:
        print(f"{failures} of {len(MESSAGES)} did not translate. Re-run to retry "
              "them; the ones that succeeded are already cached.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
