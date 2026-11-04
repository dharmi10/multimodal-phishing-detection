"""
Pre-warm the translation cache, so a demo never waits on the network.

    venv/Scripts/python.exe scripts/prewarm_translations.py

Every non-English message in data/multilingual_samples.csv, plus the demo
samples the frontend offers, is translated once and written to
data/processed/translation_cache.json. After that, checking any of those
messages is a disk read: no HTTP request, no rate limit, no 5-second wait.

This exists because the free translators are not reliable enough to stand in
front of a live demo. deep-translator's Google endpoint answers HTTP 429 from
shared IPs for long stretches, and MyMemory caps anonymous use per day. The
cache file is the mitigation, and it is worth committing: a fresh Render
container then starts with it already populated.

Re-run after editing the CSV. Already-cached messages are skipped, so a re-run
costs one line of output per message and no requests.
"""
import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.translate import (  # noqa: E402
    CACHE_PATH,
    SCRIPT_LATIN,
    _cache_key,
    _load_cache,
    detect_script,
    strip_urls,
    translate_to_english,
)

SAMPLES_CSV = PROJECT_ROOT / "data" / "multilingual_samples.csv"

# Be kinder to the providers than the pipeline is. Nothing is waiting on this
# script, and a pause between messages is the difference between warming twelve
# of them and being rate-limited after three.
PAUSE_SECONDS = 1.5

# The free endpoints are flaky rather than down - a message that fails once
# often succeeds on the next attempt a moment later.
ATTEMPTS_PER_MESSAGE = 3


def messages_from_csv(path: Path):
    """Every text in the samples CSV, in file order."""
    if not path.exists():
        print(f"  (no {path.name} - skipping)")
        return []

    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [
            (row.get("text") or "").strip()
            for row in csv.DictReader(handle)
            if (row.get("text") or "").strip()
        ]


def messages_from_demo_samples():
    """
    The three messages the frontend's example buttons send.

    Imported rather than copied so the two cannot drift apart. They are English
    today, and warming them is a no-op - but if a non-English example is ever
    added it gets warmed without anyone remembering to come back here.
    """
    try:
        from api.export_samples import SAMPLES
    except Exception as exc:  # noqa: BLE001 - optional input, never fatal
        print(f"  (could not read api/export_samples.py: {exc})")
        return []

    return [(s.get("text") or "").strip() for s in SAMPLES if s.get("text")]


def main() -> int:
    texts = []
    seen = set()
    print("Collecting messages:")
    for text in messages_from_csv(SAMPLES_CSV) + messages_from_demo_samples():
        if text not in seen:
            seen.add(text)
            texts.append(text)
    print(f"  {len(texts)} unique message(s)")

    # Only non-Latin text is ever translated, so warming an English message
    # would cache nothing. Filtered here rather than inside the loop so the
    # counts printed below describe real work.
    needs_translation = [
        (text, detect_script(text))
        for text in texts
        if detect_script(text) != SCRIPT_LATIN
    ]
    print(f"  {len(needs_translation)} need translation "
          f"({len(texts) - len(needs_translation)} already in Latin script)\n")

    cache = _load_cache()
    warmed = skipped = failed = 0

    for text, script in needs_translation:
        stripped = strip_urls(text)
        preview = text[:48].replace("\n", " ")

        if _cache_key(stripped) in cache:
            print(f"  cached  {preview}")
            skipped += 1
            continue

        for attempt in range(1, ATTEMPTS_PER_MESSAGE + 1):
            outcome = translate_to_english(stripped, script=script)
            if outcome["ok"] and outcome["text"]:
                print(f"  ok      {preview}  [{outcome['provider']}]")
                print(f"          -> {outcome['text'][:70]}")
                warmed += 1
                break
            if attempt < ATTEMPTS_PER_MESSAGE:
                time.sleep(PAUSE_SECONDS * attempt)
        else:
            print(f"  FAILED  {preview}")
            failed += 1

        time.sleep(PAUSE_SECONDS)

    print(f"\n{warmed} warmed, {skipped} already cached, {failed} failed")
    print(f"Cache: {CACHE_PATH}")

    if failed:
        # Non-zero so a pre-demo check notices. A partially warm cache is still
        # better than none, so nothing is rolled back.
        print("\nSome messages are NOT cached. They will be translated live "
              "(or report translation_failed) when checked. Re-run to retry.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
