"""
Per-language accuracy check for the multilingual pipeline.

    venv/Scripts/python.exe scripts/test_multilingual.py
    venv/Scripts/python.exe scripts/test_multilingual.py path/to/other.csv

Reads a CSV with three columns:

    text      the message exactly as it would arrive
    language  english | hindi | marathi | gujarati  (how the row is GROUPED)
    label     phishing | legitimate                 (the ground truth)

and prints, per language: how many phishing messages were caught, how many
legitimate ones were correctly let through, and how many rows failed to
translate at all.

The three are reported separately on purpose. A single accuracy number hides
the distinction that matters here - a missed phishing message and a false alarm
on a real bank SMS are different failures - and it would quietly absorb the
translation failures, which are not detection results at all but an outage in
the step before detection.

`language` is the row's own claim and is NOT checked against what the pipeline
detected. The detected language is printed alongside it, so a disagreement is
visible: a Marathi row coming back "Hindi/Marathi" is expected (the script is
shared and no free provider reports which it was), while a Gujarati row coming
back "English" means the text is not in the script it says it is.

This runs the WHOLE pipeline, not just layer 1, so layer 2 fetches every link
live. Expect it to be slow, and expect a row's verdict to move if a link in it
dies. Pre-warm the translation cache first (scripts/prewarm_translations.py)
or the providers will rate-limit a long run partway through.
"""
import csv
import sys
from collections import OrderedDict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.pipeline import analyze_sms  # noqa: E402
from src.pipeline.translate import REASON_TRANSLATION_FAILED  # noqa: E402

DEFAULT_CSV = PROJECT_ROOT / "data" / "multilingual_samples.csv"

PHISHING_LABELS = {"phishing", "phish", "smish", "smishing", "spam", "1"}
LEGITIMATE_LABELS = {"legitimate", "legit", "ham", "0"}

# The fusion verdict counts as "caught" when it is anything but LEGITIMATE.
# A borderline/suspicious verdict on a phishing message is a warning the user
# actually sees, so scoring it as a miss would understate the pipeline; on a
# legitimate message it is not a clean pass either, so it is not scored as one.
VERDICT_LEGITIMATE = "LEGITIMATE"


def is_phishing(label: str) -> bool:
    return (label or "").strip().lower() in PHISHING_LABELS


def is_legitimate(label: str) -> bool:
    return (label or "").strip().lower() in LEGITIMATE_LABELS


def blank_tally():
    return {
        "phishing_total": 0,
        "phishing_caught": 0,
        "legit_total": 0,
        "legit_passed": 0,
        "translation_failed": 0,
        "unlabelled": 0,
    }


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"text", "language", "label"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(
                f"{path.name} is missing column(s): {', '.join(sorted(missing))}\n"
                f"Found: {', '.join(reader.fieldnames or ['(none)'])}"
            )
        return [row for row in reader if (row.get("text") or "").strip()]


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not path.exists():
        raise SystemExit(f"No such CSV: {path}")

    rows = read_rows(path)
    print(f"{path.name}: {len(rows)} message(s)\n")

    tallies = OrderedDict()

    for index, row in enumerate(rows, start=1):
        text = row["text"].strip()
        language = (row.get("language") or "unspecified").strip().lower()
        label = row.get("label") or ""

        tally = tallies.setdefault(language, blank_tally())

        result = analyze_sms(text)
        layer1 = result["layer1_sms"]
        verdict = result["fusion"]["label"]
        detected = layer1.get("detected_language")

        # A translation failure is counted and reported, and deliberately NOT
        # also counted as a detection miss. The pipeline did not get a chance to
        # judge the message; folding it into the miss count would blame the
        # model for a network outage. The row's verdict is still printed, since
        # layers 2-4 may well have caught it on the link alone.
        failed = REASON_TRANSLATION_FAILED in (layer1.get("note") or "")
        if failed:
            tally["translation_failed"] += 1

        if is_phishing(label):
            tally["phishing_total"] += 1
            caught = verdict != VERDICT_LEGITIMATE
            if caught:
                tally["phishing_caught"] += 1
            outcome = "CAUGHT" if caught else "MISSED"
        elif is_legitimate(label):
            tally["legit_total"] += 1
            passed = verdict == VERDICT_LEGITIMATE
            if passed:
                tally["legit_passed"] += 1
            outcome = "passed" if passed else "FALSE ALARM"
        else:
            tally["unlabelled"] += 1
            outcome = f"(unrecognised label {label!r})"

        flags = []
        if failed:
            flags.append("TRANSLATION FAILED")
        elif layer1.get("translation_used"):
            flags.append(f"translated via {layer1.get('translation_provider')}")

        print(f"[{index:>3}] {language:<10} {outcome:<12} verdict={verdict:<12} "
              f"detected={detected}")
        print(f"      {text[:72]}")
        if layer1.get("translated_text"):
            print(f"      -> {layer1['translated_text'][:72]}")
        if flags:
            print(f"      {'; '.join(flags)}")

    print("\n" + "=" * 78)
    print(f"{'language':<12}{'phishing caught':>18}{'legit passed':>16}"
          f"{'translation fails':>20}")
    print("=" * 78)

    overall = blank_tally()
    for language, tally in tallies.items():
        for key in overall:
            overall[key] += tally[key]
        print(_summary_line(language, tally))

    if len(tallies) > 1:
        print("-" * 78)
        print(_summary_line("ALL", overall))

    if overall["unlabelled"]:
        print(f"\n{overall['unlabelled']} row(s) had an unrecognised label and "
              f"were not scored. Use phishing/legitimate.")
    if overall["translation_failed"]:
        print(f"\n{overall['translation_failed']} row(s) could not be "
              f"translated, so layer 1 abstained on them rather than scoring "
              f"them as safe. Run scripts/prewarm_translations.py and retry.")
        return 1
    return 0


def _summary_line(language: str, tally: dict) -> str:
    phishing = (f"{tally['phishing_caught']}/{tally['phishing_total']}"
                if tally["phishing_total"] else "-")
    legit = (f"{tally['legit_passed']}/{tally['legit_total']}"
             if tally["legit_total"] else "-")
    return (f"{language:<12}{phishing:>18}{legit:>16}"
            f"{tally['translation_failed']:>20}")


if __name__ == "__main__":
    raise SystemExit(main())
