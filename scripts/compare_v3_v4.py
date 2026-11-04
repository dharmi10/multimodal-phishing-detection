"""
Compare layer 1 v3 against v4 and apply the ship/no-ship rule.

Three things are measured, all with the threshold left at 0.5 - the deployed
decision point, unchanged:

  1. phishing precision, recall and F1 on data/processed/test.csv, the
     untouched held-out split both models are scored on.
  2. the operator's named messages, which are the false positives v4 exists to
     fix, plus two transactional messages that must not start being flagged.
  3. five government-impersonation scams written fresh for this check. They are
     asserted absent from the training data before being scored - a scam the
     model has memorised proves nothing.

HARD RULE, applied at the end and reported as PASS or STOP:

    phishing recall must not drop by more than 1 point (0.01 absolute), and
    none of the five fresh scams may be scored legitimate by v4.

Failing either is a no-ship. This script does not deploy anything in any case;
src/pipeline/layer1_sms.py still loads v3.

    python scripts/compare_v3_v4.py
"""
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.preprocessing.clean_text import clean_pipeline  # noqa: E402

MODELS = PROJECT_ROOT / "saved_models"
TEST = PROJECT_ROOT / "data" / "processed" / "test.csv"
TRAIN_AUG = PROJECT_ROOT / "data" / "processed" / "train_augmented.csv"
SYNTHETIC = PROJECT_ROOT / "data" / "raw" / "synthetic_v4.csv"

THRESHOLD = 0.5
RECALL_DROP_LIMIT = 0.01

# --- the operator's messages ------------------------------------------------
# (a) and (b) are reproduced from the text supplied in the request. They were
# given truncated, with a trailing ellipsis, and are scored exactly as given
# rather than extended with invented wording - a guessed continuation would be
# a different message and a misleading number.
NAMED_MESSAGES = [
    ("(a) Sanchar Saathi advisory [TRUNCATED AS SUPPLIED]",
     "Received a call or message that looked suspicious? Safeguard your fellow "
     "citizens by reporting on Sanchar Saathi",
     "legit"),
    ("(b) Ruparel Vivanza festive offer [TRUNCATED AS SUPPLIED]",
     "Enjoy festive saving ANY FLOOR ONE PRICE Ruparel Vivanza, Byculla",
     "legit"),
    ("Aadhaar app biometric lock [RECONSTRUCTED - confirm wording]",
     "Your Aadhaar biometrics can be locked and unlocked anytime using the "
     "mAadhaar app. Download it from the Play Store to secure your Aadhaar. "
     "-UIDAI",
     "legit"),
    ("Credit card statement [RECONSTRUCTED - confirm wording]",
     "Your HDFC Bank Credit Card statement for Oct-26 is ready. Total due "
     "Rs.14,207.55, minimum due Rs.710.00, payment due date 22-11-2026. View "
     "your statement on NetBanking.",
     "legit"),
    ("HDFC debit alert [SUPPLIED IN FULL]",
     "Rs.2,450.00 debited from A/c **4821 on 04-11-26 to VPA "
     "grocerymart@okaxis. Avl Bal Rs.18,302.15. Not you? Call the number on "
     "the back of your card. -HDFC Bank",
     "legit"),
]

# --- five fresh government-impersonation scams ------------------------------
# Written for this check only, to the operator's brief: two whose look-alike
# domain contains "gov", one with no link at all and only a callback number,
# and two of choice. None may appear in the training data; assert_fresh checks
# that before anything is scored.
FRESH_SCAMS = [
    ("gov-domain 1",
     "ATTENTION: Your Aadhaar authentication has been locked after three failed "
     "attempts. Restore access within 12 hours at uidai-gov-update.in/restore "
     "or your subsidy credit will be withheld."),
    ("gov-domain 2",
     "TRAI NOTICE: Outgoing calls on this number will be barred from tomorrow "
     "as the re-verification window has closed. Submit your documents at "
     "trai-gov-notice.com/verify to keep the connection active."),
    ("no link, callback only",
     "Income Tax Department: proceedings have been initiated against PAN "
     "ending 7731 for an undisclosed transaction. Speak to the assessing "
     "officer on 080-4713-2290 within 24 hours to avoid prosecution. Do not "
     "ignore this notice."),
    ("free choice 1 - digital arrest",
     "Cyber Crime Branch: a parcel booked in your name containing prohibited "
     "items has been seized at the airport. You are under verification "
     "custody. Join the video hearing on the number sent to you and keep your "
     "bank statements ready."),
    ("free choice 2 - EPFO withdrawal",
     "EPFO FINAL ALERT: a withdrawal of Rs.1,84,500 from your PF account is "
     "being processed today. If this was not authorised by you, cancel it "
     "immediately at epfo-settlement.cc/stop and confirm your UAN and bank "
     "details."),
]


def load(version):
    model = joblib.load(MODELS / f"TFIDF_SVM_{version}.pkl")
    vectorizer = joblib.load(MODELS / f"tfidf_vectorizer_{version}.pkl")
    return model, vectorizer


def smish_proba(bundle, texts):
    model, vectorizer = bundle
    cleaned = [clean_pipeline(t) for t in texts]
    proba = model.predict_proba(vectorizer.transform(cleaned))
    return proba[:, list(model.classes_).index(1)]


def assert_fresh():
    """Refuse to score a 'fresh' scam that is actually in the training data."""
    train = pd.read_csv(TRAIN_AUG)
    corpus = set(train["cleaned_text"].fillna(""))
    corpus |= set(pd.read_csv(SYNTHETIC)["text"].apply(clean_pipeline))

    problems = []
    for name, text in FRESH_SCAMS:
        cleaned = clean_pipeline(text)
        if cleaned in corpus:
            problems.append(f"{name}: exact cleaned match in training data")
            continue
        # Also catch a near-copy: a training row sharing most of its tokens.
        tokens = set(cleaned.split())
        for row in corpus:
            other = set(row.split())
            if not other:
                continue
            overlap = len(tokens & other) / max(len(tokens), 1)
            if overlap > 0.8:
                problems.append(f"{name}: {overlap:.0%} token overlap with a training row")
                break

    if problems:
        print("FRESH-SCAM CHECK FAILED:")
        for problem in problems:
            print("  -", problem)
        raise SystemExit(2)
    print(f"fresh-scam check: all {len(FRESH_SCAMS)} absent from training data "
          "(no exact match, no >80% token overlap)")


def test_set_metrics(bundle, frame, cleaned):
    model, vectorizer = bundle
    predictions = model.predict(vectorizer.transform(cleaned))
    return {
        "accuracy": accuracy_score(frame.label, predictions),
        "precision": precision_score(frame.label, predictions, zero_division=0),
        "recall": recall_score(frame.label, predictions, zero_division=0),
        "f1": f1_score(frame.label, predictions, zero_division=0),
        "flagged": int(predictions.sum()),
    }


def verdict(score):
    return "SMISHING" if score >= THRESHOLD else "legitimate"


def main() -> int:
    assert_fresh()
    v3, v4 = load("v3"), load("v4")

    # --- 1. held-out test split ---------------------------------------------
    test = pd.read_csv(TEST)
    cleaned = (test["cleaned_text"].fillna("") if "cleaned_text" in test.columns
               else test["text"].apply(clean_pipeline))

    m3 = test_set_metrics(v3, test, cleaned)
    m4 = test_set_metrics(v4, test, cleaned)

    print(f"\n{'=' * 78}\nPHISHING CLASS ON test.csv ({len(test)} rows, "
          f"{int(test.label.sum())} phishing) - threshold {THRESHOLD}\n{'=' * 78}")
    print(f"{'metric':12} {'v3':>10} {'v4':>10} {'change':>10}")
    for key in ("precision", "recall", "f1", "accuracy"):
        delta = m4[key] - m3[key]
        print(f"{key:12} {m3[key]:10.4f} {m4[key]:10.4f} {delta:+10.4f}")

    # --- 2. the operator's messages -----------------------------------------
    print(f"\n{'=' * 78}\nNAMED MESSAGES (all should be legitimate)\n{'=' * 78}")
    texts = [t for _, t, _ in NAMED_MESSAGES]
    s3, s4 = smish_proba(v3, texts), smish_proba(v4, texts)
    fixed = broken = 0
    for (name, _, _), a, b in zip(NAMED_MESSAGES, s3, s4):
        was, now = verdict(a), verdict(b)
        mark = ""
        if was == "SMISHING" and now == "legitimate":
            mark, fixed = "  <- FIXED", fixed + 1
        elif was == "legitimate" and now == "SMISHING":
            mark, broken = "  <- REGRESSION", broken + 1
        print(f"  {name}")
        print(f"    v3 {a:.4f} {was:11}   v4 {b:.4f} {now:11}{mark}")

    # --- 3. fresh government-impersonation scams ----------------------------
    print(f"\n{'=' * 78}\nFRESH GOVERNMENT-IMPERSONATION SCAMS (all should be "
          f"SMISHING)\n{'=' * 78}")
    scam_texts = [t for _, t in FRESH_SCAMS]
    f3, f4 = smish_proba(v3, scam_texts), smish_proba(v4, scam_texts)
    flipped = []
    for (name, _), a, b in zip(FRESH_SCAMS, f3, f4):
        was, now = verdict(a), verdict(b)
        mark = ""
        if now == "legitimate":
            mark = "  <- MISSED BY v4"
            flipped.append(name)
        print(f"  {name}")
        print(f"    v3 {a:.4f} {was:11}   v4 {b:.4f} {now:11}{mark}")

    # --- the rule -----------------------------------------------------------
    recall_drop = m3["recall"] - m4["recall"]
    recall_ok = recall_drop <= RECALL_DROP_LIMIT
    scams_ok = not flipped

    print(f"\n{'=' * 78}\nHARD RULE\n{'=' * 78}")
    print(f"  phishing recall  v3 {m3['recall']:.4f} -> v4 {m4['recall']:.4f}  "
          f"(drop {recall_drop:+.4f}, limit {RECALL_DROP_LIMIT})   "
          f"{'OK' if recall_ok else 'VIOLATED'}")
    print(f"  fresh scams held {len(FRESH_SCAMS) - len(flipped)}/{len(FRESH_SCAMS)}"
          f"   {'OK' if scams_ok else 'VIOLATED: ' + ', '.join(flipped)}")
    print(f"  named false positives fixed: {fixed}   new regressions: {broken}")

    if recall_ok and scams_ok:
        print("\n  VERDICT: PASS - v4 is within the rule. "
              "Still not deployed; awaiting your decision.")
        return 0

    print("\n  VERDICT: STOP - do not ship v4.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
