"""
Fold data/raw/synthetic_v4.csv into the TRAINING split only.

Target is data/processed/train_augmented.csv, not train.csv, because
train_augmented.csv is what scripts/09_retrain_svm_v3.py actually reads as its
base - adding the rows anywhere else would leave them out of the model.

data/processed/test.csv is not opened for writing here and must never be: the
whole point of the v3/v4 comparison is that both models are measured on the
same untouched held-out split.

The new rows arrive with the same four columns the file already has - label,
text, source, cleaned_text - with cleaned_text produced by the same
clean_pipeline the rest of the corpus went through. `category` is dropped at
this point; it exists in the raw file for auditing the generator, and the
trainer has no use for it.

Deduplication is on cleaned_text against the existing rows. The generator
already did this check, so a non-zero count here means the two files drifted
apart and is worth looking at rather than ignoring.

    python scripts/merge_synthetic_v4.py

Re-running is safe: rows already present are skipped, so a second run adds
nothing.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.preprocessing.clean_text import clean_pipeline  # noqa: E402

SYNTHETIC = PROJECT_ROOT / "data" / "raw" / "synthetic_v4.csv"
TRAIN_AUG = PROJECT_ROOT / "data" / "processed" / "train_augmented.csv"
TEST = PROJECT_ROOT / "data" / "processed" / "test.csv"


def main() -> int:
    train = pd.read_csv(TRAIN_AUG)
    synthetic = pd.read_csv(SYNTHETIC)

    before = len(train)
    already_synthetic = int((train["source"] == "synthetic").sum())
    print(f"train_augmented.csv : {before} rows "
          f"({already_synthetic} already from a previous merge)")
    print(f"synthetic_v4.csv    : {len(synthetic)} rows")

    synthetic = synthetic.copy()
    synthetic["cleaned_text"] = synthetic["text"].apply(clean_pipeline)

    # Guard: a row that cleans to nothing carries no signal and would only
    # teach the model about the empty string.
    empty = int((synthetic["cleaned_text"].str.strip() == "").sum())
    if empty:
        print(f"  dropping {empty} rows that clean to an empty string")
        synthetic = synthetic[synthetic["cleaned_text"].str.strip() != ""]

    existing = set(train["cleaned_text"].fillna(""))
    mask = ~synthetic["cleaned_text"].isin(existing)
    dropped = int((~mask).sum())
    synthetic = synthetic[mask]
    print(f"  dropped {dropped} rows already present in train_augmented.csv")

    # Also refuse anything that collides with the held-out split, which would
    # be leakage straight into the number the comparison reports.
    test = pd.read_csv(TEST)
    test_clean = set(
        test["cleaned_text"].fillna("") if "cleaned_text" in test.columns
        else test["text"].fillna("").apply(clean_pipeline))
    leak = synthetic["cleaned_text"].isin(test_clean)
    if int(leak.sum()):
        print(f"  dropped {int(leak.sum())} rows colliding with test.csv (leakage)")
        synthetic = synthetic[~leak]

    additions = synthetic[["label", "text", "source", "cleaned_text"]]
    merged = pd.concat([train, additions], ignore_index=True)
    merged.to_csv(TRAIN_AUG, index=False)

    print(f"\ntrain_augmented.csv : {before} -> {len(merged)} rows "
          f"(+{len(merged) - before})")
    print("  label balance:", merged["label"].value_counts().to_dict())
    print("  by source   :", merged["source"].value_counts().to_dict())
    print(f"\ntest.csv untouched: {len(test)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
