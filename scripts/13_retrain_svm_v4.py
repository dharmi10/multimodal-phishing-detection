"""
Retrain layer 1 as v4, on the same recipe as v3 plus the synthetic rows.

Everything that decides the model is copied verbatim from
scripts/09_retrain_svm_v3.py and must stay that way, or the v3/v4 comparison
stops being a comparison of the DATA and becomes a comparison of two different
training setups:

    cleaning    src.preprocessing.clean_text.clean_pipeline, unchanged
    features    TfidfVectorizer(max_features=5000)
    classifier  SVC(C=10, kernel="rbf", probability=True, random_state=42)
    training    train_augmented.csv + every row of the custom dataset

The one difference is the contents of train_augmented.csv, which
scripts/merge_synthetic_v4.py has grown by the 480 synthetic rows.

Not copied: v3's out-of-fold loop. Those folds exist to produce leakage-free
layer 1 scores for the FUSION trainer, and fusion is explicitly out of scope
here - nothing in this run touches fusion_lr.pkl or layer1_oof_scores.csv. The
deployable artifact in v3 is fitted on everything, and so is this one.

Writes TFIDF_SVM_v4.pkl and tfidf_vectorizer_v4.pkl. The v3 artifacts are left
alone, and no code is pointed at v4 - src/pipeline/layer1_sms.py still loads
v3 after this runs, deliberately.

    python scripts/13_retrain_svm_v4.py
"""
import sys
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.preprocessing.clean_text import clean_pipeline  # noqa: E402

TRAIN_AUG = PROJECT_ROOT / "data" / "processed" / "train_augmented.csv"
CUSTOM = PROJECT_ROOT / "data" / "custom-dataset_4600.csv.xls"
MODELS = PROJECT_ROOT / "saved_models"

# Verbatim from 09_retrain_svm_v3.py.
SEED = 42
SVM_PARAMS = dict(C=10, kernel="rbf", probability=True, random_state=SEED)


def load_custom():
    """The custom dataset, filtered and ordered exactly as v3 loads it."""
    df = pd.read_csv(CUSTOM, encoding="latin-1")
    df = df.dropna(subset=["sender_id", "message_text", "label"]).reset_index(drop=True)
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df.label.isin(["legit", "phishing"])].reset_index(drop=True)
    df["y"] = (df.label == "phishing").astype(int)
    df["cleaned_text"] = df["message_text"].apply(clean_pipeline)
    return df


def fit_model(texts, labels):
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(texts)
    model = SVC(**SVM_PARAMS).fit(X, labels)
    return model, vectorizer


def main() -> int:
    base = pd.read_csv(TRAIN_AUG)
    base_text, base_y = base["cleaned_text"].fillna(""), base["label"]
    custom = load_custom()

    synthetic = int((base["source"] == "synthetic").sum())
    print(f"base train: {len(base)} rows ({synthetic} synthetic)   "
          f"custom: {len(custom)} ({custom.y.sum()} phishing / "
          f"{(1 - custom.y).sum()} legit)")

    print("\nfitting v4 on base + all custom rows...", flush=True)
    started = time.time()
    texts = pd.concat([base_text, custom.cleaned_text])
    labels = pd.concat([base_y, custom.y])
    model, vectorizer = fit_model(texts, labels)
    print(f"  done in {time.time() - started:.0f}s on {len(texts)} rows")

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS / "TFIDF_SVM_v4.pkl")
    joblib.dump(vectorizer, MODELS / "tfidf_vectorizer_v4.pkl")
    print(f"\nSaved: {MODELS / 'TFIDF_SVM_v4.pkl'}")
    print(f"       {MODELS / 'tfidf_vectorizer_v4.pkl'}")
    print("(v3 artifacts untouched; nothing is pointed at v4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
