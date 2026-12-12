"""
Layer 1 — SMS text classification.

Wraps the trained TF-IDF + SVM (v3) artifacts. Nothing is retrained here;
this only loads the saved model and scores one message.

v3 adds transactional SMS to the legitimate class (see scripts/09_retrain_svm_v3.py).
The fusion layer is calibrated against v3 scores, so these must stay in step:
pointing this back at v2 without retraining fusion would mis-weight layer 1.

Two numbers come out and they mean different things:
  smish_probability -> P(class = smish). Directional, 0..1, this is the one
                       the fusion layer should consume.
  confidence        -> confidence in whichever class was predicted (>= 0.5),
                       matching what app.py already shows the user.
"""
import sys
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np

from .translate import REASON_TRANSLATION_FAILED, translate_for_scoring

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "saved_models"

sys.path.append(str(PROJECT_ROOT / "src" / "preprocessing"))
from clean_text import clean_pipeline

SMISH_LABEL = 1


@lru_cache(maxsize=1)
def load_artifacts():
    model = joblib.load(MODELS_DIR / "TFIDF_SVM_v3.pkl")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer_v3.pkl")
    return model, vectorizer


def predict_sms(text: str) -> dict:
    """Score one SMS body with the layer 1 model."""
    model, vectorizer = load_artifacts()

    cleaned = clean_pipeline(text)

    # A message that was nothing but a URL / digits cleans down to nothing.
    # The text model has no signal to offer, so say so rather than guess —
    # layer 2 still has the URL to work with.
    if not cleaned.strip():
        return {
            "label": None,
            "prediction": "unknown",
            "smish_probability": None,
            "confidence": None,
            "decision_score": None,
            "cleaned_text": "",
            "note": "message was empty after cleaning; no text signal available",
        }

    vec = vectorizer.transform([cleaned])
    pred = int(model.predict(vec)[0])

    proba = model.predict_proba(vec)[0]
    smish_index = list(model.classes_).index(SMISH_LABEL)
    smish_probability = float(proba[smish_index])

    # Same confidence formula app.py uses, kept for continuity with the demo.
    decision_score = float(model.decision_function(vec)[0])
    confidence = float(1 / (1 + np.exp(-abs(decision_score))))

    return {
        "label": pred,
        "prediction": "smish" if pred == SMISH_LABEL else "legitimate",
        "smish_probability": smish_probability,
        "confidence": confidence,
        "decision_score": decision_score,
        "cleaned_text": cleaned,
        "note": None,
    }


def predict_sms_multilingual(text: str) -> dict:
    """
    Score one SMS body in any supported language.

    English (and anything else in Latin script, romanized Hinglish included)
    goes straight to predict_sms, unchanged and with no network call. A message
    in any other script - every scheduled language of India is covered, see
    translate.SCRIPT_RANGES - is translated to English first and the ENGLISH
    text is what the SVM scores. The model and the vectoriser are untouched:
    this is a translate-then-score wrapper, not a second classifier, which is
    why a new language costs no training data and no retrain.

    Every result carries the five language fields on top of predict_sms's own
    keys, so a caller never has to ask whether translation happened:

        detected_language, original_text, translated_text,
        translation_used, translation_provider

    A FAILED translation abstains. It returns the same no-signal shape
    predict_sms uses for text that cleaned down to nothing - label None,
    smish_probability None - with "translation_failed" in the note. That is the
    one rule in here worth stating twice: the untranslated text must never be
    scored as a fallback. Every non-Latin character is stripped by
    clean_pipeline, so the message would reach the SVM as a handful of stray
    Latin fragments, come back looking like calm ordinary text, and a dropped
    network request would have become a false negative. Abstaining hands the
    call to the fusion layer's presence-flag and mean-imputation logic, which
    already exists for exactly this case and is not modified.
    """
    translation = translate_for_scoring(text)

    fields = {
        "detected_language": translation["detected_language"],
        "original_text": translation["original_text"],
        "translated_text": translation["translated_text"],
        "translation_used": translation["translation_used"],
        "translation_provider": translation["translation_provider"],
    }

    if not translation["ok"]:
        return {
            "label": None,
            "prediction": "unknown",
            "smish_probability": None,
            "confidence": None,
            "decision_score": None,
            "cleaned_text": "",
            "note": (
                f"{REASON_TRANSLATION_FAILED}: the message is in "
                f"{translation['detected_language']} and no translator could be "
                "reached, so layer 1 has no text signal to offer"
            ),
            **fields,
        }

    result = predict_sms(translation["scoring_text"])
    result.update(fields)
    return result
