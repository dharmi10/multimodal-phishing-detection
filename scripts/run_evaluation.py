"""
Measure the deployed pipeline end to end and write results/evaluation.json.

Everything the presentation charts plot comes from this file, and this file
only reports what was actually run. Nothing here is hand-entered: each number
is produced by calling the same code the API calls.

    python scripts/run_evaluation.py

Five measurements:

  A. layer 1 over the held-out test split (data/processed/test.csv, 3450
     messages) - confusion matrix and the usual four metrics.
  B. the multilingual change, before and after, over
     data/multilingual_samples.csv.

     "Before" is not a separate checkout. Each message is run through the real
     pipeline ONCE, which fixes layer 2's and layer 3's evidence, and the two
     verdicts are then fused from identical layer 2/3 results with only layer 1
     swapped: predict_sms (the old behaviour, untranslated) against
     predict_sms_multilingual (the new one). That isolates the change exactly
     and avoids re-fetching every URL a second time, which would have let live
     network variance leak into a comparison that is not about the network.

  C. the screenshot sender rule, before and after, over every image in
     data/test_images/. "Before" is the same function with the inline matcher
     disabled, so both columns come from one OCR pass per image.
  D. translation provider and latency - cold (network) against warm (disk
     cache), measured with perf_counter.
  E. the layer 1 model bake-off, read from results/ml_results.json, which is
     the output of scripts/06_train_ml_models.py.
"""
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.pipeline import extract as extraction  # noqa: E402
from src.pipeline import translate as translate_mod  # noqa: E402
from src.pipeline.fusion import fuse  # noqa: E402
from src.pipeline.layer1_sms import predict_sms  # noqa: E402
from src.pipeline.pipeline import analyze_sms  # noqa: E402
from src.stage4_image.decode import decode_image  # noqa: E402

OUT_PATH = PROJECT_ROOT / "results" / "evaluation.json"

SMISH_LABEL = 1


def metrics_from_counts(tp: int, fp: int, tn: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    total = tp + fp + tn + fn
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": total,
    }


def measure_layer1_testset() -> dict:
    """A. Layer 1 over the held-out test split."""
    frame = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv")
    frame = frame.dropna(subset=["text"])

    tp = fp = tn = fn = 0
    started = time.perf_counter()
    for text, truth in zip(frame["text"], frame["label"]):
        predicted = predict_sms(str(text))["label"]
        actual_smish = int(truth) == SMISH_LABEL
        predicted_smish = predicted == SMISH_LABEL
        if predicted_smish and actual_smish:
            tp += 1
        elif predicted_smish and not actual_smish:
            fp += 1
        elif not predicted_smish and actual_smish:
            fn += 1
        else:
            tn += 1
    elapsed = time.perf_counter() - started

    result = metrics_from_counts(tp, fp, tn, fn)
    result["seconds"] = elapsed
    result["ms_per_message"] = elapsed / len(frame) * 1000
    return result


def measure_multilingual() -> dict:
    """B. The translation change, before and after, on identical evidence."""
    frame = pd.read_csv(PROJECT_ROOT / "data" / "multilingual_samples.csv")
    rows = []

    for text, language, label in zip(frame["text"], frame["language"], frame["label"]):
        text = str(text)
        truth_phish = str(label).strip().lower() == "phishing"

        # One real run: layer 2 fetches its URLs, layer 3 looks up its sender.
        after = analyze_sms(text)
        layer2, layer3 = after["layer2_url"], after["layer3_sender"]

        # The old layer 1: the untranslated text, scored directly.
        before_layer1 = predict_sms(text)
        before_fusion = fuse(before_layer1, layer2, layer3)

        after_layer1 = after["layer1_sms"]

        rows.append({
            "language": str(language),
            "truth": "phishing" if truth_phish else "legitimate",
            "before_verdict": before_fusion["label"],
            "after_verdict": after["fusion"]["label"],
            "before_score": before_fusion["score"],
            "after_score": after["fusion"]["score"],
            "before_layer1_prob": before_layer1["smish_probability"],
            "after_layer1_prob": after_layer1["smish_probability"],
            "detected_language": after_layer1.get("detected_language"),
            "translation_used": after_layer1.get("translation_used"),
            "translation_provider": after_layer1.get("translation_provider"),
            "translated_text": after_layer1.get("translated_text"),
            "text": text,
        })

    def correct(row, column):
        verdict = (row[column] or "").upper()
        # The pipeline's own label vocabulary: anything that is not the
        # legitimate verdict is treated as a raised flag.
        flagged = verdict != "LEGITIMATE"
        return flagged == (row["truth"] == "phishing")

    summary = {}
    for language in sorted({r["language"] for r in rows}):
        subset = [r for r in rows if r["language"] == language]
        summary[language] = {
            "n": len(subset),
            "before_correct": sum(correct(r, "before_verdict") for r in subset),
            "after_correct": sum(correct(r, "after_verdict") for r in subset),
        }

    return {
        "rows": rows,
        "by_language": summary,
        "total": {
            "n": len(rows),
            "before_correct": sum(correct(r, "before_verdict") for r in rows),
            "after_correct": sum(correct(r, "after_verdict") for r in rows),
        },
    }


def measure_sender_from_images() -> dict:
    """C. The screenshot sender rule, before and after, on one OCR pass."""
    images = sorted((PROJECT_ROOT / "data" / "test_images").glob("*"))
    original = extraction._inline_prefixed_header
    rows = []

    try:
        for path in images:
            decoded = decode_image(path.read_bytes())
            lines = decoded.get("ocr_lines") or []

            extraction._inline_prefixed_header = lambda _line: None
            before = extraction.sender_candidates_from_lines(lines)

            extraction._inline_prefixed_header = original
            after = extraction.sender_candidates_from_lines(lines)

            rows.append({
                "image": path.name,
                "before": before[0]["sender_id"] if before else None,
                "after": after[0]["sender_id"] if after else None,
                "top_line": (lines[1] if len(lines) > 1 else (lines[0] if lines else "")),
            })
    finally:
        extraction._inline_prefixed_header = original

    return {
        "rows": rows,
        "n_images": len(rows),
        "before_found": sum(1 for r in rows if r["before"]),
        "after_found": sum(1 for r in rows if r["after"]),
        "recovered": [r["image"] for r in rows if not r["before"] and r["after"]],
        "changed_existing": [r["image"] for r in rows
                             if r["before"] and r["before"] != r["after"]],
    }


def measure_translation_latency() -> dict:
    """D. Cold (network) against warm (disk cache), per language."""
    frame = pd.read_csv(PROJECT_ROOT / "data" / "multilingual_samples.csv")
    rows = []

    for text, language in zip(frame["text"], frame["language"]):
        if str(language) == "english":
            continue
        text = str(text)
        body = translate_mod.strip_urls(text)
        script = translate_mod.detect_script(text)

        # Cold: cache bypassed entirely, so this is the real network path.
        started = time.perf_counter()
        cold = translate_mod.translate_to_english(body, script=script, use_cache=False)
        cold_ms = (time.perf_counter() - started) * 1000

        # Warm: the disk cache, which is what the server serves from.
        started = time.perf_counter()
        warm = translate_mod.translate_to_english(body, script=script, use_cache=True)
        warm_ms = (time.perf_counter() - started) * 1000

        rows.append({
            "language": str(language),
            "cold_ms": cold_ms,
            "warm_ms": warm_ms,
            "cold_ok": cold["ok"],
            "warm_ok": warm["ok"],
            "provider": cold["provider"],
            "warm_cached": warm["cached"],
        })

    providers = {}
    for row in rows:
        key = row["provider"] or "failed"
        providers[key] = providers.get(key, 0) + 1

    ok_rows = [r for r in rows if r["cold_ok"]]
    return {
        "rows": rows,
        "provider_counts": providers,
        "mean_cold_ms": sum(r["cold_ms"] for r in ok_rows) / len(ok_rows) if ok_rows else 0.0,
        "mean_warm_ms": sum(r["warm_ms"] for r in rows) / len(rows) if rows else 0.0,
    }


def probe_providers() -> dict:
    """
    D2. Each provider called directly, so the fallback chain is measured rather
    than asserted.

    translate_to_english stops at the first provider that answers, which means
    its provider_counts can only ever show the winner - it says nothing about
    whether the ones ahead of it were tried and refused. Calling all three
    independently on the same text is the only way to show why the order is
    what it is.
    """
    sample = "आपका खाता बंद कर दिया जाएगा, तुरंत KYC पूरा करें"
    script = translate_mod.detect_script(sample)
    seconds = translate_mod.timeout_seconds()

    attempts = [
        ("google", lambda: translate_mod._google(sample)),
        ("mymemory", lambda: translate_mod._mymemory(sample, script)),
        ("gtx", lambda: translate_mod._gtx(sample)),
    ]

    results = []
    for name, call in attempts:
        started = time.perf_counter()
        ok, payload = translate_mod._call_with_timeout(call, seconds)
        elapsed = (time.perf_counter() - started) * 1000

        english = detected = None
        if ok and payload:
            english, detected = payload

        results.append({
            "provider": name,
            "ok": bool(ok and english and str(english).strip()),
            "ms": elapsed,
            "english": english,
            "detected_code": detected,
        })

    return {"sample": sample, "results": results}


def measure_layer2_separation() -> dict:
    """
    F. Layer 2's score against ground truth, on the fusion training table.

    data/processed/fusion_features.csv is the only place in the project where a
    layer 2 score sits next to a label, which is what makes it the honest
    source here: these are real scores the URL model produced for real
    messages, not a fresh run invented for a chart. Rows whose message carried
    no URL have no l2_score and are dropped - layer 2 abstains there, and an
    abstention is not a score.
    """
    frame = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "fusion_features.csv")
    scored = frame.dropna(subset=["l2_score"])

    phish = scored.loc[scored["y"] == 1, "l2_score"].tolist()
    legit = scored.loc[scored["y"] == 0, "l2_score"].tolist()

    # ROC AUC the direct way: the probability that a random phishing URL
    # outscores a random legitimate one, ties counting a half. No sklearn
    # import needed and the definition stays visible.
    wins = ties = 0
    for p in phish:
        for l in legit:
            if p > l:
                wins += 1
            elif p == l:
                ties += 1
    pairs = len(phish) * len(legit)
    auc = (wins + 0.5 * ties) / pairs if pairs else 0.0

    # The best single cut-off on this data, swept over the observed scores.
    best = {"threshold": None, "accuracy": 0.0}
    for candidate in sorted(set(phish + legit)):
        tp = sum(1 for p in phish if p >= candidate)
        tn = sum(1 for l in legit if l < candidate)
        accuracy = (tp + tn) / (len(phish) + len(legit))
        if accuracy > best["accuracy"]:
            best = {"threshold": float(candidate), "accuracy": accuracy,
                    "tp": tp, "fn": len(phish) - tp,
                    "tn": tn, "fp": len(legit) - tn}

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    return {
        "phish_scores": phish,
        "legit_scores": legit,
        "n_phish": len(phish),
        "n_legit": len(legit),
        "mean_phish": mean(phish),
        "mean_legit": mean(legit),
        "auc": auc,
        "best_cut": best,
    }


# Real URLs, one per branch of predict_url_detail. The phishing-shaped ones are
# the links from data/multilingual_samples.csv and the test images; the live
# ones are the sites those messages impersonate or cite.
LAYER2_URLS = [
    "google.com",
    "https://www.mahadiscom.in/en/home/",
    "https://irctc.co.in/track/bme9fp",
    "bit.ly/3epWTBN",
    "meribank-kyc.co.in/verify",
    "sbi-kyc-verify.tk/login",
    "win-prize.ga/claim",
]


def measure_layer2_urls() -> dict:
    """
    G. Layer 2 on real URLs, with the branch each one took.

    predict_url_detail is called for the score that counts, and the two halves
    it blends are recomputed with the same functions it uses, so the stacked
    bars add up to the number the pipeline actually produced rather than to a
    reimplementation of it.
    """
    from urllib.parse import urlparse

    from src.pipeline import layer2_url

    # Going through layer2_url._stage2() rather than importing src.stage2_url
    # directly is not a detail: it is what applies the sklearn 1.8 -> 1.4 IDF
    # patch documented in layer2_url.py. Imported the other way the vectoriser
    # raises "idf vector is not fitted", and these would be scores from a
    # different code path than the pipeline's.
    layer2_url._stage2()
    stage2 = sys.modules["predict"]

    rows = []
    for url in LAYER2_URLS:
        started = time.perf_counter()
        detail = stage2.predict_url_detail(url)
        elapsed = (time.perf_counter() - started) * 1000

        check_url = url if url.startswith(("http://", "https://")) else "http://" + url
        domain = urlparse(check_url).netloc.replace("www.", "")

        lexical = red_flags = None
        branch = "blended (lexical + HTML red flags)"

        if domain in stage2.TRUSTED_DOMAINS:
            branch = "trusted domain, not fetched"
        elif detail["abstained"]:
            branch = "abstained, image handed to layer 4"
        else:
            lexical = stage2._get_text_lexical_score(url)
            resource = stage2.fetch_resource(url)
            if resource is None:
                branch = "unreachable, lexical half only"
            else:
                red_flags = stage2._red_flags_from_html(
                    stage2.analyze_html(resource["text"], url))

        rows.append({
            "url": url,
            "score": detail["phish_score"],
            "abstained": detail["abstained"],
            "content_type": detail["content_type"],
            "branch": branch,
            "lexical": lexical,
            "red_flags": red_flags,
            "lexical_contribution": 0.7 * lexical if lexical is not None else None,
            "red_flag_contribution": 0.3 * red_flags if red_flags is not None else None,
            "ms": elapsed,
        })

    return {"rows": rows, "weights": {"lexical": 0.7, "red_flags": 0.3}}


def read_bakeoff() -> dict:
    """E. The stored layer 1 model bake-off."""
    path = PROJECT_ROOT / "results" / "ml_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    out = {}

    print("A. layer 1 over the held-out test split ...")
    out["layer1_testset"] = measure_layer1_testset()
    a = out["layer1_testset"]
    print(f"   n={a['n']}  acc={a['accuracy']:.4f}  P={a['precision']:.4f} "
          f"R={a['recall']:.4f}  F1={a['f1']:.4f}")

    print("B. multilingual, before and after (live URL fetches, be patient) ...")
    out["multilingual"] = measure_multilingual()
    b = out["multilingual"]["total"]
    print(f"   n={b['n']}  before={b['before_correct']}  after={b['after_correct']}")

    print("C. screenshot sender rule, before and after ...")
    out["sender_images"] = measure_sender_from_images()
    c = out["sender_images"]
    print(f"   images={c['n_images']}  before={c['before_found']}  after={c['after_found']}")

    print("D. translation latency, cold against warm ...")
    out["translation"] = measure_translation_latency()
    d = out["translation"]
    print(f"   cold~{d['mean_cold_ms']:.0f}ms  warm~{d['mean_warm_ms']:.1f}ms  "
          f"providers={d['provider_counts']}")

    print("D2. each provider probed directly ...")
    out["provider_probe"] = probe_providers()
    for row in out["provider_probe"]["results"]:
        state = "ok" if row["ok"] else "FAILED"
        print(f"   {row['provider']:10} {state:7} {row['ms']:7.0f}ms "
              f"detected={row['detected_code']}")

    print("F. layer 2 score against ground truth ...")
    out["layer2_separation"] = measure_layer2_separation()
    f = out["layer2_separation"]
    print(f"   n={f['n_phish'] + f['n_legit']}  AUC={f['auc']:.4f}  "
          f"mean phish={f['mean_phish']:.3f} vs legit={f['mean_legit']:.3f}")

    print("G. layer 2 on real URLs, live (be patient) ...")
    out["layer2_urls"] = measure_layer2_urls()
    for row in out["layer2_urls"]["rows"]:
        score = "abstained" if row["score"] is None else f"{row['score']:.3f}"
        print(f"   {row['url'][:38]:40} {score:>9}  {row['branch']}")

    print("E. layer 1 bake-off (stored) ...")
    out["bakeoff"] = read_bakeoff()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
