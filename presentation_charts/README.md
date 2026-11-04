# Results & Analysis charts

Eight figures for the Results & Analysis slide. Each one carries its own one-line
finding under the title, so a slide needs no caption of its own.

Every number plotted here was measured, not typed in. The chain is:

```
python scripts/run_evaluation.py             # runs the pipeline, writes results/evaluation.json
python scripts/make_presentation_charts.py   # reads that JSON, writes these PNGs
```

`make_presentation_charts.py` reads nothing but `results/evaluation.json`, so
re-running the two commands regenerates the whole set from measurement.

Measured 2026-11-04 against the code at commit `90350fd` (the version live on
Render).

| # | File | What it shows | Headline numbers |
|---|------|---------------|------------------|
| 1 | `01_layer1_confusion_matrix.png` | Layer 1 on the held-out test split | n=3,450 · 0 false positives · 12 false negatives · accuracy 0.9965 · precision 1.0000 · recall 0.9788 · F1 0.9893 |
| 2 | `02_layer1_model_bakeoff.png` | Five classifiers × two representations | SVM leads both: TF-IDF 0.992, Word2Vec 0.997 |
| 3 | `03_multilingual_accuracy_by_language.png` | End-to-end verdicts per language, before/after translation | 9/15 → 12/15 correct; English unchanged at 3/3 |
| 4 | `04_multilingual_score_shift.png` | Per-message fused score, before → after | 3 phishing crossed 0.50 upward; 2 legitimate also crossed; 1 Hindi scam still below |
| 5 | `05_sender_recovery_screenshots.png` | Sender ID read off screenshots, before/after the inline-header fix | 1/10 → 4/10 images; 0 false senders introduced |
| 6 | `06_translation_latency.png` | Translation cost and the provider fallback chain | cold ~1,990 ms vs warm ~0.04 ms; google refused (HTTP 429), mymemory 1,523 ms, gtx 191 ms |
| 7 | `07_layer2_score_separation.png` | Layer 2 (URL model) score against ground truth | n=177 (80 phishing, 97 legitimate) · AUC 0.964 · mean 0.659 vs 0.350 · best cut 0.52 → 77/80 caught, 11 false alarms |
| 8 | `08_layer2_url_branches.png` | Layer 2 on 7 real URLs and the branch each took | trusted → 0.000 unfetched; blended → bit.ly 0.834; 4 unreachable → lexical half only |

## How "before" was measured

Neither before/after comparison uses an old checkout.

- **Charts 3 and 4.** Each message runs through the real pipeline once, which
  fixes layer 2's and layer 3's evidence. The two verdicts are then fused from
  *identical* layer 2/3 results with only layer 1 swapped — `predict_sms` (the
  old untranslated behaviour) against `predict_sms_multilingual`. That isolates
  the change and keeps live network variance out of a comparison that is not
  about the network.
- **Chart 5.** One OCR pass per image, then `sender_candidates_from_lines` is
  called twice — once with the inline matcher disabled, once with it active.

## Where the layer 2 numbers come from

- **Chart 7** uses `data/processed/fusion_features.csv`, the only table in the
  project where a layer 2 score sits next to a label. Rows whose message
  carried no URL have no score and are dropped — layer 2 abstains there, and an
  abstention is not a score. The AUC is computed directly from its definition
  (the chance a random phishing URL outscores a random legitimate one, ties
  counting a half), not estimated.
- **Chart 8** calls `predict_url_detail` live, through `layer2_url._stage2()`
  so the sklearn 1.8 → 1.4 IDF patch is applied; importing `src.stage2_url`
  directly raises `NotFittedError` and would have produced scores from a
  different code path than the pipeline's.

## Read these caveats before presenting

- **The multilingual set is small and hand-built.** 15 messages
  (`data/multilingual_samples.csv`), 3–4 per language. It demonstrates the
  behaviour; it is not a benchmark, and n is printed on chart 3 for that reason.
- **Chart 3 counts any non-`LEGITIMATE` verdict as a raised flag.** The pipeline
  also has `UNCERTAIN` and `INSUFFICIENT EVIDENCE` labels, and both are scored
  here as "flagged". Two legitimate messages were already counted wrong before
  the change for that reason.
- **The change has a real cost, and chart 4 shows it.** Two legitimate
  Marathi/Gujarati delivery notices ("Your order will be delivered tomorrow")
  rose above the threshold once translated. One Hindi electricity-disconnection
  scam still scores 0.18 and reads as legitimate — the translation is accurate,
  the English text model simply does not find it alarming.
- **Chart 2 is an older bake-off**, the output of
  `scripts/06_train_ml_models.py`. The deployed model is a later retrain
  (`saved_models/TFIDF_SVM_v3.pkl`); its actual measured performance is chart 1,
  not chart 2.
- **Latency is from a developer machine**, not from Render. The provider mix
  differs there — see the note in `src/pipeline/translate.py`.
- **Chart 7's URLs are the ones the fusion set happened to contain**, so its
  AUC describes layer 2 on that sample, not on the open web. The "best cut" is
  swept on the same data it is scored against, which flatters it; layer 2 does
  not use a threshold in production anyway — fusion consumes its raw score.
- **Chart 8 is a live snapshot and will drift.** Four of those links are dead
  domains, and which ones resolve changes over time; re-running
  `run_evaluation.py` can move a URL between branches. The point it makes is
  structural, not a fixed result: when a phishing domain is already offline,
  layer 2 sees only the lexical half, three of these score under 0.50, and the
  fused verdict is what still catches them.
