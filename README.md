# Smishing Detection

A four-layer system for catching SMS phishing ("smishing") attacks — text, links, sender identity, and images — fused into a single verdict that shows exactly how it was reached.

**[Try it live →](https://multimodal-phishing-detection.vercel.app)**

| | |
|---|---|
| Web app | https://multimodal-phishing-detection.vercel.app |
| API | https://smishing-check-api.onrender.com |
| Health check | https://smishing-check-api.onrender.com/api/health |

The frontend is on Vercel (a static build of `web/`) and the API on Render (Docker, from the root `Dockerfile`). The API runs on Render's free tier, so it **spins down after about 15 minutes of inactivity** and the first request after that can take ~50 seconds to wake. Layer 2 also fetches every link live, so a check on a cold instance is slow rather than broken. The three example messages are precomputed and answer instantly either way.

---

## What it does

A message rarely attacks on just one front: it has wording designed to create urgency, a link designed to steal credentials, a sender header designed to look like a bank, and sometimes a screenshot instead of plain text to dodge text filters altogether. This project scores each of those independently and then combines them, rather than training one model to do everything at once:

- **Layer 1 — text model.** A TF-IDF + SVM classifier scores the message body for phishing wording.
- **Layer 2 — URL model.** Every link in the message is scored on its lexical shape *and* a live fetch of the page it points to, then the worst one wins.
- **Layer 3 — sender reputation.** The sender header is checked against a 23,000+ entry registry and, if unregistered, checked for impersonation of a protected brand (`YES8NK` vs. `YESBNK`) or a structurally impossible shape (a 10-digit number as a sender ID).
- **Layer 4 — image decoder.** Screenshots and QR codes are decoded; whatever they contain — text, a link, a sender header sitting at the top of the screenshot — is routed back into layers 1–3 rather than scored on its own.
- **Fusion.** A logistic regression combines the three *scores* (layer 4 contributes no score of its own) into one verdict, and reports the exact arithmetic behind it: which layer moved the decision, by how much, and what the score would have been without it.
- **Plain explanation.** The verdict is then reworded for the person who got the message: what this is, why, what the message is asking for in its own words, and what to do about it. It decides nothing — it reads the finished result and rewrites it. See [How a verdict is explained](#how-a-verdict-is-explained).

Three things sit on top of that and are the reason the system is usable by the people smishing actually targets:

- **Any language.** A message in any of the 22 scheduled languages of India is translated to English and the English is scored. Nothing is retrained per language — layer 1 is never told which language a message was in — so a language costs a Unicode block and a label, not a dataset. Romanized text (Hinglish and its equivalents) is Latin script and is scored directly.
- **A cross-verify warning on safe messages.** A message can be judged legitimate and still be rushing you, threatening your account or asking for a payment. The verdict stands, and the reader is told to confirm through the company's own app or a number they already had. No check is perfect, and the cost of confirming is a phone call.
- **Audio.** The whole plain explanation is translated into the reader's language and read aloud, for someone who cannot read the message or the warning about it. 13 languages have a voice; the rest are shown translated, and several are read by a voice for their script (a Hindi voice reads Maithili) with the approximation stated.

A layer that has nothing to say — no link, an unregistered sender, text that cleans down to nothing — reports that explicitly. "No signal" is never treated as "safe."

---

## Architecture

```mermaid
flowchart TD
    MSG["Incoming message<br/>text + sender + attached images"] --> S0["Stage 0 — extract<br/>splits sender_id / urls / body text"]

    S0 --> L4A["Layer 4 — image decoder, 1st pass<br/>QR decode + OCR"]
    S0 --> URLS["URLs found in the body"]

    L4A -->|QR + OCR links| L2["Layer 2 — URL model<br/>lexical features 70% + live HTML fetch 30%"]
    URLS --> L2

    L2 -->|a fetched link served an image| L4B["Layer 4 — 2nd pass<br/>decode that image too"]
    L4B -->|new QR/OCR links| L2

    S0 -->|body text| L1["Layer 1 — text model<br/>TF-IDF + SVM"]
    L4A -->|OCR text| L1

    S0 -->|sender ID| L3["Layer 3 — sender reputation<br/>registry + impersonation rules"]
    L4A -.->|"header read off the image,<br/>only if no sender given"| L3

    L1 --> FUSION["Fusion — logistic regression<br/>+ sender rule overrides"]
    L2 --> FUSION
    L3 --> FUSION

    FUSION --> VERDICT["Verdict<br/>score · confidence · log-odds breakdown"]
    VERDICT --> PLAIN["Plain explanation<br/>why · red flags · what to do<br/>translated + spoken on request"]

    classDef layer1 fill:#1d3a5f,stroke:#4d8dff,color:#fff
    classDef layer2 fill:#5c3517,stroke:#ff9a4d,color:#fff
    classDef layer3 fill:#17433d,stroke:#3ecfb0,color:#fff
    classDef layer4 fill:#3a235c,stroke:#b98dff,color:#fff
    classDef fusion fill:#2e1f49,stroke:#8a63d2,color:#fff
    classDef verdict fill:#123a22,stroke:#3ecf7a,color:#fff
    classDef plain fill:#0e2f3a,stroke:#4dc3ff,color:#fff

    class L1 layer1
    class L2 layer2
    class L3 layer3
    class L4A,L4B layer4
    class FUSION fusion
    class VERDICT verdict
    class PLAIN plain
```

Layer 4 is drawn separately from layers 1–3 on purpose: it never casts its own vote. It is a **decoder**, and everything it finds is handed to the layer that already knows how to score that kind of evidence — a QR payload is just another URL, OCR text is just another body of text, a header sitting at the top of a screenshot is just another sender ID (read only when nothing stronger — carrier metadata, a header typed in the body — is available).

### Layer 3 — how a sender is classified

Registered senders win outright before anything else is checked, because 39.8% of registered headers sit within one edit of another registered header — checking impersonation first would flag real senders against their own neighbours:

```mermaid
flowchart TD
    H["Normalise header<br/>strip operator prefix + type suffix"] --> R{"On the register?"}
    R -->|yes| REG["REGISTERED<br/>sender_phish_score = 0.0"]
    R -->|no| INV{"9+ digit,<br/>all-numeric shape?"}
    INV -->|yes| INVALID["INVALID_HEADER<br/>rule — overrides the verdict label"]
    INV -->|no| IMP{"Within 1 edit of a<br/>protected brand header?"}
    IMP -->|"digit-for-letter sub,<br/>or transposition"| HIGH["IMPERSONATION_HIGH<br/>rule — overrides the verdict label"]
    IMP -->|"ordinary letter sub,<br/>insertion or deletion"| MED["IMPERSONATION_MEDIUM<br/>reported, does not override"]
    IMP -->|no match| UNK["UNKNOWN<br/>sender_phish_score = None"]

    style REG fill:#123a22,stroke:#3ecf7a,color:#fff
    style INVALID fill:#4a1420,stroke:#ff5d7a,color:#fff
    style HIGH fill:#4a1420,stroke:#ff5d7a,color:#fff
    style MED fill:#4a3a14,stroke:#ffb84d,color:#fff
    style UNK fill:#222733,stroke:#8b93a3,color:#fff
```

### Fusion — how the displayed label is chosen

The model's score is never hidden, even when a sender rule overrides what's *displayed*: `label_reason` always says which happened, and `model_label` still carries what the model said on its own.

```mermaid
flowchart TD
    SCORE["Fusion model score<br/>(logistic regression over l1 / l2 / l3)"] --> N{"How many layers<br/>contributed?"}
    N -->|0| INSUFF["INSUFFICIENT EVIDENCE<br/>score is just the model's prior"]
    N -->|"1, within 0.05 of the threshold"| UNCERTAIN["UNCERTAIN<br/>too close to call on one signal"]
    N -->|"2–3, or 1 and not near threshold"| MODELLABEL["model_label = PHISHING / LEGITIMATE"]

    INSUFF --> CHECK{"Layer 3 rule fired?"}
    UNCERTAIN --> CHECK
    MODELLABEL --> CHECK

    CHECK -->|HIGH-tier impersonation| F1["label = PHISHING - SENDER IMPERSONATION"]
    CHECK -->|invalid header shape| F2["label = PHISHING - INVALID SENDER"]
    CHECK -->|no rule fired| F3["label = model_label, unchanged"]

    style F1 fill:#4a1420,stroke:#ff5d7a,color:#fff
    style F2 fill:#4a1420,stroke:#ff5d7a,color:#fff
    style F3 fill:#123a22,stroke:#3ecf7a,color:#fff
```

### How a verdict is explained

The fusion layer is a logistic regression, which means its decision is a plain sum in log-odds space: `logit = intercept + Σ(coefficient × feature value)`. The pipeline exploits that to decompose every score exactly — not approximately — into a baseline (what the model says when no layer has anything to measure) plus one term per layer. The chart below is a worked example with clean, illustrative numbers — not a real inference — showing how a baseline of 0.45 moves to a final score of 0.89 as each layer's evidence is added in:

![Fusion log-odds waterfall, worked example](docs/charts/fusion_waterfall_example.png)

A real explanation also reports what the score *would have been* with each layer removed, which is how "decisive" is defined: removing a decisive layer flips the verdict across the threshold.

That account is complete and it is written for someone auditing the model. Someone who has just been handed a message asking for their KYC details needs a different thing, so `src/pipeline/advice.py` produces a second explanation beside it — and **decides nothing**: it reads the finished result and rewords it, so deleting the file would leave every verdict identical.

| | the technical explanation | the plain explanation |
|---|---|---|
| answers | how was this score computed | what is this, and what do I do |
| wording | `l1_score 0.993 × +2.41 = +1.84 log-odds` | "The way this message is written closely matches known scam messages." |
| ordering | by how far each layer moved the log-odds | the same ordering, so the two never disagree about what mattered |
| also carries | the rules checked beside the model | what the message *asks for*, quoted; what to do; a cross-verify warning |

**Red flags** are the second half of it. A scam has to do a handful of things to work — put a clock on it, threaten an account, ask for a secret, ask for money, promise a prize — and those are visible in the words whatever the model scored. They are found by phrase match against the *English* text (the translation, for a message that arrived in another language), reported with the words that matched, and presented as **things the message says, not evidence**: a real bank writes some of them too. That is also exactly why they are not fed into the model.

Their one decision-shaped use is the inverse: when the verdict is **legitimate** and red flags are present, the reader is told to cross-verify. That costs a phone call when the message was genuine and saves the whole loss when it was the one the model got wrong.

---

## Try it

### Web app

```
┌─────────────────────────────┐   ┌─────────────────────────────┐
│ web/ — React + Vite + Tailwind│   │ api/ — FastAPI               │
│ one page: paste a message,   │──▶│ wraps analyze_message();     │
│ attach images, see the      │   │ adds no detection logic       │
│ verdict and its explanation  │   │ of its own                    │
└─────────────────────────────┘   └─────────────────────────────┘
```

| Input | Results |
|---|---|
| ![Input form](prototype_screenshot_1_input.jpg) | ![Results view](prototype_screenshot_2_results.jpg) |

```bash
# backend — from the project root, with the venv active
uvicorn api.main:app --reload --port 8000

# frontend — in a second terminal
cd web
npm install
npm run dev
```

Three endpoints:

| | |
|---|---|
| `POST /api/analyze` | multipart `text`, `sender`, `images` → the pipeline's own result dict, including `plain` |
| `GET /api/languages` | the languages the explanation can be shown and spoken in, and which of them have a voice |
| `POST /api/speak` | `narration` (from `plain.narration`) + `language` → that explanation translated, with the MP3 base64 in `audio` |

`/api/speak` takes the narration back from the client rather than re-deriving it, which keeps it stateless and keeps pressing play from re-running the pipeline — layer 2 fetches every link live, and playing audio is not a reason to request someone's phishing link a second time.

### Command line

```bash
python run_pipeline.py "VM-HDFCBK: Your account is suspended. Verify at http://hdfc-secure.tk/login"
python run_pipeline.py --sender VM-HDFCBK "Your account is suspended."
python run_pipeline.py --image screenshot.png "Check this"      # repeatable, image-only OK
python run_pipeline.py --demo                                   # built-in sample messages
python run_pipeline.py --json "..."                              # raw result dict
```

### Setup

```bash
python -m venv venv
venv/Scripts/activate            # Windows;  source venv/bin/activate on Unix
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

Layer 4 also needs the Tesseract OCR binary on the machine (not a pip package — see `requirements.txt` for the note on pointing at it via `TESSERACT_CMD`). Without it, layer 4 degrades gracefully: text-only messages are scored exactly as if it weren't there.

> Layer 2 makes a real HTTP request per URL (5s timeout), so a message containing links takes a few seconds to analyse.

---

## Results

Model selection and the effect of combining layers over scoring on text alone:

| | |
|---|---|
| ![Layer 1 bake-off](docs/charts/chart1_layer1_bakeoff_f1.png) | ![Layer 1 version history](docs/charts/chart2_layer1_version_history.png) |
| ![Layers vs fusion](docs/charts/chart3_layers_vs_fusion.png) | ![Fusion confusion matrix](docs/charts/chart4_fusion_confusion_matrix.png) |

![Dataset composition](docs/charts/chart5_dataset_composition.png)

---

## Project layout

```
├── app.py                      Streamlit demo (full pipeline, single-file UI)
├── run_pipeline.py             CLI entry point
├── api/                        FastAPI wrapper around the pipeline — adds no logic of its own
├── web/                        React + Vite + Tailwind frontend
├── requirements.txt
├── scripts/                    numbered steps that build every trained artifact
│   └── utils/                   dataset download + verification helpers
├── src/
│   ├── preprocessing/
│   │   └── clean_text.py       clean_pipeline() — used at BOTH train and inference time
│   ├── pipeline/                the four runtime layers + fusion (see Architecture above)
│   │   ├── extract.py             stage 0: sender / URL / text extraction
│   │   ├── layer1_sms.py          wraps the trained text model
│   │   ├── layer2_url.py          wraps the trained URL model
│   │   ├── layer3_sender.py       registry lookup + impersonation rules
│   │   ├── layer4_image.py        QR decode + OCR, with on-disk caching
│   │   ├── fusion.py              combines the three scores, builds the explanation
│   │   ├── translate.py           script detection + translate-to-English ahead of layer 1
│   │   ├── advice.py              the verdict in plain words, red flags, what to do
│   │   ├── speech.py              translates that explanation back out and speaks it
│   │   └── pipeline.py            wires all of the above into analyze_message()
│   ├── stage2_url/              URL model code (features.py + predict.py)
│   └── stage4_image/            image decoding code (decode.py + predict.py)
├── data/
│   ├── raw/                     source datasets
│   ├── processed/                merged, cleaned, split, feature tables
│   ├── features/                 .npy feature matrices, Word2Vec model
│   └── sender_registry_all.csv   23k+ row sender header registry
├── saved_models/                all trained artifacts
├── results/                     ml_results.json
└── notebooks/eda.ipynb
```

Only library code lives under `src/`. Anything that runs once to produce an artifact is a numbered script in `scripts/`.

---

## Rebuilding the models from source

The scripts in `scripts/` are numbered in dependency order, with one exception: **step 12 runs first**. It trains the layer 2 URL model, which step 10 needs in order to score the dataset's URLs.

| # | Script | Produces |
|---|---|---|
| 01 | `01_merge_datasets.py` | `data/processed/combined_raw.csv` |
| 02 | `02_clean_dataset.py` | `data/processed/combined_cleaned.csv` |
| 03 | `03_train_test_split.py` | `train.csv`, `test.csv` (stratified 80/20) |
| 04 | `04_build_tfidf_features.py` | TF-IDF + SVD features, `tfidf_vectorizer.pkl` |
| 05 | `05_build_word2vec_features.py` | Word2Vec model + features |
| 06 | `06_train_ml_models.py` | LR/NB/SVM/RF/XGB on both feature sets |
| 07 | `07_augment_data.py` | adds transactional SMS to the legitimate class |
| 08 | `08_retrain_svm_v2.py` | `TFIDF_SVM_v2.pkl` |
| 09 | `09_retrain_svm_v3.py` | `TFIDF_SVM_v3.pkl` **(deployed layer 1)** + out-of-fold scores |
| 10 | `10_build_fusion_features.py` | `fusion_features.csv` (+ URL score cache) |
| 11 | `11_train_fusion.py` | `fusion_lr.pkl` **(deployed fusion layer)** |
| 12 | `12_train_stage2_url.py` | `stage2_url_model.pkl` + feature transformer **(deployed layer 2)** — run before step 10 |

Steps 04–06 are the model bake-off that selected SVM over the alternatives; the deployed text model comes from step 09. Step 12 is kept for provenance — the deployed layer 2 artifacts were fitted under a different scikit-learn version, so re-running it will not reproduce them byte-for-byte, and it overwrites the deployed model.

`scripts/svd_variance_check.py`, `scripts/make_results_charts.py` and `scripts/make_fusion_waterfall.py` are diagnostics and documentation generators, not pipeline steps — the last one produces the log-odds chart embedded above. The rest of the diagrams in this README are Mermaid, rendered directly by GitHub.

### Why layer 2's scores are cached

Step 10 hits every URL in the training dataset over the network, and that fetch is **not reproducible** — a phishing site that was live during collection is usually dead months later, and a dead fetch scores differently from a live one. Scores are cached per URL in `data/processed/l2_url_scores.csv`; pass `--refresh-l2` to re-fetch anyway.

---

## Design decisions worth knowing

A few choices in the fusion layer deliberately cost headline accuracy in exchange for not learning artifacts of how the training data was collected:

- **Whether a message *has* a link is not a fusion feature.** In the training data every phishing row carries a URL and no legitimate link-free row is phishing — so "has a link" becomes a perfect, meaningless rule the model would otherwise latch onto. Real smishing uses callback numbers and reply-bait with no link just as often, and real bank SMS carry links constantly.
- **The sender registry is trained out-of-fold.** It's rebuilt from each fold's training rows, so held-out rows get an honest "unknown" whenever their sender wasn't seen — which is the normal case at inference time, since the majority of real senders aren't in the registry.
- **Impersonation and invalid-sender detection are rules sitting beside the model, not features inside it.** A phishing sender ID is single-use almost by definition, so the training data contains essentially zero repeated phishing senders to learn a coefficient from. Each rule can override the displayed label; neither touches the model's own score, which stays visible alongside the override.
- **Layer 4 (images) never gets its own fusion coefficient.** The training data has no images in it, so a column for "is this an image-only message" would be fit against an all-zero feature and mean nothing. Instead, whatever layer 4 extracts is scored through layers 1–3 exactly as if it had arrived as plain text or a plain link.
