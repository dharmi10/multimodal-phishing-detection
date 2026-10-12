# Smishing Detection System - End-to-End Summary

## Overview
This is a multi-layered SMS phishing ("smishing") detection system that analyzes incoming messages through 4 detection layers plus a fusion layer that combines their outputs into a final verdict.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INCOMING MESSAGE                          │
│  • Text body                                                 │
│  • Sender ID (from carrier metadata or parsed from body)    │
│  • Attached images (optional)                               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                     STAGE 0: EXTRACTION                      │
│  Splits the message into components:                        │
│  • sender_id  → "VM-HDFCBK"                                 │
│  • urls       → ["http://hdfc-secure.tk/login"]             │
│  • text       → "Your account is suspended. Verify at..."   │
└─────────────────────────────────────────────────────────────┘
                            ↓
                    ┌───────┴───────┐
                    ↓               ↓
        ┌────────────────┐   ┌──────────────────┐
        │  LAYER 4 FIRST │   │   Process text   │
        │  Images from   │   │   and URLs from  │
        │  message       │   │   body           │
        └────────────────┘   └──────────────────┘
                ↓                     ↓
        ┌────────────────┐   ┌──────────────────┐
        │ Decode QR codes│   │                  │
        │ OCR text       │   │                  │
        │ Extract URLs   │   │                  │
        └────────────────┘   └──────────────────┘
                ↓                     ↓
                └───────┬─────────────┘
                        ↓
        ┌───────────────────────────────────────┐
        │         LAYER 2: URL ANALYSIS         │
        │  Score all URLs (body + QR + OCR)    │
        │  Returns: url_phish_score (0.0-1.0)  │
        └───────────────────────────────────────┘
                        ↓
        ┌───────────────────────────────────────┐
        │      LAYER 4 SECOND PASS (if needed)  │
        │  If Layer 2 fetched images from URLs, │
        │  decode those too (QR → more URLs)    │
        └───────────────────────────────────────┘
                        ↓
        ┌───────────────────────────────────────┐
        │       LAYER 1: TEXT ANALYSIS          │
        │  Score text (body + OCR if usable)   │
        │  Returns: smish_probability (0.0-1.0) │
        └───────────────────────────────────────┘
                        ↓
        ┌───────────────────────────────────────┐
        │     LAYER 3: SENDER REPUTATION        │
        │  Check sender against TRAI register   │
        │  Returns: sender_phish_score (0.0/None)│
        └───────────────────────────────────────┘
                        ↓
        ┌───────────────────────────────────────┐
        │        FUSION LAYER                    │
        │  Logistic regression combines all 3   │
        │  Returns: final score + verdict       │
        └───────────────────────────────────────┘
                        ↓
        ┌───────────────────────────────────────┐
        │         FINAL VERDICT                  │
        │  • PHISHING / LEGITIMATE / UNCERTAIN  │
        │  • Confidence level (HIGH/MEDIUM/LOW) │
        │  • Detailed explanation with reasons  │
        └───────────────────────────────────────┘
```

---

## Detailed Layer-by-Layer Flow

### **STAGE 0: Extraction** (`src/pipeline/extract.py`)

**Purpose:** Break down the raw message into analyzable components.

**Input:**
- Raw SMS text (e.g., "VM-HDFCBK: Your account is suspended. Verify at http://hdfc-secure.tk/login")
- Optional explicit sender ID from carrier metadata

**Processing:**
1. **Extract Sender ID:**
   - Looks for patterns like "VM-HDFCBK:", "From: HDFCBK", or bare headers
   - Normalizes by stripping operator prefixes (VM-, JK-) and type suffixes (-S, -T)
   - Falls back to parsing from body if not provided explicitly

2. **Extract URLs:**
   - Finds URLs with schemes (http://, https://)
   - Finds schemeless URLs (bit.ly/xyz, bank-verify.co.in/login)
   - Captures www. prefixed URLs
   - De-duplicates while preserving order

3. **Extract Body Text:**
   - The remaining message after sender removal

**Output:**
```python
{
    "raw": "VM-HDFCBK: Your account is suspended...",
    "sender_id": "VM-HDFCBK",
    "text": "Your account is suspended. Verify at...",
    "urls": ["http://hdfc-secure.tk/login"]
}
```

---

### **LAYER 4: Image Decoder** (`src/pipeline/layer4_image.py`)

**Purpose:** Extract information from attached images (screenshots, QR codes).

**When It Runs:**
- **First pass:** Immediately after Stage 0, on images attached to the message
- **Second pass:** After Layer 2, if any URLs served images instead of HTML pages

**Processing:**

1. **QR Code Detection:**
   - Uses pyzbar to decode QR codes
   - Extracts URLs from QR payloads
   - These URLs go to Layer 2 for scoring

2. **OCR (Optical Character Recognition):**
   - Uses Tesseract to extract text from images
   - Reads text line-by-line (preserves position)
   - Extracts URLs from OCR text using Stage 0's URL extractor
   - OCR text goes to Layer 1 for scoring

3. **Sender Header from Screenshot:**
   - When no sender was provided, scans top 4 lines of image
   - Looks for patterns: "VM-MERIBNK", "HDFCBK", numeric short codes
   - Prioritizes by confidence tier:
     - **HIGH:** Operator-prefixed (VM-MERIBNK)
     - **MEDIUM:** Bare alphanumeric (HDFCBK)
     - **LOW:** Numeric short codes (121, 574827)

4. **Quality Check - Degradation Detection:**
   - Counts recognizable tokens vs total tokens
   - If too many tokens are corrupted (below 40% floor), marks OCR as "degraded"
   - Degraded text is NOT used for scoring (prevents false negatives from noise)

**Output:**
```python
{
    "qr_urls": ["http://phishing-site.com"],
    "ocr_text": "URGENT: Verify your account...",
    "ocr_lines": ["VM-MERIBNK", "URGENT: Verify your account"],
    "ocr_degraded": False,
    "ocr_empty": False,
    "image_score": 0.95,  # Not used in fusion
    "sender_candidates": [...]
}
```

**Note:** Layer 4 does NOT contribute a score to the fusion model. It's a **decoder**, not a fourth opinion. Everything it extracts is routed to the appropriate layer for scoring.

---

### **LAYER 1: SMS Text Model** (`src/pipeline/layer1_sms.py`)

**Purpose:** Analyze message text for phishing indicators using ML.

**Model:** TF-IDF + SVM (RBF kernel, C=10) - version 3
- Trained on cleaned text from multiple SMS datasets
- Uses balanced class weights (83.6% legit, 16.4% smish)

**Input:**
- Message body text
- OCR text from images (if available and not degraded)

**Processing:**

1. **Text Cleaning** (`src/preprocessing/clean_text.py`):
   ```
   Raw text → lowercase → strip URLs → strip digits → 
   remove punctuation → tokenize → partial stopword removal → 
   lemmatization → rejoin
   ```
   
   **Partial stopwords:** Keeps phishing signal words like "urgent", "verify", "now", "click", "account", "suspended"

2. **Empty Text Handling:**
   - If text cleans to nothing (e.g., only a URL or numbers), returns `smish_probability = None`
   - "No signal" is different from "safe" - fusion layer handles this explicitly

3. **Vectorization:**
   - TF-IDF vectorization using pre-trained vectorizer
   - SVD dimensionality reduction (if applicable)

4. **Prediction:**
   - SVM predicts class (0=legit, 1=smish)
   - Returns probability for smishing class

5. **OCR + Body Combination:**
   - When both body and OCR text are available:
     - Scores both independently
     - Takes **MAX** (whichever is more alarming)
   - When OCR is degraded and body exists: uses body only
   - When OCR is degraded and no body: **abstains** (returns None)

**Output:**
```python
{
    "label": 1,
    "prediction": "smish",
    "smish_probability": 0.87,
    "confidence": 0.92,
    "cleaned_text": "account suspended verify urgent",
    "source": "body (max of body and OCR)",
    "body_smish_probability": 0.87,
    "ocr_smish_probability": 0.73,
    "ocr_used": True
}
```

---

### **LAYER 2: URL Model** (`src/pipeline/layer2_url.py`, `src/stage2_url/`)

**Purpose:** Analyze URLs for phishing indicators.

**Model:** Text/lexical features (70%) + Live HTML analysis (30%)

**Input:**
- URLs from message body (Stage 0)
- URLs from QR codes (Layer 4)
- URLs from OCR text (Layer 4)

**Processing:**

1. **Trusted Domain Check:**
   - Short-circuits known good domains to 0.0 immediately
   - Examples: google.com, amazon.com, government domains

2. **URL Text + Lexical Features (70% weight):**
   - Domain characteristics (length, special chars, digits)
   - Suspicious keywords (verify, secure, login, suspended)
   - Domain age and registration patterns
   - URL structure analysis

3. **Live HTML Fetch (30% weight):**
   - **Makes real HTTP request** (5 second timeout)
   - Parses HTML for red flags:
     - Forms requesting sensitive data
     - Suspicious JavaScript
     - Fake login pages
     - Hidden redirects

4. **Content Type Handling:**
   - If response is an **image** (JPEG, PNG): 
     - Layer 2 **abstains** on this URL (doesn't score it)
     - Image bytes are saved for Layer 4 second pass
   - If response is HTML: proceeds with HTML analysis

5. **Aggregation:**
   - Takes **MAX** across all URLs
   - "A message is only as safe as its most dangerous link"

**Output:**
```python
{
    "results": [
        {
            "url": "http://hdfc-secure.tk/login",
            "phish_score": 0.92,
            "error": None,
            "abstained": False
        }
    ],
    "url_phish_score": 0.92,  # Max of all URLs
    "worst_url": "http://hdfc-secure.tk/login",
    "fetched_images": [<bytes>]  # For Layer 4 second pass
}
```

---

### **LAYER 3: Sender Reputation** (`src/pipeline/layer3_sender.py`)

**Purpose:** Check sender ID against legitimate sender registry.

**Data Source:** 23,237 registered sender headers from TRAI (India's telecom regulator)

**Input:**
- Sender ID (from metadata, body, or image)

**Processing:**

1. **Normalization:**
   - Strip operator prefix (VM-, JK-, JD-)
   - Strip type suffix (-S, -T, -P, -G)
   - Remove non-alphanumeric characters
   - Result: bare header (e.g., "VM-HDFCBK-S" → "HDFCBK")

2. **Registry Lookup:**
   - Exact match in 23,237 registered headers
   - If found: returns **sender_phish_score = 0.0** ✓

3. **Structural Validation (if not registered):**
   - Checks if header shape is impossible
   - **Invalid:** 9+ digit number (mobile number as sender)
   - Returns as "invalid_header" flag (becomes rule override)

4. **Impersonation Detection (if not registered):**
   - Compares against high-value brand headers (banks, wallets, telecoms)
   - Uses **Damerau-Levenshtein distance** (allows transpositions)
   - Cutoff: distance ≤ 1 edit
   
   **Edit Classification:**
   - **HIGH risk:** Digit-for-letter substitution (YES8NK vs YESBNK), transposition (HFDCBK vs HDFCBK)
   - **MEDIUM risk:** Letter substitution, insertion, deletion
   
   - Only **HIGH tier** overrides verdict
   - MEDIUM tier is reported but doesn't override

5. **Unknown Headers:**
   - If not registered, not invalid, not impersonation: returns **sender_phish_score = None**
   - "No information" (not "safe")

**Output:**
```python
{
    "sender_id": "VM-YES8NK",
    "header": "YES8NK",
    "prefix": "VM",
    "suffix": None,
    "status": "impersonation_high",
    "sender_phish_score": None,  # No score, becomes rule override
    "entity_name": None,
    "impersonation": True,
    "impersonation_tier": "high",
    "impersonation_edit": "digit-for-letter substitution",
    "resembles": "YESBNK",
    "resembles_entity": "YES BANK LTD",
    "resembles_distance": 1
}
```

**Sender Resolution Priority:**
1. **Carrier metadata** (strongest evidence)
2. **Parsed from body** (explicitly typed)
3. **Read from image** (OCR, weakest - can misread)

---

### **FUSION LAYER** (`src/pipeline/fusion.py`)

**Purpose:** Combine the 3 layer scores into a final verdict.

**Model:** Logistic Regression

**Features:**
- `l1_score`: Layer 1's smish_probability
- `l1_present`: Flag (1 if Layer 1 contributed, 0 if None)
- `l2_score`: Layer 2's url_phish_score
- `l2_present`: Flag (1 if Layer 2 contributed, 0 if None)
- `l3_known_legit`: 1 if sender registered (score=0.0), else 0
- `l3_known_phish`: 1 if sender known bad (score=1.0), else 0

**Note:** `l2_present` (whether message has URLs) is intentionally NOT a feature. In the dataset, every phishing message had a URL - but that's a collection artifact, not a smishing truth. Real phishing uses callback numbers and reply-bait with no links.

**Input:**
```python
{
    "l1": 0.87,     # Layer 1 smish probability
    "l2": 0.92,     # Layer 2 URL score
    "l3": None      # Layer 3 (no registry match)
}
```

**Processing:**

1. **Missing Value Handling:**
   - Scores that are `None` are mean-imputed with their training mean (neutral value)
   - Presence flags capture whether layer actually contributed
   - "No signal" ≠ "safe signal"

2. **Score Calculation:**
   - Logistic regression computes log-odds
   - Converts to probability via sigmoid: `score = 1 / (1 + e^(-logit))`
   - Threshold: **0.5**

3. **Verdict Labels:**
   - `score ≥ 0.5` → "PHISHING"
   - `score < 0.5` → "LEGITIMATE"
   
   **Special Labels:**
   - **"INSUFFICIENT EVIDENCE":** 0 layers contributed (score is just prior)
   - **"UNCERTAIN":** Only 1 layer contributed AND score within 0.05 of threshold

4. **Confidence:**
   - **HIGH:** 3 layers contributed
   - **MEDIUM:** 2 layers contributed
   - **LOW:** 1 layer contributed
   - **NONE:** 0 layers contributed

5. **Sender Rule Overrides:**
   These bypass the model score entirely:
   
   - **"PHISHING - SENDER IMPERSONATION"**
     - Triggered by: HIGH-tier impersonation match
     - Example: YES8NK (digit-for-letter) near YESBNK
   
   - **"PHISHING - INVALID SENDER"**
     - Triggered by: Structurally impossible header
     - Example: 10-digit mobile number as sender

   **Why rules, not features?**
   - Training data had 0 known-bad senders (phishing senders are single-use)
   - Model coefficient for `l3_known_phish` is ~0 (no data to learn from)
   - Rules sit beside model, not inside it

**Output:**
```python
{
    "score": 0.89,
    "verdict": "phishing",
    "label": "PHISHING",  # Could be overridden by rules
    "label_reason": "",
    "model_label": "PHISHING",  # What model said before rule
    "sender_override": False,
    "threshold": 0.5,
    "confidence": "high",
    "layers_used": 3,
    "inputs": {"l1": 0.87, "l2": 0.92, "l3": None},
    "reasons": [...],
    "explanation": {...}
}
```

---

## Detailed Explanation Structure

The fusion layer provides a **structured explanation** that decomposes the verdict exactly:

### **1. Summary Paragraph**
Human-readable overview of what happened.

### **2. How the Score Was Built**
Log-odds breakdown (they sum exactly):
```
baseline (all layers silent)     +1.234   score 0.4502
  layer 1: text model            +2.156   measured 0.87
  layer 2: URL model             +1.823   measured 0.92
  layer 3: sender register       +0.000   did not contribute
  ----------------------------------------
  final                          +5.213   score 0.89
```

- Shows each layer's contribution to log-odds
- Shows what score would be WITHOUT each layer
- Identifies decisive layers (removing them flips verdict)

### **3. What Each Layer Found**
Details from each layer:
- **Layer 1:** "message wording scored 0.87, read as smish"
  - Model confidence 92%
  - Scored from body (max of body and OCR)
  
- **Layer 2:** "worst of 1 link(s) scored 0.92"
  - http://hdfc-secure.tk/login: 0.920
  
- **Layer 3:** "header HDFCBK is not on the sender register"
  - No sender information, so it could not contribute

### **4. Rules Checked Beside the Model**
- **Sender impersonation:** checked, no match
- **Invalid sender shape:** checked, no match

### **5. Confidence Assessment**
"Confidence HIGH - 3 of 3 layers. All layers contributed and agreed."

---

## Data Flow Example

Let's trace a complete phishing message:

**Input:**
```
Sender: VM-YES8NK
Text: "Dear User, INR 499 debited from your account. If not done by you, verify at http://secure-yesbank-verify.click/account"
Images: None
```

**Stage 0:**
```python
sender_id: "VM-YES8NK" → normalized to "YES8NK"
urls: ["http://secure-yesbank-verify.click/account"]
text: "Dear User, INR 499 debited from your account. If not done by you, verify at..."
```

**Layer 4:**
- No images → skipped

**Layer 2:**
- URL: http://secure-yesbank-verify.click/account
  - Not a trusted domain ✗
  - Suspicious keywords: "yesbank", "verify", "secure" ✓
  - Domain age: New registration ✓
  - Live fetch: Fake login form detected ✓
  - **Score: 0.95**

**Layer 1:**
- Raw text: "Dear User, INR 499 debited from your account..."
- Cleaned: "dear user inr debited account done verify"
- Phishing indicators: "verify", "account", "debited" ✓
- **Score: 0.82**

**Layer 3:**
- Header: "YES8NK"
- Registry check: NOT found ✗
- Impersonation check:
  - Compares to "YESBNK" (YES BANK LTD)
  - Distance: 1 (digit "8" substituted for letter "B")
  - Edit type: digit-for-letter substitution
  - Tier: **HIGH**
  - **Triggers IMPERSONATION rule**

**Fusion:**
- Inputs: l1=0.82, l2=0.95, l3=None
- Model score: 0.91 (above 0.5 threshold)
- Model verdict: "PHISHING"
- Sender rule: **OVERRIDES** to "PHISHING - SENDER IMPERSONATION"
- Confidence: MEDIUM (2 of 3 layers, L3 didn't contribute a score)

**Final Output:**
```
PHISHING - SENDER IMPERSONATION   score 0.91  (threshold 0.5)
RULE, not a model score: sender header YES8NK is not on the register 
and differs from YESBNK (YES BANK LTD) by one digit-for-letter substitution.

WHY THIS VERDICT:
2 of 3 layers contributed. From the model's no-evidence baseline of 0.45 
they moved the score to 0.91. Ranked by contribution: URL model (+2.1), 
text model (+1.8). Both pushed the same way.

Confidence MEDIUM - 2 of 3 layers contributed.
```

---

## Key Design Decisions

### 1. **Max Aggregation**
- URLs: Take max across all URLs (message is as risky as worst link)
- Text: Take max of body vs OCR (whichever reading is more alarming)

### 2. **Abstention vs False Negative**
- When text cleans to nothing: Layer 1 abstains (returns None)
- When OCR is degraded: Discard it rather than score damaged text
- "No signal" is explicitly handled, never treated as "safe"

### 3. **Rules Beside Model, Not Inside It**
- Impersonation and invalid sender are **rules**, not features
- Why? Training data had no examples (phishing senders are single-use)
- Rules override label but don't hide model's score

### 4. **Layer 4 is a Decoder, Not a Voter**
- Doesn't contribute its own score to fusion
- Routes everything to existing layers:
  - QR URLs → Layer 2
  - OCR text → Layer 1
  - OCR URLs → Layer 2
  - Screenshot sender → Layer 3

### 5. **Provenance Matters**
- Sender from carrier metadata > body parse > OCR read
- OCR can misread, so it's only consulted when nothing better exists
- Source is always reported alongside verdict

---

## Performance Characteristics

### **Timing:**
- **Text-only message:** ~100-300ms
- **Message with URL:** 2-5 seconds (live HTTP fetch with 5s timeout)
- **Message with image:** +1-2 seconds (OCR + QR decode)

### **Network Calls:**
- Layer 2 makes **1 HTTP request per URL** (5 second timeout)
- Layer 4 second pass can trigger additional Layer 2 requests for QR-discovered URLs

### **Trained Artifacts:**
```
saved_models/
├── TFIDF_SVM_v3.pkl          # Layer 1 text classifier
├── tfidf_vectorizer_v3.pkl   # Layer 1 vectorizer
├── stage2_url_model.pkl      # Layer 2 URL classifier
├── stage2_feature_transformer.pkl  # Layer 2 feature extractor
└── fusion_lr.pkl             # Fusion logistic regression
```

### **Data Dependencies:**
```
data/
├── sender_registry_all.csv   # 23,237 TRAI registered headers
└── processed/
    └── combined_cleaned.csv  # Training data
```

---

## Error Handling

### **Layer 1:**
- Empty text after cleaning → Returns `None`, fusion handles it
- Invalid input → Returns error dict

### **Layer 2:**
- URL fetch timeout → Marks as error, doesn't contribute to max
- Invalid URL → Marks as error, doesn't contribute to max
- Image response → Abstains (doesn't score), saves bytes for Layer 4

### **Layer 3:**
- No sender provided → status="missing", score=None
- Unparseable sender → status="unknown", score=None

### **Layer 4:**
- Degraded OCR → Marks as degraded, text not used
- No text in image → Marks as empty, different from degraded
- QR decode failure → Returns empty list, not an error

### **Fusion:**
- 0 layers contributed → Label="INSUFFICIENT EVIDENCE"
- 1 layer near threshold → Label="UNCERTAIN"
- Always produces a score (uses baseline when no layers contributed)

---

## Entry Points

### **CLI:**
```bash
python run_pipeline.py "VM-HDFCBK: Verify at http://hdfc.tk/login"
```
Calls: `analyze_sms()` in `src/pipeline/pipeline.py`

### **Web UI:**
```bash
streamlit run app.py
```
Uses: `analyze_message()` in `src/pipeline/pipeline.py`

### **API:**
```bash
uvicorn api.main:app --reload
```
Endpoints: POST `/analyze` - sends to `analyze_message()`

All three routes converge on the same pipeline.

---

## Output Format

**Complete result structure:**
```python
{
    "input": {
        "raw": "...",
        "sender_id": "...",
        "sender_source": "carrier metadata | body | image",
        "sender_from_image": {...},  # If from image
        "text": "...",
        "urls": [...],
        "channel": "sms",
        "images_attached": 0
    },
    "layer1_sms": {
        "smish_probability": 0.87,
        "confidence": 0.92,
        "cleaned_text": "...",
        "source": "body | ocr | body (max of body and OCR)",
        ...
    },
    "layer2_url": {
        "url_phish_score": 0.92,
        "worst_url": "...",
        "results": [...]
    },
    "layer3_sender": {
        "sender_phish_score": 0.0 | None,
        "status": "registered | unknown | impersonation_high | invalid_header",
        "impersonation": True/False,
        ...
    },
    "layer4_image": {
        "image_score": 0.95,  # Not used in fusion
        "qr_urls": [...],
        "ocr_text": "...",
        "ocr_degraded": False,
        ...
    },
    "fusion": {
        "score": 0.89,
        "verdict": "phishing | legitimate",
        "label": "PHISHING | LEGITIMATE | UNCERTAIN | INSUFFICIENT EVIDENCE | PHISHING - SENDER IMPERSONATION | PHISHING - INVALID SENDER",
        "confidence": "high | medium | low | none",
        "layers_used": 3,
        "reasons": [...],
        "explanation": {...}  # Structured decomposition
    }
}
```

---

## Summary

This is a **defense-in-depth** system where:
1. Multiple independent signals (text, URL, sender, image) are analyzed
2. Each layer can abstain when it has no signal (handled explicitly)
3. Fusion model learned to weight and combine uncertain signals
4. Rules override when model can't be trained (no phishing senders in data)
5. Everything is explainable: exact contribution of each layer + arithmetic

The system prioritizes **interpretability** and **correctness over coverage**: it will say "uncertain" rather than guess, and it shows exactly how it reached every verdict.
