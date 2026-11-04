# Image for the FastAPI service (api/main.py), deployed on Render.
#
# Docker rather than Render's native Python runtime for one reason: layers 2-4
# need system libraries that are not pip packages. pyzbar wraps libzbar and
# pytesseract wraps the tesseract binary, and src/stage4_image/decode.py
# degrades layer 4 to an error string when either is missing - the service would
# boot and look healthy while quietly never reading an image.
FROM python:3.10-slim

# libgomp1 is scikit-learn's OpenMP runtime, absent from the slim base image.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libzbar0 \
        tesseract-ocr \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so edits to src/ or api/ reuse the cached install layer.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# src/preprocessing/clean_text.py builds its stopword set at IMPORT time, so a
# missing corpus is a boot failure, not a request failure. Bake the corpora into
# the image rather than downloading them on container start.
RUN python -m nltk.downloader -d /usr/share/nltk_data punkt stopwords wordnet omw-1.4
ENV NLTK_DATA=/usr/share/nltk_data

COPY src/ src/
COPY api/ api/
COPY data/sender_registry_all.csv data/

# The warm translation cache, so a non-English message that has been seen before
# is scored without depending on a live translator. Both deep-translator
# providers answer 429 from this instance (see src/pipeline/translate.py), so on
# the server this file is the difference between a cached Hindi message scoring
# normally and layer 1 abstaining on it. .dockerignore has the matching
# negation; without it this COPY fails the build.
COPY data/processed/translation_cache.json data/processed/

# Only the five artifacts the pipeline loads. The rest of saved_models/ is 94 MB
# of model bake-off output (scripts 04-06) that nothing reads at runtime.
COPY saved_models/TFIDF_SVM_v3.pkl saved_models/
COPY saved_models/tfidf_vectorizer_v3.pkl saved_models/
COPY saved_models/fusion_lr.pkl saved_models/
COPY saved_models/stage2_url_model.pkl saved_models/
COPY saved_models/stage2_feature_transformer.pkl saved_models/

ENV PYTHONUNBUFFERED=1

# Render supplies $PORT and it is not guaranteed to be 8000.
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
