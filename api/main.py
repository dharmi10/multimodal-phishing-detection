"""
HTTP wrapper around the existing smishing pipeline.

This file adds no detection logic. It turns a request into a Message, calls
analyze_message(), and returns the result dict unchanged. Everything the
detector decides is still decided in src/pipeline/.

Run from the project root, with the project venv:

    venv/Scripts/python.exe -m uvicorn api.main:app --port 8000
"""
import os
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from src.pipeline.message import Message  # noqa: E402
from src.pipeline.pipeline import analyze_message  # noqa: E402

# Same bound the Streamlit app implies. Long bodies cost nothing extra to score,
# but an unbounded field on a public endpoint is still a bad default.
MAX_TEXT = 1000
MAX_SENDER = 40
MAX_IMAGES = 5
MAX_IMAGE_BYTES = 5 * 1024 * 1024

app = FastAPI(title="Smishing Check API", version="1.0")

# The Vite dev server proxies /api, so CORS is only needed when the built
# frontend is served from a different origin - which is exactly the deployed
# case: the frontend is on Vercel and this API is on Render. Keep it narrow.
#
# ALLOWED_ORIGINS is a comma-separated list, set on the Render service. It must
# name the Vercel origin exactly, scheme included and no trailing slash, because
# CORS matches origins literally: "https://foo.vercel.app" will not match a
# preview deploy at "https://foo-git-branch.vercel.app". Unset falls back to the
# two local dev origins, so nothing changes when running on this machine.
DEFAULT_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
_configured = os.environ.get("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in _configured.split(",") if o.strip()] or DEFAULT_ORIGINS

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/_translate_debug")
def translate_debug():
    """
    TEMPORARY. Why a translation failed, as seen from THIS machine.

    The pipeline swallows provider errors on purpose - a failed translation is
    reported as "translation_failed" and layer 1 abstains - but that leaves no
    way to tell a rate limit from a timeout from a DNS failure on the server,
    which is exactly what needs to be known. Remove once the provider question
    is settled.
    """
    import time

    import requests
    from deep_translator import GoogleTranslator, MyMemoryTranslator

    sample = "आपका खाता बंद"
    out = {}

    def gtx():
        return requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": sample},
            timeout=10,
        ).text[:200]

    for name, call in (
        ("google", lambda: GoogleTranslator(source="auto", target="en").translate(sample)),
        ("mymemory", lambda: MyMemoryTranslator(source="hi-IN", target="en-GB").translate(sample)),
        ("gtx", gtx),
    ):
        started = time.time()
        try:
            out[name] = {"ok": True, "result": str(call())[:200]}
        except Exception as exc:  # noqa: BLE001 - the error text is the point
            out[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        out[name]["seconds"] = round(time.time() - started, 2)

    return out


@app.post("/api/analyze")
def analyze(
    text: str = Form(""),
    sender: Optional[str] = Form(None),
    images: List[UploadFile] = File(default=[]),
):
    """
    Run one SMS, with any attached images, through every layer.

    Multipart form: `text` and `sender` are optional strings, `images` is zero
    or more image files. An image-only message (no text) is allowed, because
    layer 4 can read a message entirely from a screenshot.

    The response is the pipeline's own dict: input, layer1_sms, layer2_url,
    layer3_sender, layer4_image and fusion. Nothing is renamed or recomputed.
    """
    text = (text or "").strip()
    sender = (sender or "").strip() or None

    if len(text) > MAX_TEXT:
        raise HTTPException(status_code=422, detail=f"Message text is longer than {MAX_TEXT} characters.")
    if sender and len(sender) > MAX_SENDER:
        raise HTTPException(status_code=422, detail=f"Sender ID is longer than {MAX_SENDER} characters.")
    if len(images) > MAX_IMAGES:
        raise HTTPException(status_code=422, detail=f"Attach at most {MAX_IMAGES} images.")

    image_bytes = []
    for upload in images:
        if not (upload.content_type or "").startswith("image/"):
            raise HTTPException(status_code=422, detail=f"{upload.filename} is not an image.")
        data = upload.file.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=422, detail=f"{upload.filename} is larger than 5 MB.")
        image_bytes.append(data)

    if not text and not image_bytes:
        raise HTTPException(status_code=422, detail="Add the message text or an image.")

    # sync def, so FastAPI runs this in a worker thread. Layer 2 makes live
    # HTTP requests, and blocking the event loop on them would stall the server.
    message = Message(sender=sender, text=text, images=image_bytes)
    return analyze_message(message)
