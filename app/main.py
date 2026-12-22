"""FastAPI service around the fine-tuned model.

Run it:

    uvicorn app.main:app --reload

Then open http://127.0.0.1:8000 for a one-file upload form, or:

    curl -F "file=@some_patch.jpg" http://127.0.0.1:8000/predict

Every prediction is also written to SQLite (see app/db.py).
"""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from app import db
from app.model import LandUseClassifier

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.pt")
DB_PATH = os.getenv("DB_PATH", "predictions.db")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not Path(MODEL_PATH).exists():
        raise RuntimeError(
            f"No checkpoint at {MODEL_PATH}. Train one first (python train.py) "
            "or point MODEL_PATH at an existing model.pt."
        )
    db.init_db(DB_PATH)
    state["classifier"] = LandUseClassifier(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="EuroSAT land-use classifier", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_PATH, "predictions_logged": db.count_predictions(DB_PATH)}


@app.get("/classes")
def classes() -> dict:
    classifier: LandUseClassifier = state["classifier"]
    return {"classes": [{"name": n, "name_ar": classifier.class_names_ar.get(n, "")} for n in classifier.class_names]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    classifier: LandUseClassifier = state["classifier"]

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="That file is not an image we can read")

    best, top3, latency_ms = classifier.predict(image)
    prediction_id = db.log_prediction(
        DB_PATH,
        filename=file.filename or "upload",
        predicted=best["label"],
        confidence=best["probability"],
        top3=top3,
        latency_ms=latency_ms,
        model_version=classifier.version,
    )
    return {
        "id": prediction_id,
        "prediction": best,
        "top3": top3,
        "latency_ms": latency_ms,
        "image_size": list(image.size),
    }


@app.get("/predictions")
def predictions(limit: int = 20) -> dict:
    rows = db.recent_predictions(DB_PATH, limit=min(max(limit, 1), 200))
    return {"count": len(rows), "predictions": rows}


FORM = """<!doctype html>
<html><head><meta charset="utf-8"><title>EuroSAT land-use classifier</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:640px;margin:48px auto;padding:0 16px;line-height:1.5}
 code{background:#f2f2f2;padding:2px 5px;border-radius:4px}
 img{max-width:320px;border-radius:8px;margin-top:12px}
</style></head>
<body>
<h1>EuroSAT land-use classifier</h1>
<p>Upload a 64&times;64 (or larger) satellite patch. The model returns the land-use class
and logs the request to SQLite.</p>
<form action="/predict" method="post" enctype="multipart/form-data">
  <input type="file" name="file" accept="image/*" required>
  <button type="submit">Classify</button>
</form>
<p>See what has been logged at <a href="/predictions">/predictions</a>,
the class list at <a href="/classes">/classes</a>.</p>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return FORM
