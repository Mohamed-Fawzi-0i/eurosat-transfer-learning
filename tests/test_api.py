"""Small tests for the API. Run with: pytest -q"""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

MODEL = Path("artifacts/model.pt")

pytestmark = pytest.mark.skipif(
    not MODEL.exists(), reason="train a checkpoint first (python train.py) to run the API tests"
)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MODEL_PATH", str(MODEL))
    import importlib

    import app.main

    importlib.reload(app.main)
    with TestClient(app.main.app) as test_client:
        yield test_client


def _jpeg_bytes(size=(64, 64)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (34, 139, 34)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_classes(client):
    response = client.get("/classes")
    assert response.status_code == 200
    assert len(response.json()["classes"]) == 10


def test_predict_logs_to_database(client):
    response = client.post("/predict", files={"file": ("patch.jpg", _jpeg_bytes(), "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["prediction"]["probability"] <= 1.0
    assert len(body["top3"]) == 3

    logged = client.get("/predictions").json()
    assert logged["count"] == 1
    assert logged["predictions"][0]["filename"] == "patch.jpg"


def test_rejects_non_image(client):
    response = client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert response.status_code == 400
