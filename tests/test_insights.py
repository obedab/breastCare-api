import json

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from tests.auth import signed_in_client


def test_insights_returns_the_training_results(client):
    saved = json.loads(settings.metrics_path.read_text())
    assert client.get("/api/insights").json() == saved


def test_model_info(client):
    body = client.get("/api/model-info").json()

    assert body["full"]["status"] == "ready"
    assert body["full"]["features"] == 30
    assert body["quick"]["features"] == 10


def test_no_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "metrics_path", tmp_path / "nothing.json")
    with signed_in_client() as client:
        assert client.get("/api/insights").status_code == 503
        assert client.get("/api/model-info").status_code == 503
