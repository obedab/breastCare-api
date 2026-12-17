import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from app.core.config import settings
from app.main import app


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    """Point the API at a temporary model file instead of the real one."""
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(settings, "model_path", path)
    return path


def get_model_status() -> str:
    with TestClient(app) as client:  # `with` runs the startup code
        response = client.get("/api/health")
    assert response.status_code == 200
    return response.json()["model_status"]


def test_missing_model(model_path):
    assert get_model_status() == "missing"


def test_corrupt_model(model_path):
    model_path.write_text("this is not a model")
    assert get_model_status() == "error"


def test_valid_model(model_path):
    joblib.dump(DummyClassifier().fit([[0], [1]], ["B", "M"]), model_path)
    assert get_model_status() == "ready"
