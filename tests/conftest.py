import joblib
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from tests.dev_model import build_dev_model


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    """Point the API at a temporary model file instead of the real one."""
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(settings, "model_path", path)
    monkeypatch.setattr(settings, "malignant_label", "M")
    return path


@pytest.fixture
def client(model_path):
    """An API client with a working model."""
    joblib.dump(build_dev_model(), model_path)
    with TestClient(app) as test_client:  # `with` runs the startup code
        yield test_client
