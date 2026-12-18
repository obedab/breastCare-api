import joblib
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from tests.auth import sign_in
from tests.dev_model import build_dev_model


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    """Keep test predictions out of the real history."""
    monkeypatch.setattr(settings, "database_path", tmp_path / "test.db")


@pytest.fixture
def model_path(tmp_path, monkeypatch):
    """Point the API at a temporary model file instead of the real one."""
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(settings, "model_path", path)
    monkeypatch.setattr(settings, "quick_model_path", tmp_path / "quick.joblib")
    monkeypatch.setattr(settings, "malignant_label", "M")
    return path


@pytest.fixture
def client(model_path):
    """An API client with both models working."""
    joblib.dump(build_dev_model(), model_path)
    joblib.dump(build_dev_model(feature_count=10), settings.quick_model_path)
    with TestClient(app) as test_client:  # `with` runs the startup code
        sign_in(test_client)
        yield test_client
