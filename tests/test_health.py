import joblib
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from tests.dev_model import build_dev_model


def get_model_status() -> str:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    return response.json()["model_status"]


def test_valid_model(client):
    body = client.get("/api/health").json()
    assert body["model_status"] == "ready"
    assert body["quick_model_status"] == "ready"


def test_missing_model(model_path):
    assert get_model_status() == "missing"


def test_corrupt_model(model_path):
    model_path.write_text("this is not a model")
    assert get_model_status() == "error"


def test_model_with_wrong_number_of_features(model_path):
    joblib.dump(build_dev_model(feature_count=9), model_path)
    assert get_model_status() == "error"


def test_model_with_unknown_labels(model_path):
    model = build_dev_model()
    rows = pd.DataFrame([[1] * 30, [2] * 30], columns=model.feature_names_in_)
    joblib.dump(model.fit(rows, [0, 1]), model_path)
    assert get_model_status() == "error"
