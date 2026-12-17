import joblib
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from app.main import app


def get_model_status() -> str:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    return response.json()["model_status"]


def test_valid_model(client):
    assert client.get("/api/health").json()["model_status"] == "ready"


def test_missing_model(model_path):
    assert get_model_status() == "missing"


def test_corrupt_model(model_path):
    model_path.write_text("this is not a model")
    assert get_model_status() == "error"


def test_model_with_wrong_number_of_features(model_path):
    nine_features = DummyClassifier().fit([[0] * 9, [1] * 9], ["B", "M"])
    joblib.dump(nine_features, model_path)
    assert get_model_status() == "error"


def test_model_with_unknown_labels(model_path):
    zero_one_labels = DummyClassifier().fit([[0] * 30, [1] * 30], [0, 1])
    joblib.dump(zero_one_labels, model_path)
    assert get_model_status() == "error"
