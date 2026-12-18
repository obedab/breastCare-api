import json

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from app.main import app
from tests.auth import signed_in_client
from app.ml.loader import FEATURE_NAMES
from app.schemas.prediction import EXAMPLE, QUICK_EXAMPLE


def test_malignant_example(client):
    response = client.post("/api/predict", json=EXAMPLE)
    body = response.json()

    assert response.status_code == 200
    assert body["prediction"] == "Malignant"
    assert body["features_used"] == 30
    assert body["confidence"] == body["probability_malignant"]
    assert body["probability_benign"] + body["probability_malignant"] == pytest.approx(1)


def test_benign_example(client):
    benign_row = load_breast_cancer().data[19].tolist()
    response = client.post("/api/predict", json=dict(zip(FEATURE_NAMES, benign_row)))

    assert response.json()["prediction"] == "Benign"


def test_field_order_does_not_matter(client):
    reversed_example = dict(reversed(EXAMPLE.items()))
    normal = client.post("/api/predict", json=EXAMPLE).json()
    changed = client.post("/api/predict", json=reversed_example).json()

    assert changed["probability_malignant"] == normal["probability_malignant"]


def test_missing_field(client):
    incomplete = {k: v for k, v in EXAMPLE.items() if k != "radius_mean"}
    assert client.post("/api/predict", json=incomplete).status_code == 422


@pytest.mark.parametrize("bad_value", [-1, 0, "abc", None])
def test_invalid_value(client, bad_value):
    response = client.post("/api/predict", json=EXAMPLE | {"radius_mean": bad_value})
    assert response.status_code == 422


def test_nan_value(client):
    body = json.dumps(EXAMPLE | {"radius_mean": float("nan")})
    assert client.post("/api/predict", content=body).status_code == 422


def test_no_model(model_path):
    with signed_in_client() as client:
        assert client.post("/api/predict", json=EXAMPLE).status_code == 503
        assert client.post("/api/predict/quick", json=QUICK_EXAMPLE).status_code == 503


def test_quick_prediction(client):
    response = client.post("/api/predict/quick", json=QUICK_EXAMPLE)

    assert response.status_code == 200
    assert response.json()["prediction"] == "Benign"
    assert response.json()["features_used"] == 10


def test_quick_rejects_the_full_form(client):
    assert client.post("/api/predict/quick", json=EXAMPLE).status_code == 422
