import json

import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from app.main import app
from app.ml.loader import FEATURE_NAMES
from app.schemas.prediction import EXAMPLE


def test_malignant_example(client):
    response = client.post("/api/predict", json=EXAMPLE)
    body = response.json()

    assert response.status_code == 200
    assert body["prediction"] == "Malignant"
    assert body["confidence"] == body["probability_malignant"]
    assert body["probability_benign"] + body["probability_malignant"] == pytest.approx(1)


def test_benign_example(client):
    benign_row = load_breast_cancer().data[19].tolist()
    response = client.post("/api/predict", json=dict(zip(FEATURE_NAMES, benign_row)))

    assert response.json()["prediction"] == "Benign"


def test_field_order_does_not_matter(client):
    reversed_example = dict(reversed(EXAMPLE.items()))
    normal = client.post("/api/predict", json=EXAMPLE).json()

    assert client.post("/api/predict", json=reversed_example).json() == normal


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
    with TestClient(app) as client:
        assert client.post("/api/predict", json=EXAMPLE).status_code == 503
