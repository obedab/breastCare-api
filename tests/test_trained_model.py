"""Check the real model file that the API uses."""

import json

from app.core.config import BASE_DIR
from app.ml.loader import load_model
from app.schemas.prediction import EXAMPLE, TumorFeatures
from app.services.prediction import predict_one


def test_trained_model_works():
    model = load_model(BASE_DIR / "models" / "breastcare_pipeline.joblib", "M")

    assert model.status == "ready"
    assert predict_one(model, TumorFeatures(**EXAMPLE)).prediction == "Malignant"


def test_metrics_belong_to_this_project():
    metrics = json.loads((BASE_DIR / "models" / "breastcare_metrics.json").read_text())

    assert metrics["dataset"]["features"] == 30
    assert metrics["selected_model"] in [m["name"] for m in metrics["models"]]
