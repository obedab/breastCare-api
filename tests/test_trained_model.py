"""Check the real model files that the API uses."""

import json

import pytest

from app.core.config import BASE_DIR
from app.ml.loader import FEATURE_NAMES, QUICK_FEATURE_NAMES, load_model
from app.schemas.prediction import EXAMPLE, QUICK_EXAMPLE, QuickFeatures, TumorFeatures
from app.services.prediction import predict_many

MODELS_DIR = BASE_DIR / "models"


def test_full_model_works():
    path = MODELS_DIR / "breastcare_pipeline.joblib"
    model = load_model(path, "M", FEATURE_NAMES)

    assert model.status == "ready"
    assert predict_many(model, [TumorFeatures(**EXAMPLE)])[0].prediction == "Malignant"


def test_quick_model_works():
    path = MODELS_DIR / "breastcare_quick_pipeline.joblib"
    model = load_model(path, "M", QUICK_FEATURE_NAMES)

    assert model.status == "ready"
    assert predict_many(model, [QuickFeatures(**QUICK_EXAMPLE)])[0].prediction == "Benign"


@pytest.mark.parametrize(("key", "count"), [("full", 30), ("quick", 10)])
def test_metrics_match_the_models(key, count):
    metrics = json.loads((MODELS_DIR / "breastcare_metrics.json").read_text())

    assert metrics[key]["features"] == count
    assert metrics[key]["selected_model"] in [m["name"] for m in metrics[key]["models"]]
