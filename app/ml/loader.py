import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd

from app.schemas.insights import InsightsResponse
from app.schemas.prediction import QuickFeatures, TumorFeatures

logger = logging.getLogger(__name__)

FEATURE_NAMES = list(TumorFeatures.model_fields)
QUICK_FEATURE_NAMES = list(QuickFeatures.model_fields)


@dataclass(frozen=True)
class LoadedModel:
    status: Literal["ready", "missing", "error"]
    pipeline: Any = None
    columns: tuple[str, ...] = ()  # column names used in training
    malignant_index: int = 1  # position of "malignant" in predict_proba


def load_model(
    path: Path, malignant_label: str, feature_names: list[str]
) -> LoadedModel:
    """Load and check the trained pipeline. Never raises, so the API can start."""
    if not path.is_file():
        logger.warning("No model file at %s", path)
        return LoadedModel(status="missing")

    try:
        # joblib files can run code when opened: only load files from your team.
        pipeline = joblib.load(path)
        columns = _check_columns(pipeline, feature_names)
        malignant_index = _find_malignant(pipeline, malignant_label)
    except Exception:
        logger.exception("The model at %s cannot be used", path)
        return LoadedModel(status="error")

    logger.info("Model loaded from %s", path)
    return LoadedModel("ready", pipeline, columns, malignant_index)


def _check_columns(pipeline: Any, feature_names: list[str]) -> tuple[str, ...]:
    """Return the training column names, or fail if they are not the expected ones."""
    columns = tuple(getattr(pipeline, "feature_names_in_", ()))

    # The CSV says "concave points_mean", our API says "concave_points_mean"
    if {api_name(column) for column in columns} != set(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} named columns, "
            f"the model has {len(columns)}: {list(columns)}"
        )
    return columns


def _find_malignant(pipeline: Any, malignant_label: str) -> int:
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("The model has no predict_proba method")

    labels = [str(label) for label in pipeline.classes_]
    if len(labels) != 2 or malignant_label not in labels:
        raise ValueError(
            f"Model labels are {labels}, but BREASTCARE_MALIGNANT_LABEL "
            f"is '{malignant_label}'"
        )
    return labels.index(malignant_label)


def api_name(column: str) -> str:
    return column.strip().lower().replace(" ", "_")


def to_model_input(model: LoadedModel, tumors: list[QuickFeatures]) -> pd.DataFrame:
    """Build one row per tumor, with the column names and order used in training."""
    table = pd.DataFrame([tumor.model_dump() for tumor in tumors])
    table = table[[api_name(column) for column in model.columns]]
    return table.set_axis(list(model.columns), axis=1)


def load_metrics(path: Path) -> InsightsResponse | None:
    """Load the evaluation results that train.py saved with the models."""
    try:
        return InsightsResponse.model_validate_json(path.read_text())
    except (OSError, ValueError):
        logger.exception("Could not load the metrics at %s", path)
        return None
