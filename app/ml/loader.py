import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib

from app.schemas.prediction import TumorFeatures

logger = logging.getLogger(__name__)

FEATURE_NAMES = list(TumorFeatures.model_fields)


@dataclass(frozen=True)
class LoadedModel:
    status: Literal["ready", "missing", "error"]
    pipeline: Any = None
    columns: tuple[str, ...] | None = None  # column names used in training
    malignant_index: int = 1  # position of "malignant" in predict_proba


def load_model(path: Path, malignant_label: str) -> LoadedModel:
    """Load and check the trained pipeline. Never raises, so the API can start."""
    if not path.is_file():
        logger.warning("No model file at %s", path)
        return LoadedModel(status="missing")

    try:
        # joblib files can run code when opened: only load files from your team.
        pipeline = joblib.load(path)
        columns = _check_columns(pipeline)
        malignant_index = _find_malignant(pipeline, malignant_label)
    except Exception:
        logger.exception("The model at %s cannot be used", path)
        return LoadedModel(status="error")

    logger.info("Model loaded from %s", path)
    return LoadedModel("ready", pipeline, columns, malignant_index)


def _check_columns(pipeline: Any) -> tuple[str, ...] | None:
    """Return the training column names, or None if it was trained without names."""
    names = getattr(pipeline, "feature_names_in_", None)
    if names is None:
        if pipeline.n_features_in_ != len(FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(FEATURE_NAMES)} features, "
                f"the model uses {pipeline.n_features_in_}"
            )
        logger.warning("Model has no column names: assuming the dataset order")
        return None

    # The CSV says "concave points_mean", our API says "concave_points_mean"
    if {_api_name(name) for name in names} != set(FEATURE_NAMES):
        raise ValueError(f"Unexpected model columns: {list(names)}")
    return tuple(names)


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


def _api_name(column: str) -> str:
    return column.strip().lower().replace(" ", "_")


def to_model_order(model: LoadedModel, features: TumorFeatures) -> list[float]:
    """Put the values in the order the model was trained with."""
    values = features.model_dump()
    names = model.columns or FEATURE_NAMES
    return [values[_api_name(name)] for name in names]
