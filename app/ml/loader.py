import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedModel:
    status: Literal["ready", "missing", "error"]
    pipeline: Any = None


def load_model(path: Path) -> LoadedModel:
    """Load the trained pipeline. Never raises, so the API can always start."""
    if not path.is_file():
        logger.warning("No model file at %s", path)
        return LoadedModel(status="missing")

    try:
        # joblib files can run code when opened: only load files from your team.
        pipeline = joblib.load(path)
    except Exception:
        logger.exception("Could not load the model at %s", path)
        return LoadedModel(status="error")

    if not hasattr(pipeline, "predict_proba"):
        logger.error("Model at %s has no predict_proba method", path)
        return LoadedModel(status="error")

    logger.info("Model loaded from %s", path)
    return LoadedModel(status="ready", pipeline=pipeline)
