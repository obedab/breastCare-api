from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.ml.loader import LoadedModel
from app.schemas.prediction import PredictionResponse, QuickFeatures, TumorFeatures
from app.services.prediction import predict_one

router = APIRouter(tags=["Prediction"])


def require_ready(model: LoadedModel) -> LoadedModel:
    """Stop the request with a 503 if the model is not usable."""
    if model.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The prediction model is not available right now.",
        )
    return model


def get_full_model(request: Request) -> LoadedModel:
    return require_ready(request.app.state.model)


def get_quick_model(request: Request) -> LoadedModel:
    return require_ready(request.app.state.quick_model)


@router.post("/predict", response_model=PredictionResponse)
def predict(
    features: TumorFeatures,
    model: Annotated[LoadedModel, Depends(get_full_model)],
) -> PredictionResponse:
    """Classify one tumor from its 30 measurements."""
    return predict_one(model, features)


@router.post("/predict/quick", response_model=PredictionResponse)
def predict_quick(
    features: QuickFeatures,
    model: Annotated[LoadedModel, Depends(get_quick_model)],
) -> PredictionResponse:
    """Classify one tumor from 10 measurements. Less accurate than /predict."""
    return predict_one(model, features)
