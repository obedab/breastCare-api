from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.ml.loader import LoadedModel
from app.schemas.prediction import PredictionResponse, TumorFeatures
from app.services.prediction import predict_one

router = APIRouter(tags=["Prediction"])


def get_ready_model(request: Request) -> LoadedModel:
    """Stop the request with a 503 if there is no usable model."""
    model: LoadedModel = request.app.state.model
    if model.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The prediction model is not available right now.",
        )
    return model


@router.post("/predict", response_model=PredictionResponse)
def predict(
    features: TumorFeatures,
    model: Annotated[LoadedModel, Depends(get_ready_model)],
) -> PredictionResponse:
    """Classify one tumor from its 30 measurements."""
    return predict_one(model, features)
