from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status

from app.db import history
from app.ml.loader import LoadedModel
from app.schemas.history import Source
from app.schemas.prediction import (
    BatchResponse,
    PredictionResponse,
    QuickRequest,
    RowPrediction,
    TumorRequest,
)
from app.services.csv_reader import MAX_BYTES, InvalidCsvError, read_tumors
from app.services.prediction import predict_many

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


def predict_one(
    model: LoadedModel, features: QuickRequest, source: Source
) -> PredictionResponse:
    """Predict one tumor and save the result in the history."""
    patient_id = features.patient_id or None  # an empty ID means no ID
    [result] = predict_many(model, [features])
    ids = history.save(source, [features], [result], [patient_id])
    return PredictionResponse(
        **result.model_dump(),
        id=ids[0] if ids else None,
        patient_id=patient_id,
        features_used=len(model.columns),
    )


@router.post("/predict", response_model=PredictionResponse)
def predict(
    features: TumorRequest,
    model: Annotated[LoadedModel, Depends(get_full_model)],
) -> PredictionResponse:
    """Classify one tumor from its 30 measurements."""
    return predict_one(model, features, "advanced")


@router.post("/predict/quick", response_model=PredictionResponse)
def predict_quick(
    features: QuickRequest,
    model: Annotated[LoadedModel, Depends(get_quick_model)],
) -> PredictionResponse:
    """Classify one tumor from 10 measurements. Less accurate than /predict."""
    return predict_one(model, features, "quick")


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(
    file: UploadFile,
    model: Annotated[LoadedModel, Depends(get_full_model)],
) -> BatchResponse:
    """Classify every row of a CSV file that has the 30 measurement columns."""
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Please upload a .csv file."
        )

    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 2 MB.")

    try:
        rows, errors = read_tumors(content)
    except InvalidCsvError as error:
        raise HTTPException(422, str(error)) from error

    tumors = [row.tumor for row in rows]
    predictions = predict_many(model, tumors)
    history.save("csv", tumors, predictions, [row.patient_id for row in rows])
    results = [
        RowPrediction(row=row.row, patient_id=row.patient_id, **prediction.model_dump())
        for row, prediction in zip(rows, predictions)
    ]
    malignant = sum(result.prediction == "Malignant" for result in results)

    return BatchResponse(
        total=len(results) + len(errors),
        benign=len(results) - malignant,
        malignant=malignant,
        results=results,
        errors=errors,
    )
