import pandas as pd

from app.ml.loader import LoadedModel, to_model_order
from app.schemas.prediction import PredictionResponse, TumorFeatures


def predict_one(model: LoadedModel, features: TumorFeatures) -> PredictionResponse:
    """Run the trained pipeline on one set of measurements."""
    row = [to_model_order(model, features)]
    if model.columns:
        row = pd.DataFrame(row, columns=list(model.columns))

    malignant = float(model.pipeline.predict_proba(row)[0][model.malignant_index])
    benign = 1 - malignant
    is_malignant = malignant >= 0.5

    return PredictionResponse(
        prediction="Malignant" if is_malignant else "Benign",
        confidence=malignant if is_malignant else benign,
        probability_benign=benign,
        probability_malignant=malignant,
    )
