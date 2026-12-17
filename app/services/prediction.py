from app.ml.loader import LoadedModel, to_model_input
from app.schemas.prediction import PredictionResponse, QuickFeatures


def predict_one(model: LoadedModel, features: QuickFeatures) -> PredictionResponse:
    """Run the trained pipeline on one set of measurements."""
    row = to_model_input(model, features)
    malignant = float(model.pipeline.predict_proba(row)[0][model.malignant_index])
    benign = 1 - malignant
    is_malignant = malignant >= 0.5

    return PredictionResponse(
        prediction="Malignant" if is_malignant else "Benign",
        confidence=malignant if is_malignant else benign,
        probability_benign=benign,
        probability_malignant=malignant,
        features_used=len(model.columns),
    )
