from app.ml.loader import LoadedModel, to_model_input
from app.schemas.prediction import Prediction, QuickFeatures


def predict_many(
    model: LoadedModel, tumors: list[QuickFeatures]
) -> list[Prediction]:
    """Run the trained pipeline once on all the given tumors."""
    if not tumors:
        return []
    probabilities = model.pipeline.predict_proba(to_model_input(model, tumors))
    return [_to_prediction(float(row[model.malignant_index])) for row in probabilities]


def _to_prediction(malignant: float) -> Prediction:
    benign = 1 - malignant
    is_malignant = malignant >= 0.5
    return Prediction(
        prediction="Malignant" if is_malignant else "Benign",
        confidence=malignant if is_malignant else benign,
        probability_benign=benign,
        probability_malignant=malignant,
    )
