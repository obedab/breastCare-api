from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

DISCLAIMER = (
    "Experimental machine-learning output for education only. "
    "It is not a medical diagnosis."
)

# Sizes must be above 0. Other measurements can really be 0 in the dataset.
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
PatientId = Annotated[
    str | None,
    StringConstraints(strip_whitespace=True, max_length=64),
    Field(description="Hospital case or sample number. Never the patient's name."),
]

# First row of the Diagnostic dataset. Swagger pre-fills its form with it.
EXAMPLE = {
    "radius_mean": 17.99, "texture_mean": 10.38, "perimeter_mean": 122.8,
    "area_mean": 1001.0, "smoothness_mean": 0.1184, "compactness_mean": 0.2776,
    "concavity_mean": 0.3001, "concave_points_mean": 0.1471,
    "symmetry_mean": 0.2419, "fractal_dimension_mean": 0.07871,
    "radius_se": 1.095, "texture_se": 0.9053, "perimeter_se": 8.589,
    "area_se": 153.4, "smoothness_se": 0.006399, "compactness_se": 0.04904,
    "concavity_se": 0.05373, "concave_points_se": 0.01587,
    "symmetry_se": 0.03003, "fractal_dimension_se": 0.006193,
    "radius_worst": 25.38, "texture_worst": 17.33, "perimeter_worst": 184.6,
    "area_worst": 2019.0, "smoothness_worst": 0.1622, "compactness_worst": 0.6656,
    "concavity_worst": 0.7119, "concave_points_worst": 0.2654,
    "symmetry_worst": 0.4601, "fractal_dimension_worst": 0.1189,
}

# The values shown in the dashboard design
QUICK_EXAMPLE = {
    "radius_mean": 14.32, "texture_mean": 19.25, "perimeter_mean": 92.41,
    "area_mean": 642.0, "smoothness_mean": 0.10, "compactness_mean": 0.12,
    "concavity_mean": 0.08, "concave_points_mean": 0.05,
    "symmetry_mean": 0.18, "fractal_dimension_mean": 0.06,
}


class QuickFeatures(BaseModel):
    """The 10 average measurements used by Quick Input."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": QUICK_EXAMPLE}
    )

    # Average over the cell nuclei in the image
    radius_mean: Positive
    texture_mean: Positive
    perimeter_mean: Positive
    area_mean: Positive
    smoothness_mean: NonNegative
    compactness_mean: NonNegative
    concavity_mean: NonNegative
    concave_points_mean: NonNegative
    symmetry_mean: NonNegative
    fractal_dimension_mean: NonNegative


class TumorFeatures(QuickFeatures):
    """All 30 measurements: the 10 above, then these 20, in dataset order."""

    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE})

    # Standard error
    radius_se: NonNegative
    texture_se: NonNegative
    perimeter_se: NonNegative
    area_se: NonNegative
    smoothness_se: NonNegative
    compactness_se: NonNegative
    concavity_se: NonNegative
    concave_points_se: NonNegative
    symmetry_se: NonNegative
    fractal_dimension_se: NonNegative

    # "Worst": mean of the three largest values
    radius_worst: Positive
    texture_worst: Positive
    perimeter_worst: Positive
    area_worst: Positive
    smoothness_worst: NonNegative
    compactness_worst: NonNegative
    concavity_worst: NonNegative
    concave_points_worst: NonNegative
    symmetry_worst: NonNegative
    fractal_dimension_worst: NonNegative


class QuickRequest(QuickFeatures):
    patient_id: PatientId = None


class TumorRequest(TumorFeatures):
    patient_id: PatientId = None


class Prediction(BaseModel):
    prediction: Literal["Benign", "Malignant"]
    confidence: float = Field(description="Model probability of the predicted class")
    probability_benign: float
    probability_malignant: float


class PredictionResponse(Prediction):
    id: int | None = Field(description="History id, or null if saving failed")
    patient_id: str | None = None
    features_used: int = Field(description="30 for the full model, 10 for quick")
    disclaimer: str = DISCLAIMER


class RowPrediction(Prediction):
    row: int = Field(description="1 is the first row under the header")
    patient_id: str | None = Field(
        default=None, description="From the patient ID column of the file, if any"
    )


class RowError(BaseModel):
    row: int
    patient_id: str | None = None
    problems: list[str]


class BatchResponse(BaseModel):
    total: int = Field(description="Rows in the file, including rows with errors")
    benign: int
    malignant: int
    results: list[RowPrediction]
    errors: list[RowError]
    disclaimer: str = DISCLAIMER
