"""Shape of models/breastcare_metrics.json, which train.py writes."""

from pydantic import BaseModel

from app.schemas.health import ModelStatus


class Scores(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


class ConfusionMatrix(BaseModel):
    true_benign: int
    false_malignant: int
    false_benign: int
    true_malignant: int


class RocPoint(BaseModel):
    fpr: float
    tpr: float


class TestScores(Scores):
    confusion_matrix: ConfusionMatrix
    roc_curve: list[RocPoint]


class ModelReport(BaseModel):
    name: str
    best_settings: dict[str, str | int | float | None]
    cross_validation: Scores
    test: TestScores


class ModelComparison(BaseModel):
    features: int
    selected_model: str
    models: list[ModelReport]

    def selected(self) -> ModelReport:
        return next(m for m in self.models if m.name == self.selected_model)


class DatasetInfo(BaseModel):
    source: str
    rows: int
    benign: int
    malignant: int
    train_rows: int
    test_rows: int


class InsightsResponse(BaseModel):
    trained_at: str
    scikit_learn_version: str
    dataset: DatasetInfo
    full: ModelComparison
    quick: ModelComparison


class ModelSummary(BaseModel):
    status: ModelStatus
    name: str
    features: int
    test_accuracy: float
    test_recall: float


class ModelInfoResponse(BaseModel):
    trained_at: str
    full: ModelSummary
    quick: ModelSummary
