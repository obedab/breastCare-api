from typing import Literal

from pydantic import BaseModel

from app.schemas.prediction import Prediction

Source = Literal["quick", "advanced", "csv"]


class HistoryItem(Prediction):
    id: int
    created_at: str
    source: Source
    patient_id: str | None = None


class HistoryDetail(HistoryItem):
    features: dict[str, float]


class HistoryPage(BaseModel):
    total: int
    items: list[HistoryItem]


class HistoryStats(BaseModel):
    total: int
    benign: int
    malignant: int
