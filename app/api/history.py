from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query, status

from app.db import history
from app.schemas.history import HistoryDetail, HistoryPage, HistoryStats, Source

router = APIRouter(prefix="/history", tags=["History"])

# SQLite cannot store a bigger whole number
RecordId = Annotated[int, Path(ge=1, le=2**63 - 1)]


@router.get("", response_model=HistoryPage)
def list_history(
    prediction: Literal["Benign", "Malignant"] | None = None,
    source: Source | None = None,
    patient: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> HistoryPage:
    """Past predictions, newest first. patient searches the patient IDs."""
    return history.find(prediction, source, patient or None, limit, offset)


@router.get("/stats", response_model=HistoryStats)
def history_stats() -> HistoryStats:
    """Number of saved predictions, for the dashboard."""
    return history.count()


@router.get("/{record_id}", response_model=HistoryDetail)
def get_record(record_id: RecordId) -> HistoryDetail:
    """One past prediction with the measurements that were entered."""
    record = history.get(record_id)
    if record is None:
        raise _not_found()
    return record


@router.delete("/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_record(record_id: RecordId) -> None:
    if not history.delete(record_id):
        raise _not_found()


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def clear_history() -> None:
    """Delete every saved prediction. This cannot be undone."""
    history.delete_all()


def _not_found() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "This prediction does not exist.")
