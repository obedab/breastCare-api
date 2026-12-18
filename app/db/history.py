"""Prediction history, stored in one SQLite table."""

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from app.core.config import settings
from app.schemas.history import HistoryDetail, HistoryItem, HistoryPage, HistoryStats
from app.schemas.prediction import Prediction, QuickFeatures

logger = logging.getLogger(__name__)


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Open the database, save the changes if all went well, and always close it."""
    connection = sqlite3.connect(settings.database_path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def create_table() -> None:
    with _connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                probability_benign REAL NOT NULL,
                probability_malignant REAL NOT NULL,
                features TEXT NOT NULL,
                patient_id TEXT
            )
        """)
        # Databases made before the patient ID existed get the new column
        columns = {row["name"] for row in db.execute("PRAGMA table_info(predictions)")}
        if "patient_id" not in columns:
            db.execute("ALTER TABLE predictions ADD COLUMN patient_id TEXT")


def save(
    source: str,
    tumors: list[QuickFeatures],
    predictions: list[Prediction],
    patient_ids: list[str | None] | None = None,
) -> list[int] | None:
    """Save predictions and return their ids. A failure must not hide the result."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    patient_ids = patient_ids or [None] * len(tumors)
    try:
        with _connect() as db:
            return [
                db.execute(
                    """
                    INSERT INTO predictions (
                        created_at, source, prediction, confidence,
                        probability_benign, probability_malignant, features,
                        patient_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now, source, result.prediction, result.confidence,
                        result.probability_benign, result.probability_malignant,
                        tumor.model_dump_json(exclude={"patient_id"}),
                        patient_id,
                    ),
                ).lastrowid
                for tumor, result, patient_id in zip(tumors, predictions, patient_ids)
            ]
    except sqlite3.Error:
        logger.exception("Could not save the prediction history")
        return None


def find(
    prediction: str | None,
    source: str | None,
    patient: str | None,
    limit: int,
    offset: int,
) -> HistoryPage:
    """Return one page, newest first. A filter set to None matches everything.

    patient matches any part of the patient ID, ignoring upper and lower case.
    """
    where = (
        "WHERE prediction = ifnull(?, prediction) AND source = ifnull(?, source) "
        "AND instr(lower(ifnull(patient_id, '')), lower(ifnull(?, ''))) > 0"
    )
    filters = (prediction, source, patient)
    with _connect() as db:
        [total] = db.execute(
            f"SELECT count(*) FROM predictions {where}", filters
        ).fetchone()
        rows = db.execute(
            f"SELECT * FROM predictions {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            (*filters, limit, offset),
        ).fetchall()
    return HistoryPage(total=total, items=[HistoryItem(**row) for row in rows])


def get(record_id: int) -> HistoryDetail | None:
    with _connect() as db:
        row = db.execute(
            "SELECT * FROM predictions WHERE id = ?", (record_id,)
        ).fetchone()
    if row is None:
        return None
    return HistoryDetail(**{**row, "features": json.loads(row["features"])})


def count() -> HistoryStats:
    with _connect() as db:
        counts = dict(
            db.execute("SELECT prediction, count(*) FROM predictions GROUP BY prediction")
            .fetchall()
        )
    benign, malignant = counts.get("Benign", 0), counts.get("Malignant", 0)
    return HistoryStats(total=benign + malignant, benign=benign, malignant=malignant)


def delete(record_id: int) -> bool:
    """Return False if there was no such record."""
    with _connect() as db:
        cursor = db.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
    return cursor.rowcount == 1


def delete_all() -> None:
    with _connect() as db:
        db.execute("DELETE FROM predictions")
