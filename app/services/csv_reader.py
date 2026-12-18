import io
from dataclasses import dataclass

import pandas as pd
from pydantic import ValidationError

from app.ml.loader import FEATURE_NAMES, api_name
from app.schemas.prediction import RowError, TumorFeatures

MAX_BYTES = 2_000_000
MAX_ROWS = 1000
MAX_ID_LENGTH = 64

# Column names accepted for the patient ID, in order of preference
ID_COLUMNS = (
    "patient_id",
    "patient",
    "case_id",
    "case",
    "sample_id",
    "sample",
    "mrn",
    "id",
)


class InvalidCsvError(Exception):
    """The whole file is unusable. The message is safe to show to the user."""


@dataclass
class CsvRow:
    row: int  # 1 is the first row under the header
    patient_id: str | None
    tumor: TumorFeatures


def read_tumors(content: bytes) -> tuple[list[CsvRow], list[RowError]]:
    """Return the valid rows, and the problems in the other rows."""
    table, patient_ids = _read_table(content)
    rows, errors = [], []

    for number, (patient_id, values) in enumerate(
        zip(patient_ids, table.to_dict("records")), start=1
    ):
        try:
            rows.append(CsvRow(number, patient_id, TumorFeatures(**values)))
        except ValidationError as error:
            problems = [f"{e['loc'][0]}: {e['msg']}" for e in error.errors()]
            errors.append(
                RowError(row=number, patient_id=patient_id, problems=problems)
            )
    return rows, errors


def _read_table(content: bytes) -> tuple[pd.DataFrame, list[str | None]]:
    """Read every column as text, so each value is checked by TumorFeatures."""
    try:
        # utf-8-sig also accepts files saved by Excel
        table = pd.read_csv(
            io.BytesIO(content),
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            index_col=False,
        )
    except (ValueError, pd.errors.ParserError) as error:
        raise InvalidCsvError("This file is not a readable CSV file.") from error

    table.columns = [api_name(column).replace("-", "_") for column in table.columns]
    missing = [name for name in FEATURE_NAMES if name not in table.columns]
    if missing:
        raise InvalidCsvError(f"Missing columns: {', '.join(missing)}")
    if table.columns.duplicated().any():
        raise InvalidCsvError("Two columns have the same name.")
    if table.empty:
        raise InvalidCsvError("The file has no rows.")
    if len(table) > MAX_ROWS:
        raise InvalidCsvError(f"The file has more than {MAX_ROWS} rows.")

    # Other extra columns, such as diagnosis, are ignored
    return table[FEATURE_NAMES], _patient_ids(table)


def _patient_ids(table: pd.DataFrame) -> list[str | None]:
    """The patient ID of each row, or None when the file has no ID column."""
    column = _id_column(list(table.columns))
    if column is None:
        return [None] * len(table)
    return [value.strip()[:MAX_ID_LENGTH] or None for value in table[column]]


def _id_column(columns: list[str]) -> str | None:
    """A column with a known ID name, otherwise the first column if it holds no data."""
    for name in ID_COLUMNS:
        if name in columns:
            return name
    first = columns[0]
    if first in FEATURE_NAMES or first == "diagnosis" or first.startswith("unnamed"):
        return None
    return first
