import io

import pandas as pd
from pydantic import ValidationError

from app.ml.loader import FEATURE_NAMES, api_name
from app.schemas.prediction import RowError, TumorFeatures

MAX_BYTES = 2_000_000
MAX_ROWS = 1000


class InvalidCsvError(Exception):
    """The whole file is unusable. The message is safe to show to the user."""


def read_tumors(content: bytes) -> tuple[dict[int, TumorFeatures], list[RowError]]:
    """Return the valid rows by row number, and the problems in the other rows."""
    table = _read_table(content)
    valid, errors = {}, []

    # Row 1 is the first row under the header
    for number, values in enumerate(table.to_dict("records"), start=1):
        try:
            valid[number] = TumorFeatures(**values)
        except ValidationError as error:
            problems = [f"{e['loc'][0]}: {e['msg']}" for e in error.errors()]
            errors.append(RowError(row=number, problems=problems))
    return valid, errors


def _read_table(content: bytes) -> pd.DataFrame:
    """Read the 30 columns as text, so each value is checked by TumorFeatures."""
    try:
        # utf-8-sig also accepts files saved by Excel
        table = pd.read_csv(
            io.BytesIO(content), dtype=str, keep_default_na=False,
            encoding="utf-8-sig", index_col=False,
        )
    except (ValueError, pd.errors.ParserError) as error:
        raise InvalidCsvError("This file is not a readable CSV file.") from error

    table.columns = [api_name(column) for column in table.columns]
    missing = [name for name in FEATURE_NAMES if name not in table.columns]
    if missing:
        raise InvalidCsvError(f"Missing columns: {', '.join(missing)}")
    if table.columns.duplicated().any():
        raise InvalidCsvError("Two columns have the same name.")
    if table.empty:
        raise InvalidCsvError("The file has no rows.")
    if len(table) > MAX_ROWS:
        raise InvalidCsvError(f"The file has more than {MAX_ROWS} rows.")

    # Extra columns such as id and diagnosis are ignored
    return table[FEATURE_NAMES]
