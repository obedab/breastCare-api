"""Temporary model for tests and development, until the team's model arrives.

It is trained on scikit-learn's copy of the Wisconsin Diagnostic dataset.
Create the file with: python -m tests.dev_model
"""

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import BASE_DIR
from app.ml.loader import FEATURE_NAMES


def csv_columns() -> list[str]:
    """Column names as the CSV file spells them."""
    return [name.replace("concave_points", "concave points") for name in FEATURE_NAMES]


def build_dev_model(feature_count: int = 30) -> Pipeline:
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X.columns = csv_columns()
    y = y.map({0: "M", 1: "B"})  # 0 is malignant in scikit-learn's copy
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(
        X.iloc[:, :feature_count], y
    )


if __name__ == "__main__":
    path = BASE_DIR / "models" / "dev_model.joblib"
    joblib.dump(build_dev_model(), path)
    print(f"Saved {path}")
