"""Train, compare and save the two BreastCare models (30 and 10 features).

Run from the project root: python -m ml.training.train
"""

import json
from datetime import UTC, datetime

import joblib
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.core.config import BASE_DIR
from app.ml.loader import FEATURE_NAMES, QUICK_FEATURE_NAMES

CSV_PATH = BASE_DIR / "ml" / "data" / "Breast_cancer_dataset.csv"
MODELS_DIR = BASE_DIR / "models"

SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Labels stay "B" and "M", so every score must be told that "M" is the positive class
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label="M", zero_division=0),
    "recall": make_scorer(recall_score, pos_label="M"),
    "f1": make_scorer(f1_score, pos_label="M"),
    "roc_auc": "roc_auc",
}


def load_data() -> tuple[pd.DataFrame, pd.Series, str]:
    """Return the 30 features and the B/M labels, without the patient id."""
    columns = [name.replace("concave_points", "concave points") for name in FEATURE_NAMES]
    if CSV_PATH.is_file():
        data = pd.read_csv(CSV_PATH)
        return data[columns], data["diagnosis"], CSV_PATH.name

    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    X.columns = columns
    return X, y.map({0: "M", 1: "B"}), "scikit-learn copy of the Diagnostic dataset"


def tune(pipeline: Pipeline, grid: list[dict] | dict, X, y) -> GridSearchCV:
    """Try every combination and keep the one with the best malignant recall."""
    search = GridSearchCV(
        pipeline, grid, scoring=SCORING, refit="recall", cv=CV, n_jobs=-1,
        error_score="raise",
    )
    return search.fit(X, y)


def build_candidates(X, y) -> dict[str, tuple]:
    """Return {name: (model, best settings)} for the three models."""
    logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])

    svm = tune(
        Pipeline([("scaler", StandardScaler()), ("classifier", SVC())]),
        [
            {"classifier__kernel": ["linear"], "classifier__C": [0.1, 1, 10, 100]},
            {
                "classifier__kernel": ["rbf"],
                "classifier__C": [0.1, 1, 10, 100],
                "classifier__gamma": ["scale", "auto", 0.01, 0.001],
            },
        ],
        X, y,
    )
    # An SVM gives no probabilities by itself: calibration adds them
    calibrated_svm = CalibratedClassifierCV(svm.best_estimator_, cv=CV, ensemble=False)

    forest = tune(
        Pipeline([("classifier", RandomForestClassifier(random_state=SEED))]),
        {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 10, 20],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2],
            "classifier__max_features": ["sqrt", "log2"],
            "classifier__class_weight": [None, "balanced"],
        },
        X, y,
    )

    return {
        "Logistic Regression": (logistic, {}),
        "Support Vector Machine": (calibrated_svm, svm.best_params_),
        "Random Forest": (forest.best_estimator_, forest.best_params_),
    }


def cross_validation_scores(model, X, y) -> dict[str, float]:
    scores = cross_validate(model, X, y, cv=CV, scoring=SCORING, error_score="raise")
    return {name: float(scores[f"test_{name}"].mean()) for name in SCORING}


def test_scores(model, X, y) -> dict:
    """Score unseen data with the same 50% rule that the API uses."""
    probability = model.predict_proba(X)[:, list(model.classes_).index("M")]
    predicted = ["M" if p >= 0.5 else "B" for p in probability]
    (tn, fp), (fn, tp) = confusion_matrix(y, predicted, labels=["B", "M"]).tolist()
    fpr, tpr, _ = roc_curve(y, probability, pos_label="M")

    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, pos_label="M"),
        "recall": recall_score(y, predicted, pos_label="M"),
        "f1": f1_score(y, predicted, pos_label="M"),
        "roc_auc": roc_auc_score(y == "M", probability),
        "confusion_matrix": {
            "true_benign": tn, "false_malignant": fp,
            "false_benign": fn, "true_malignant": tp,
        },
        "roc_curve": [{"fpr": f, "tpr": t} for f, t in zip(fpr.tolist(), tpr.tolist())],
    }


def train_and_select(X_train, X_test, y_train, y_test) -> tuple[object, dict]:
    """Train the three models, then return the best one and all the scores."""
    models, results = {}, []
    for name, (model, settings) in build_candidates(X_train, y_train).items():
        cv_scores = cross_validation_scores(model, X_train, y_train)
        models[name] = model.fit(X_train, y_train)
        results.append({
            "name": name,
            "best_settings": {k.split("__")[1]: v for k, v in settings.items()},
            "cross_validation": cv_scores,
            "test": test_scores(model, X_test, y_test),
        })

    # Choose with cross-validation only. The test set must not influence the choice.
    best = max(
        results,
        key=lambda r: (r["cross_validation"]["recall"], r["cross_validation"]["roc_auc"]),
    )
    report = {
        "features": X_train.shape[1],
        "selected_model": best["name"],
        "models": results,
    }
    return models[best["name"]], report


def print_report(report: dict) -> None:
    for part in ("cross_validation", "test"):
        table = pd.DataFrame({r["name"]: r[part] for r in report["models"]}).T
        print(f"\n{part.replace('_', ' ').upper()}")
        print(table[list(SCORING)].astype(float).round(3).to_string())
    print(f"\nSelected: {report['selected_model']}")


def main() -> None:
    X, y, source = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    metrics = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "scikit_learn_version": sklearn.__version__,
        "dataset": {
            "source": source,
            "rows": len(X),
            "benign": int((y == "B").sum()),
            "malignant": int((y == "M").sum()),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
    }
    print(f"Data: {source}, {len(X)} rows")

    quick_count = len(QUICK_FEATURE_NAMES)  # the first 10 columns
    for key, count, filename in (
        ("full", len(FEATURE_NAMES), "breastcare_pipeline.joblib"),
        ("quick", quick_count, "breastcare_quick_pipeline.joblib"),
    ):
        print(f"\n=== {key.upper()} MODEL, {count} features (takes a few minutes) ===")
        model, metrics[key] = train_and_select(
            X_train.iloc[:, :count], X_test.iloc[:, :count], y_train, y_test
        )
        joblib.dump(model, MODELS_DIR / filename)
        print_report(metrics[key])

    path = MODELS_DIR / "breastcare_metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    print("\nSaved both models and their metrics in models/")


if __name__ == "__main__":
    main()
