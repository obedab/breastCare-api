# BreastCare API

FastAPI backend that classifies breast tumors as benign or malignant from the
measurements of the Wisconsin Diagnostic dataset.

**Educational prototype. Its predictions are not a medical diagnosis.**

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run

    uvicorn app.main:app --reload

Interactive documentation: http://127.0.0.1:8000/docs

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /api/health | API and model status |
| GET | /api/model-info | Summary of both models |
| GET | /api/insights | Full evaluation results |
| POST | /api/predict | Prediction from 30 measurements |
| POST | /api/predict/quick | Prediction from 10 measurements |
| POST | /api/predict/batch | Predictions for a CSV file |
| GET, DELETE | /api/history | List or clear past predictions |
| GET | /api/history/stats | Number of saved predictions |
| GET, DELETE | /api/history/{id} | Show or delete one prediction |

## Test and train

    pytest
    python -m ml.training.train

Training writes both models and their metrics to `models/`.
Predictions are saved in `breastcare.db`, which is not committed to Git.
Any setting in `app/core/config.py` can be changed with a `BREASTCARE_` variable.
