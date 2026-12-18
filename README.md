# BreastCare API

Clinical decision-support API that classifies breast tumors as **benign** or **malignant** from
the cell measurements of a fine needle aspiration (FNA) sample. It serves the trained models,
the evaluation results, the prediction history and the user accounts of BreastCare.

> This prediction is intended to support clinical decision-making and does not replace
> professional diagnosis.

The web interface is in [BreastCare UI](https://github.com/obedab/BreastCare-UI).

## Features

- Prediction from 30 measurements (Support Vector Machine) or 10 measurements (Random Forest)
- CSV upload of up to 1,000 patients, with a check of every row and the patient ID of each result
- Prediction history in SQLite: who made each prediction, patient ID search and filters
- User accounts: sign-up, sign-in, sign-out, sessions of 12 hours
- Model comparison, ROC curves and confusion matrices from the real test results
- Every input is validated; errors never repeat the values that were sent

## The models

Trained by `ml/training/train.py` on the Wisconsin Diagnostic Breast Cancer dataset:
569 patients (357 benign, 212 malignant), split 80/20 with the same class balance
(455 for training, 114 for testing). Logistic Regression, Support Vector Machine and
Random Forest were tuned with 5-fold cross-validation and chosen by **malignant recall**,
the share of cancers found.

| Model    | Input                | Algorithm              | Test accuracy | Precision | Recall | ROC AUC |
| -------- | -------------------- | ---------------------- | ------------- | --------- | ------ | ------- |
| Advanced | 30 measurements      | Support Vector Machine | 97.4%         | 100%      | 92.9%  | 0.993   |
| Quick    | 10 mean measurements | Random Forest          | 94.7%         | 92.9%     | 92.9%  | 0.987   |

The Advanced model missed 3 of the 42 cancers in the test set and raised no false alarm.
Models are chosen on the cross-validation results, never on the test set, so the test set stays
an honest check of how they work on new patients.
The exact numbers of every model are in `models/breastcare_metrics.json` and on the Insights page.

## Requirements

- Python 3.12 or newer
- The model files in `models/` (made by the training script, see below)

## Setup

```bash
git clone https://github.com/obedab/breastCare-api.git
cd breastCare-api
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train the models

```bash
python ml/training/train.py
```

This saves `breastcare_pipeline.joblib`, `breastcare_quick_pipeline.joblib` and
`breastcare_metrics.json` in `models/`. It uses `ml/data/Breast_cancer_dataset.csv` if it
exists, otherwise the copy of the same dataset that comes with scikit-learn.

Only load model files made by your own team: a joblib file can run code when it is loaded.

## Run

```bash
uvicorn app.main:app --reload
```

- API: http://127.0.0.1:8000
- Interactive documentation (Swagger): http://127.0.0.1:8000/docs

The database `breastcare.db` is created on the first start. Databases made by earlier
versions are upgraded automatically.

## Endpoints

All paths start with `/api`. Every endpoint except health and sign-up/sign-in needs the header
`Authorization: Bearer <token>`, with the token returned by sign-up or sign-in.

| Method | Path             | Sign-in | What it does                                                 |
| ------ | ---------------- | ------- | ------------------------------------------------------------ |
| GET    | `/health`        | no      | API and model status                                         |
| POST   | `/auth/signup`   | no      | Create an account (name, email, institution, role, password) |
| POST   | `/auth/login`    | no      | Sign in, returns a token                                     |
| GET    | `/auth/me`       | yes     | The signed-in user                                           |
| POST   | `/auth/logout`   | yes     | End the session                                              |
| POST   | `/predict`       | yes     | Prediction from 30 measurements, optional `patient_id`       |
| POST   | `/predict/quick` | yes     | Prediction from 10 measurements, optional `patient_id`       |
| POST   | `/predict/batch` | yes     | Predictions for every row of a CSV file                      |
| GET    | `/model-info`    | yes     | The two models and their test results                        |
| GET    | `/insights`      | yes     | Comparison of all trained models                             |
| GET    | `/history`       | yes     | Saved predictions: filters, `patient` search, `mine=true`    |
| GET    | `/history/stats` | yes     | Number of benign and malignant predictions                   |
| GET    | `/history/{id}`  | yes     | One prediction with its measurements and who made it         |
| DELETE | `/history/{id}`  | yes     | Delete one of your own predictions                           |
| DELETE | `/history`       | yes     | Delete all your own predictions                              |

## CSV format

One row per patient, with a header row: the 30 measurement columns (such as `radius_mean`,
`texture_se`, `concave points_worst`) and, recommended, a patient ID column named `patient_id`,
`case`, `sample_id`, `MRN` or `id`. Other columns, such as `diagnosis`, are ignored. Rows with
missing or invalid values are reported and skipped; the other rows are still predicted.
Limits: 1,000 rows and 2 MB.

## Configuration

Every setting can be changed with an environment variable or a `.env` file:

| Variable                      | Default                                   | Meaning                             |
| ----------------------------- | ----------------------------------------- | ----------------------------------- |
| `BREASTCARE_DATABASE_PATH`    | `breastcare.db`                           | SQLite database file                |
| `BREASTCARE_SESSION_HOURS`    | `12`                                      | How long a sign-in lasts            |
| `BREASTCARE_CORS_ORIGINS`     | `["http://localhost:5173"]`               | Addresses of the UI allowed to call |
| `BREASTCARE_MODEL_PATH`       | `models/breastcare_pipeline.joblib`       | Advanced model                      |
| `BREASTCARE_QUICK_MODEL_PATH` | `models/breastcare_quick_pipeline.joblib` | Quick model                         |
| `BREASTCARE_LOG_LEVEL`        | `INFO`                                    | Logging level                       |

## Security

- Passwords are hashed with scrypt and a random salt; they are never stored or logged.
- Only a SHA-256 digest of each sign-in token is stored, so a copy of the database cannot be
  used to sign in.
- A wrong password and an unknown email give the same answer, so accounts cannot be guessed.
- Users can delete only their own predictions.
- Use the hospital case or sample number as patient ID, never the patient's name.

## Tests and code style

```bash
pip install ruff  # once, for formatting
pytest          # 68 tests, run on temporary models and databases
ruff format .   # format the code (checked before every commit)
ruff check .    # lint
```

## Project structure

```text
app/
  api/        endpoints: auth, health, predict, insights, history
  core/       settings and security (passwords, tokens)
  db/         SQLite: users and sessions, prediction history
  ml/         loading the models and building their input
  schemas/    request and response shapes (Pydantic)
  services/   prediction and CSV reading
  main.py     the FastAPI app
ml/training/  train.py: training and evaluation
models/       trained models and their metrics
tests/        pytest tests
```

## Limitations and future work

- The models were trained on one public dataset from one centre. Before clinical use they need
  validation on confirmed local cases, and hospital, ethics and regulatory approval.
- Anyone who can open the app can create an account. Approval of new accounts by an
  administrator, password reset and HTTPS hosting are needed before real use.
