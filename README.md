# 🛡️ Sentinel — Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![Status](https://img.shields.io/badge/Status-Working%20MVP-success)

An end-to-end machine learning system for identifying potentially fraudulent credit card transactions using imbalanced classification, anomaly detection, validation-based threshold selection, and an interactive FastAPI dashboard.

**Author:** [Jash Italiya](https://github.com/ItaliyaJash) · **Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Add your verified public deployment URL here: [Live Demo](https://credit-card-fraud-detection-ovc6.onrender.com)

> Educational portfolio project. Predictions are review signals, not confirmed fraud findings or production banking decisions. Use only public anonymized or synthetic data.

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Technology stack](#technology-stack)
- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Machine learning methodology](#machine-learning-methodology)
- [Model evaluation](#model-evaluation)
- [Project structure](#project-structure)
- [Installation and usage](#installation-and-usage)
- [API reference](#api-reference)
- [Dashboard](#dashboard)
- [Docker and cloud deployment](#docker-and-cloud-deployment)
- [Testing and troubleshooting](#testing-and-troubleshooting)
- [Limitations and future improvements](#limitations-and-future-improvements)
- [Acknowledgments](#acknowledgments)

## Overview

Credit card fraud is a challenging classification problem because fraudulent transactions represent a very small proportion of all transactions. A model that predicts every transaction as genuine can achieve deceptively high accuracy while detecting no fraud.

Sentinel addresses this problem by comparing multiple machine learning approaches, handling class imbalance during training, selecting a decision threshold on validation data, and serving the selected model through a browser-based dashboard and REST API.

## Features

- Exploratory data analysis and reproducible preprocessing notebooks.
- Chronological train, validation and test partitions to reduce temporal leakage.
- Comparison of supervised classifiers and an optional anomaly detection model.
- Class weighting and training-only SMOTE oversampling.
- Model selection using validation average precision and threshold selection with a target recall of 0.80 by default.
- Held-out test evaluation, precision-recall curves and confusion matrix.
- Saved model and configuration for consistent CLI and API inference.
- Responsive dashboard with single-transaction scoring, CSV batch analysis, risk scores, summary statistics and downloadable results.
- Interactive Swagger API documentation and model readiness endpoint.
- CSV validation, upload limits and error handling.

## Technology stack

| Layer | Technologies |
|---|---|
| Language | Python |
| Data processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost, imbalanced-learn |
| Experimentation | Jupyter Notebook |
| Model persistence | Joblib, JSON |
| Backend | FastAPI, Uvicorn, python-multipart |
| Frontend | HTML, CSS, JavaScript |
| Version control | Git, GitHub |
| Deployment (planned/optional) | Docker, Render |

## System architecture

```mermaid
flowchart TD
    A[Kaggle transaction dataset] --> B[Validate and sort by Time]
    B --> C[Training split]
    B --> D[Validation split]
    B --> E[Held-out test split]
    C --> F[Train candidate models]
    F --> G[Compare validation average precision]
    D --> G
    G --> H[Select model and threshold]
    H --> I[Final test evaluation]
    E --> I
    H --> J[Joblib model and JSON configuration]
    J --> K[Shared prediction pipeline]
    K --> L[FastAPI REST API]
    K --> M[CLI batch prediction]
    L --> N[Interactive dashboard]
```

## Dataset

The public [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains anonymized transactions made by European cardholders in September 2013 over two days.

| Property | Value |
|---|---:|
| Transactions | 284,807 |
| Genuine transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud prevalence | Approximately 0.173% |
| Input features | 30 |
| Target | `Class` |

| Column | Description |
|---|---|
| `Time` | Seconds elapsed since the first recorded transaction |
| `V1`–`V28` | Anonymized PCA-transformed numerical features |
| `Amount` | Transaction amount |
| `Class` | 0 = genuine, 1 = fraud |

The original dataset is not bundled with the repository. Download `creditcard.csv` from Kaggle and place it in `data/raw/creditcard.csv`. Follow the dataset provider's terms when using or redistributing data.

## Machine learning methodology

### 1. Exploratory analysis and preprocessing

Inspect class distribution, feature distributions, missing values, duplicate rows and correlations. The preprocessing script validates numeric features and binary labels, reports exact duplicates (retaining them), and sorts transactions by `Time` before splitting.

| Partition | Default fraction | Purpose |
|---|---:|---|
| Training | 70% | Fit estimators and preprocessing |
| Validation | 15% | Compare models and select threshold |
| Test | 15% | Final evaluation only |

Scaling is fitted inside applicable training pipelines. SMOTE is never applied to validation or test data. Chronological splitting reduces temporal leakage but does not guarantee independence between related or duplicate transactions.

### 2. Candidate models

| Model | Approach |
|---|---|
| Dummy Classifier | Majority-class baseline |
| Logistic Regression | StandardScaler and balanced class weights |
| Random Forest | Balanced bootstrap class weights |
| XGBoost | Gradient boosting with positive-class weighting (optional) |
| Logistic Regression + SMOTE | Scaling and minority oversampling inside the training pipeline (optional) |
| Isolation Forest | Anomaly detection fitted on genuine training rows (optional) |

### 3. Model selection and inference

The evaluation script compares candidate models using validation average precision, then chooses a threshold using the validation precision-recall trade-off. The default target recall is 0.80; it is a goal, not a guaranteed achieved recall. The held-out test split is used to report final performance, not to tune the threshold.

The selected estimator and its decision policy are persisted as:

- `models/selected_model.joblib`
- `models/selected_model_config.json`

Both the CLI and FastAPI use the same feature schema and scoring logic. A score at or above the saved threshold is flagged for review. Scores are not necessarily calibrated probabilities; Isolation Forest uses an anomaly score.

## Model evaluation

Because the dataset is highly imbalanced, average precision, precision, recall, F1 and the confusion matrix are more informative than accuracy alone.

| Metric | Held-out test result |
|---|---|
| Selected model | _Insert actual selected model_ |
| Decision threshold | _Insert actual threshold_ |
| Accuracy | _Pending insertion_ |
| Precision | _Pending insertion_ |
| Recall | _Pending insertion_ |
| F1 score | _Pending insertion_ |
| Average precision (AP) | _Pending insertion_ |
| ROC-AUC | _Pending insertion_ |
| False positives | _Pending insertion_ |
| False negatives | _Pending insertion_ |

Generate or inspect the actual results:

```powershell
python src/evaluate.py
Get-Content reports/test_metrics.json
Import-Csv reports/validation_model_comparison.csv | Format-Table
```

Generated evaluation artifacts:

- [Validation model comparison](reports/validation_model_comparison.csv)
- [Test metrics](reports/test_metrics.json)
- [Validation precision-recall curves](reports/figures/validation_precision_recall_curves.png)
- [Test confusion matrix](reports/figures/test_confusion_matrix.png)

<!-- Once figures are committed, uncomment these lines:
![Validation precision-recall curves](reports/figures/validation_precision_recall_curves.png)
![Test confusion matrix](reports/figures/test_confusion_matrix.png)
-->

Synthetic test batches verify application functionality, not real-world model accuracy.

## Project structure

```text
Credit-Card-Fraud-Detection/
├── app/
│   └── main.py                         # FastAPI and embedded dashboard
├── data/
│   ├── raw/creditcard.csv               # Download separately
│   ├── processed/                      # Generated train/valid/test CSVs
│   └── new_transactions.csv             # Optional demo input
├── models/
│   ├── selected_model.joblib            # Generated estimator
│   ├── selected_model_config.json       # Feature schema and threshold
│   └── training_metadata.json           # Generated training metadata
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── reports/
│   ├── figures/
│   ├── validation_model_comparison.csv
│   └── test_metrics.json
├── requirements.txt
├── .gitignore
└── README.md
```

Optional deployment files: `Dockerfile`, `.dockerignore`. Generated artifacts may not be present in a fresh clone.

## Installation and usage

### Prerequisites

Python (preferably the same version used for training), Git and pip. Docker Desktop is optional for containerized deployment.

### 1. Clone and install

```powershell
git clone https://github.com/ItaliyaJash/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install python-multipart
```

On Linux/macOS, activate with `source .venv/bin/activate`. Ensure requirements include FastAPI, Uvicorn, python-multipart, NumPy, Pandas, SciPy, scikit-learn, joblib, matplotlib and any libraries required by the selected model (including XGBoost or imbalanced-learn where applicable). Use matching dependency versions for persisted models.

### 2. Prepare data and train

Download the dataset to `data/raw/creditcard.csv`, then run from the repository root:

```powershell
python src/preprocessing.py
python src/train.py
python src/evaluate.py
```

If compatible selected model artifacts are already available, these training steps can be skipped for inference.

### 3. Start the application

```powershell
python -m uvicorn app.main:app --reload
```

| Page | URL |
|---|---|
| Dashboard | http://127.0.0.1:8000/ |
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| Model readiness | http://127.0.0.1:8000/api/health |

Restart the server after replacing model artifacts because the model is cached per server process.

### 4. Run CLI batch prediction

Create a small demo CSV from public dataset rows (for functional testing only):

```powershell
python -c "import pandas as pd; d=pd.read_csv('data/raw/creditcard.csv'); d.drop(columns=['Class']).tail(5).to_csv('data/new_transactions.csv',index=False)"
python src/predict.py --input data/new_transactions.csv --output reports/predictions.csv
```

The output includes `risk_score`, `prediction` and `prediction_label`. The input must contain all 30 numerical features; `Class` is not required.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Browser dashboard |
| GET | `/api/health` | Model loading status |
| GET | `/api/model-info` | Model name, threshold and feature schema |
| GET | `/api/template` | Download CSV template |
| POST | `/api/predict` | Score one JSON transaction |
| POST | `/api/predict/batch` | Score CSV uploaded as multipart field `file` |
| GET | `/docs` | Swagger UI |

### Single transaction example (PowerShell)

```powershell
$base = 'http://127.0.0.1:8000'
$transaction = @{ Time = 0; Amount = 100 }
1..28 | ForEach-Object { $transaction["V$_"] = 0.0 }
Invoke-RestMethod -Method Post -Uri "$base/api/predict" `
  -ContentType 'application/json' -Body ($transaction | ConvertTo-Json)
```

This all-zero PCA example is a synthetic schema test, not a realistic transaction. The response includes `prediction`, `prediction_label`, `risk_score`, `threshold`, `selected_model`, `score_semantics` and `message`.

### Batch prediction example

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/predict/batch" -F "file=@data/new_transactions.csv"
```

The response includes transaction counts, flagged rate, threshold, model information and per-row results. The application enforces a 25 MB CSV upload limit and 10,000 rows per batch. Uploads are processed in memory by application logic; no permanent transaction storage is implemented.

## Dashboard

The Sentinel interface supports single prediction, CSV upload, model information, batch summary and result export. No separate frontend build is required; the HTML, CSS and JavaScript are served by FastAPI.

<!-- Capture actual screenshots and save them in docs/images/ before uncommenting:
![Sentinel dashboard](docs/images/dashboard.png)
![Batch analysis](docs/images/batch-analysis.png)
-->

## Docker and cloud deployment

The following is an optional deployment recipe; it does not imply that a public service has already been deployed.

Create a `Dockerfile` in the project root (replace Python 3.13 with your training environment's major/minor version):

```dockerfile
FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt && pip install python-multipart
COPY app/ app/
COPY src/ src/
COPY models/selected_model.joblib models/selected_model.joblib
COPY models/selected_model_config.json models/selected_model_config.json
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
```

Ensure `requirements.txt` is Linux-compatible and pins model dependencies to compatible versions. Exclude `.venv`, `.git`, raw/processed datasets, credentials and caches in `.dockerignore`; retain the selected model artifacts.

```powershell
docker build -t fraud-detection .
docker run --rm -p 8000:8000 fraud-detection
```

Open http://localhost:8000 and test predictions.

### Deploy to Render

1. Push the application, Dockerfile, dependencies and compatible selected model artifacts to GitHub (never commit secrets or unnecessary raw datasets).
2. Open [Render Dashboard](https://dashboard.render.com/) and create a Web Service linked to the repository.
3. Choose Docker runtime, the `main` branch and the root Dockerfile. Select an instance that can accommodate model memory and request sizes.
4. Deploy and inspect build/runtime logs. The Docker command binds to Render's assigned `PORT`.
5. Verify `/api/health` returns `model_loaded: true` and test single and batch inference on the public URL. The existing health endpoint can return HTTP 200 even when loading fails, so inspect the JSON; for platform readiness checks, implement an endpoint returning HTTP 503 when the model is unavailable.
6. Add the verified public URL to this README. Enable automatic deployment if desired.

See [Render Docker documentation](https://render.com/docs/docker) and [pricing](https://render.com/pricing). Free-tier availability and resource limits may change. Large model files may require external artifact storage rather than regular Git.

## Testing and troubleshooting

Manual smoke-test checklist:

- [ ] Model readiness returns `model_loaded: true`.
- [ ] Single prediction accepts all required numeric features.
- [ ] Batch CSV returns one prediction per input row.
- [ ] Missing features, invalid values and oversized batches are rejected.
- [ ] CLI and API classifications agree for identical input.
- [ ] Held-out evaluation reports are generated.
- [ ] Docker and public deployment pass the same checks, if applicable.

| Problem | Suggested fix |
|---|---|
| Missing dataset | Place `creditcard.csv` under `data/raw/` |
| Missing selected model | Run preprocessing, training and evaluation |
| Missing prediction CSV | Create a demo CSV or provide the correct path |
| Model deserialization error | Match Python and ML library versions; load only trusted Joblib files |
| HTTP 422 | Check required features and numeric values |
| HTTP 413 | Reduce CSV size or row count |
| Cloud port error | Bind to `0.0.0.0` and use `$PORT` |
| Out of memory | Reduce batch size, model size or use a larger instance |

## Limitations and future improvements

The dataset is historical, anonymized and limited to two days; it cannot represent all present-day fraud patterns. PCA features do not directly explain merchant or cardholder behavior. False positives and false negatives remain possible, and scores should not be interpreted as calibrated probabilities without validation. The demo is not a secure production payment system.

Potential next steps:

- Automated unit, integration and API tests with pytest and GitHub Actions.
- Probability calibration and cost-sensitive threshold selection.
- Model explainability, drift detection and experiment tracking.
- Authentication, rate limiting and stricter request resource limits for public hosting.
- Model versioning, monitoring and controlled retraining.

## Acknowledgments

- [ULB Machine Learning Group / Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [scikit-learn](https://scikit-learn.org/), [imbalanced-learn](https://imbalanced-learn.org/) and [XGBoost](https://xgboost.readthedocs.io/)
- [FastAPI](https://fastapi.tiangolo.com/) and [Uvicorn](https://www.uvicorn.org/)

## Author

**Jash Italiya** — Information Technology student interested in machine learning and software engineering.

[GitHub — ItaliyaJash](https://github.com/ItaliyaJash)

## License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 Jash Italiya.

The dataset and third-party libraries retain their respective licenses and terms.

