# MLflow End-to-End Training Pipeline

An end-to-end ML training pipeline with experiment tracking, model registry, and automated production promotion using MLflow, Docker, and GitHub Actions.

## Architecture
Fraud Dataset → Train 3 Models → MLflow Experiment Tracking → Model Registry → Auto-Promote Best to Production

**Stack:** MLflow · scikit-learn · XGBoost · PostgreSQL · MinIO · Docker · GitHub Actions

## Features

- Trains 3 models: Logistic Regression, Random Forest, XGBoost
- Tracks metrics (accuracy, precision, recall, F1) per run in MLflow
- Registers all models in MLflow Model Registry
- Auto-promotes the best F1 model to Production
- Skips promotion if new model doesn't beat current Production
- Dockerized MLflow server with PostgreSQL backend + MinIO artifact store
- GitHub Actions CI/CD retrains on every push to `main`

## Results

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 99.50% | 97.49% |
| Random Forest | 100% | 100% |
| XGBoost | 100% | 100% |

**Promoted to Production:** XGBoost v3 (F1: 1.0000)

## Screenshots

**Experiments — all 3 runs tracked:**
![MLflow Experiments](screenshots/Screenshot%202026-06-03%20103050.png)

**Model Registry — fraud-detector v3 in Production:**
![MLflow Model Registry](screenshots/Screenshot%202026-06-03%20103140.png)

## Quick Start

```bash
# Start MLflow tracking server
docker-compose up -d

# Activate environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Set MinIO credentials
export MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
export AWS_ACCESS_KEY_ID=minioadmin
export AWS_SECRET_ACCESS_KEY=minioadmin123

# Run full pipeline
python retrain.py

# Open MLflow UI
open http://localhost:5000
```

## Project Structure
mlflow-pipeline/
├── train.py              # Train all 3 models, log to MLflow
├── promote.py            # Compare runs, promote best to Production
├── retrain.py            # Orchestrator: train + promote
├── docker-compose.yml    # MLflow + PostgreSQL + MinIO
├── Dockerfile            # Training environment
├── requirements.txt
├── data/
│   └── generate_data.py  # Synthetic fraud dataset (5000 rows, 10% fraud)
└── .github/workflows/
└── retrain.yml       # GitHub Actions CI/CD

## CI/CD

Every push to `main` triggers GitHub Actions to retrain all models and auto-promote the best performer to Production.