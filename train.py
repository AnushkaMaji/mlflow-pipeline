import os
import subprocess
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

# ── Config ────────────────────────────────────────────────────────────────────
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT   = "fraud-detection"
MODEL_NAME   = "fraud-detector"
DATA_PATH    = "data/fraud_dataset.csv"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()

# ── Data ──────────────────────────────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print("Generating dataset...")
    subprocess.run(["python", "data/generate_data.py"], check=True)

df = pd.read_csv(DATA_PATH)
X = df.drop("label", axis=1)
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

# ── Models ────────────────────────────────────────────────────────────────────
models = {
    "logistic-regression": LogisticRegression(max_iter=1000, random_state=42),
    "random-forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "xgboost":             XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss"),
}

# ── Train + Log ───────────────────────────────────────────────────────────────
for model_name, model in models.items():
    print(f"\nTraining {model_name}...")
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        metrics = {
            "accuracy":  accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall":    recall_score(y_test, preds),
            "f1":        f1_score(y_test, preds),
        }

        mlflow.log_params({"model_type": model_name, "train_size": len(X_train), "test_size": len(X_test)})
        mlflow.log_metrics(metrics)

        # Log model to registry
        if model_name == "xgboost":
            mlflow.xgboost.log_model(model, artifact_path="model", registered_model_name=MODEL_NAME)
        else:
            mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name=MODEL_NAME)

        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")

print("\nAll models trained and logged to MLflow.")