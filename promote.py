import os
import mlflow
from mlflow import MlflowClient

# ── Config ────────────────────────────────────────────────────────────────────
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT   = "fraud-detection"
MODEL_NAME   = "fraud-detector"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

# ── Get all runs from the experiment ─────────────────────────────────────────
experiment = client.get_experiment_by_name(EXPERIMENT)
if experiment is None:
    print("No experiment found. Run train.py first.")
    exit(1)

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.f1 DESC"]
)

if not runs:
    print("No runs found. Run train.py first.")
    exit(1)

best_run = runs[0]
best_f1  = best_run.data.metrics["f1"]
best_run_id = best_run.info.run_id
print(f"Best run: {best_run.data.tags.get('mlflow.runName')} | F1: {best_f1:.4f} | Run ID: {best_run_id}")

# ── Find the model version linked to the best run ────────────────────────────
all_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
best_version = None
for v in all_versions:
    if v.run_id == best_run_id:
        best_version = v
        break

if best_version is None:
    print("Could not find a registered model version for the best run.")
    exit(1)

print(f"Best model version: {best_version.version}")

# ── Check current Production model F1 ────────────────────────────────────────
prod_versions = [v for v in all_versions if v.current_stage == "Production"]
if prod_versions:
    prod_run = client.get_run(prod_versions[0].run_id)
    prod_f1  = prod_run.data.metrics["f1"]
    print(f"Current Production F1: {prod_f1:.4f}")
    if best_f1 <= prod_f1:
        print("New model does not beat current Production. No promotion.")
        exit(0)
    # Archive old production
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=prod_versions[0].version,
        stage="Archived"
    )
    print(f"Archived old Production version {prod_versions[0].version}")
else:
    print("No current Production model. Promoting best model.")

# ── Promote best version to Production ───────────────────────────────────────
client.transition_model_version_stage(
    name=MODEL_NAME,
    version=best_version.version,
    stage="Production"
)
print(f"Promoted version {best_version.version} to Production. F1: {best_f1:.4f}")