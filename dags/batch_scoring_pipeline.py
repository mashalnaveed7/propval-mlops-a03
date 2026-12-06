"""Scheduled batch inference and monitoring DAG."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from airflow.sdk import dag, task
from airflow.sdk import get_current_context

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={
        "owner": "propval-analytics",
        "retries": 2,
    },
    tags=["propval", "batch-scoring", "monitoring"],
)
def batch_scoring_pipeline():

    @task
    def check_inputs_and_model():
        """Validate the champion artifacts and incoming scoring data."""

        model_path = PROJECT_ROOT / "artifacts/champion/model.joblib"
        metrics_path = PROJECT_ROOT / "artifacts/champion/metrics.json"
        input_path = PROJECT_ROOT / "data/incoming_scoring.csv"

        for path in [model_path, metrics_path, input_path]:
            if not path.is_file():
                raise FileNotFoundError(f"Required file missing: {path}")

        with open(metrics_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        df = pd.read_csv(input_path)

        validate_dataframe(df, require_target=False)

        if list(df.columns) != FEATURE_COLUMNS:
            raise ValueError(
                f"Unexpected input columns. Expected: {FEATURE_COLUMNS}"
            )

        if df.empty:
            raise ValueError("Incoming scoring dataset is empty.")

        model = joblib.load(model_path)

        if getattr(model, "n_features_in_", None) != len(FEATURE_COLUMNS):
            raise ValueError("Champion model feature count does not match schema.")

        print(f"Input rows validated: {len(df)}")
        print(f"Champion version: {metrics.get('model_version')}")

        return {
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "input_path": str(input_path),
            "model_version": metrics["model_version"],
            "record_count": len(df),
        }

    @task
    def run_batch_inference(preflight):
        """Generate predictions and save a lightweight intermediate artifact."""

        model = joblib.load(preflight["model_path"])
        df = pd.read_csv(preflight["input_path"])

        validate_dataframe(df, require_target=False)

        predictions = model.predict(df[FEATURE_COLUMNS])

        if len(predictions) != len(df):
            raise ValueError("Prediction count does not match input row count.")

        context = get_current_context()
        run_id = context["run_id"]

        safe_run_id = (
            run_id.replace(":", "-")
            .replace("+", "_")
            .replace("/", "_")
            .replace("\\", "_")
        )

        predictions_dir = PROJECT_ROOT / "artifacts/predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)

        predictions_path = (
            predictions_dir / f".predictions_{safe_run_id}.csv"
        )

        pd.DataFrame({"prediction": predictions}).to_csv(
            predictions_path, index=False
        )

        print(f"Predictions generated: {len(predictions)}")

        return {
            "predictions_path": str(predictions_path),
            "input_path": preflight["input_path"],
            "model_version": preflight["model_version"],
            "run_id": safe_run_id,
        }

    @task
    def save_batch_predictions(inference_result):
        """Save timestamped input records with their predictions."""

        input_df = pd.read_csv(inference_result["input_path"])
        predictions_df = pd.read_csv(
            inference_result["predictions_path"]
        )

        if len(input_df) != len(predictions_df):
            raise ValueError("Input and prediction row counts do not match.")

        output_df = input_df.copy()
        output_df["prediction"] = predictions_df["prediction"]

        predictions_dir = PROJECT_ROOT / "artifacts/predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)

        output_path = (
            predictions_dir
            / f"batch_{inference_result['run_id']}.csv"
        )

        output_df.to_csv(output_path, index=False)

        print(f"Batch predictions saved: {output_path}")

        return {
            "predictions_file": str(output_path),
            "record_count": len(output_df),
        }

    @task
    def compute_monitoring_stats(inference_result):
        """Calculate and save batch monitoring statistics."""

        predictions_df = pd.read_csv(
            inference_result["predictions_path"]
        )

        predictions = predictions_df["prediction"]

        stats = {
            "record_count": int(len(predictions)),
            "mean_prediction": float(predictions.mean()),
            "min_prediction": float(predictions.min()),
            "max_prediction": float(predictions.max()),
            "extreme_prediction_count": int(
                ((predictions < 0.5) | (predictions > 5.0)).sum()
            ),
            "model_version": inference_result["model_version"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        stats_path = PROJECT_ROOT / "artifacts/batch_stats.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)

        with open(stats_path, "w", encoding="utf-8") as file:
            json.dump(stats, file, indent=2)

        print(f"Monitoring statistics saved: {stats_path}")
        print(json.dumps(stats, indent=2))

        return {
            "stats_path": str(stats_path),
            **stats,
        }

    preflight = check_inputs_and_model()
    inference_result = run_batch_inference(preflight)

    save_batch_predictions(inference_result)
    compute_monitoring_stats(inference_result)


batch_scoring_pipeline()
