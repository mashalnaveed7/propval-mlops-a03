from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, task, TriggerRule

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe
from include.ml.train import train_model
from include.ml.evaluate import evaluate_model


DEFAULT_ARGS = {
    "owner": "propval-analytics",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["propval", "retraining", "champion-challenger"],
)
def retrain_and_promote_pipeline():

    @task
    def merge_and_validate_data() -> str:
        baseline_path = PROJECT_ROOT / "data" / "baseline_train.csv"
        new_batch_path = PROJECT_ROOT / "data" / "new_batch.csv"
        output_path = PROJECT_ROOT / "data" / "combined_training.csv"

        for path in [baseline_path, new_batch_path]:
            if not path.exists():
                raise FileNotFoundError(f"Required input file missing: {path}")

        import pandas as pd

        baseline = pd.read_csv(baseline_path)
        new_batch = pd.read_csv(new_batch_path)

        required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

        for name, df in [
            ("baseline_train.csv", baseline),
            ("new_batch.csv", new_batch),
        ]:
            missing = [col for col in required_columns if col not in df.columns]
            if missing:
                raise ValueError(f"{name} missing columns: {missing}")

        combined = pd.concat(
            [baseline[required_columns], new_batch[required_columns]],
            ignore_index=True,
        )

        validate_dataframe(combined, require_target=True)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path, index=False)

        logging.info(
            "Combined dataset validated successfully: %s rows",
            len(combined),
        )

        return str(output_path)

    @task
    def train_random_forest(training_path: str) -> str:
        output_path = (
            PROJECT_ROOT
            / "artifacts"
            / "challengers"
            / "random_forest"
            / "model.joblib"
        )

        train_model(
            data_path=training_path,
            output_path=output_path,
            model_name="random_forest",
            random_state=42,
        )

        return str(output_path)

    @task
    def train_hist_gb(training_path: str) -> str:
        output_path = (
            PROJECT_ROOT
            / "artifacts"
            / "challengers"
            / "hist_gb"
            / "model.joblib"
        )

        train_model(
            data_path=training_path,
            output_path=output_path,
            model_name="hist_gb",
            random_state=42,
        )

        return str(output_path)

    @task
    def evaluate_random_forest(model_path: str) -> dict:
        metrics_path = (
            PROJECT_ROOT
            / "artifacts"
            / "challengers"
            / "random_forest"
            / "metrics.json"
        )

        metrics = evaluate_model(
            model_path=model_path,
            eval_path=PROJECT_ROOT / "data" / "eval_holdout.csv",
            metrics_path=metrics_path,
            model_version="candidate",
            model_family="RandomForestRegressor",
            random_state=42,
        )

        return {
            "model_path": model_path,
            "metrics_path": str(metrics_path),
            "metrics": metrics,
        }

    @task
    def evaluate_hist_gb(model_path: str) -> dict:
        metrics_path = (
            PROJECT_ROOT
            / "artifacts"
            / "challengers"
            / "hist_gb"
            / "metrics.json"
        )

        metrics = evaluate_model(
            model_path=model_path,
            eval_path=PROJECT_ROOT / "data" / "eval_holdout.csv",
            metrics_path=metrics_path,
            model_version="candidate",
            model_family="HistGradientBoostingRegressor",
            random_state=42,
        )

        return {
            "model_path": model_path,
            "metrics_path": str(metrics_path),
            "metrics": metrics,
        }

    @task.branch
    def choose_promotion_branch(
        random_forest_result: dict,
        hist_gb_result: dict,
    ) -> str:

        champion_metrics_path = (
            PROJECT_ROOT / "artifacts" / "champion" / "metrics.json"
        )

        if not champion_metrics_path.exists():
            raise FileNotFoundError(
                f"Champion metadata not found: {champion_metrics_path}"
            )

        with champion_metrics_path.open("r", encoding="utf-8") as file:
            champion = json.load(file)

        candidates = [random_forest_result, hist_gb_result]

        best = max(
            candidates,
            key=lambda item: item["metrics"]["r2"],
        )

        champion_r2 = float(champion["r2"])
        challenger_r2 = float(best["metrics"]["r2"])
        improvement = challenger_r2 - champion_r2

        logging.info("Current champion R2: %.4f", champion_r2)
        logging.info(
            "Best challenger: %s, R2: %.4f",
            best["metrics"]["model_family"],
            challenger_r2,
        )
        logging.info("R2 improvement: %.4f", improvement)

        if challenger_r2 >= 0.78 and improvement >= 0.005:
            logging.info("Promotion conditions satisfied.")
            return "promote_challenger"

        logging.info(
            "Promotion skipped. Required R2 >= 0.78 and improvement >= 0.005."
        )
        return "keep_current_champion"

    @task
    def promote_challenger(
        random_forest_result: dict,
        hist_gb_result: dict,
    ) -> dict:

        candidates = [random_forest_result, hist_gb_result]

        winner = max(
            candidates,
            key=lambda item: item["metrics"]["r2"],
        )

        champion_dir = PROJECT_ROOT / "artifacts" / "champion"
        archive_root = PROJECT_ROOT / "artifacts" / "archive"

        champion_model = champion_dir / "model.joblib"
        champion_metrics = champion_dir / "metrics.json"

        if not champion_model.exists() or not champion_metrics.exists():
            raise FileNotFoundError("Current champion artifacts are incomplete.")

        with champion_metrics.open("r", encoding="utf-8") as file:
            old_metadata = json.load(file)

        old_version = old_metadata["model_version"]
        version_parts = [int(part) for part in old_version.split(".")]

        if len(version_parts) != 3:
            raise ValueError(f"Invalid semantic version: {old_version}")

        new_version = f"{version_parts[0] + 1}.0.0"

        archive_dir = archive_root / f"v{old_version}"

        if archive_dir.exists():
            raise FileExistsError(
                f"Archive already exists for version {old_version}"
            )

        archive_dir.mkdir(parents=True)

        shutil.copy2(champion_model, archive_dir / "model.joblib")
        shutil.copy2(champion_metrics, archive_dir / "metrics.json")

        new_model = winner["model_path"]
        new_metadata = dict(winner["metrics"])
        new_metadata["model_version"] = new_version
        new_metadata["promoted_from"] = old_version
        new_metadata["promotion_reason"] = (
            "Held-out R2 >= 0.78 and improvement >= 0.005"
        )
        new_metadata["promoted_at"] = datetime.now().astimezone().isoformat()

        shutil.copy2(new_model, champion_model)

        temp_metrics = champion_dir / "metrics.tmp.json"
        temp_metrics.write_text(
            json.dumps(new_metadata, indent=2),
            encoding="utf-8",
        )
        temp_metrics.replace(champion_metrics)

        logging.info(
            "Promoted %s as champion version %s",
            new_metadata["model_family"],
            new_version,
        )

        return {
            "decision": "promoted",
            "model_family": new_metadata["model_family"],
            "model_version": new_version,
            "archived_version": old_version,
            "r2": new_metadata["r2"],
        }

    @task
    def keep_current_champion(
        random_forest_result: dict,
        hist_gb_result: dict,
    ) -> dict:

        champion_path = (
            PROJECT_ROOT / "artifacts" / "champion" / "metrics.json"
        )

        with champion_path.open("r", encoding="utf-8") as file:
            champion = json.load(file)

        logging.info("Keeping current champion version %s", champion["model_version"])
        logging.info("Champion R2: %.4f", champion["r2"])
        logging.info(
            "Random Forest R2: %.4f",
            random_forest_result["metrics"]["r2"],
        )
        logging.info(
            "HistGradientBoosting R2: %.4f",
            hist_gb_result["metrics"]["r2"],
        )
        logging.info("Champion artifacts were not modified.")

        return {
            "decision": "kept_current_champion",
            "model_version": champion["model_version"],
            "r2": champion["r2"],
        }

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(
        branch_decision: str,
        random_forest_result: dict,
        hist_gb_result: dict,
    ) -> None:

        logging.info("========== PIPELINE SUMMARY ==========")
        logging.info("Selected branch: %s", branch_decision)

        for result in [random_forest_result, hist_gb_result]:
            metrics = result["metrics"]
            logging.info(
                "%s | RMSE: %.4f | MAE: %.4f | R2: %.4f",
                metrics["model_family"],
                metrics["rmse"],
                metrics["mae"],
                metrics["r2"],
            )

        logging.info("Retraining pipeline completed.")

    combined_path = merge_and_validate_data()

    rf_model = train_random_forest(combined_path)
    hist_model = train_hist_gb(combined_path)

    rf_result = evaluate_random_forest(rf_model)
    hist_result = evaluate_hist_gb(hist_model)

    decision = choose_promotion_branch(rf_result, hist_result)

    promoted = promote_challenger(rf_result, hist_result)
    kept = keep_current_champion(rf_result, hist_result)

    summary = log_pipeline_summary(
        decision,
        rf_result,
        hist_result,
    )

    decision >> [promoted, kept]
    [promoted, kept] >> summary


retrain_and_promote_pipeline()
