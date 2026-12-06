import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import boto3
import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import (
    BatchPredictionInput,
    BatchPredictionResponse,
    PredictionInput,
    PredictionResponse,
)
from include.ml.preprocess import FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "artifacts/champion/model.joblib"))
METRICS_PATH = Path(os.getenv("METADATA_PATH", PROJECT_ROOT / "artifacts/champion/metrics.json"))
STATS_PATH = Path(os.getenv("BATCH_STATS_PATH", PROJECT_ROOT / "artifacts/batch_stats.json"))
AUDIT_PATH = Path(os.getenv("PREDICTION_LOG_PATH", PROJECT_ROOT / "artifacts/prediction_log.jsonl"))

INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local").lower()
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
SAGEMAKER_ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME")

MODEL = None
MODEL_METADATA = {}
MODEL_LOCK = threading.Lock()
SM_CLIENT = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("propval-api")


def load_champion():
    global MODEL, MODEL_METADATA
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise FileNotFoundError("Champion model or metadata file is missing.")

    model = joblib.load(MODEL_PATH)
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if len(FEATURE_COLUMNS) != getattr(model, "n_features_in_", -1):
        raise ValueError("Champion model feature count does not match API schema.")

    with MODEL_LOCK:
        MODEL = model
        MODEL_METADATA = metadata

    logger.info("Loaded champion model version %s", metadata.get("model_version"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global SM_CLIENT
    if INFERENCE_MODE not in ("local", "sagemaker"):
        raise ValueError("INFERENCE_MODE must be local or sagemaker.")

    if INFERENCE_MODE == "local":
        load_champion()
    else:
        if not SAGEMAKER_ENDPOINT_NAME:
            raise ValueError("SAGEMAKER_ENDPOINT_NAME is required in SageMaker mode.")
        SM_CLIENT = boto3.client("sagemaker-runtime", region_name=AWS_REGION)
        logger.info("Using SageMaker endpoint %s", SAGEMAKER_ENDPOINT_NAME)

    yield


app = FastAPI(
    title="Property Value Prediction API",
    description="FastAPI service for California Housing value prediction.",
    version="1.1.0",
    lifespan=lifespan,
)


async def write_audit_log(event: dict):
    def append_event():
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")
    await asyncio.to_thread(append_event)


def get_model_snapshot():
    with MODEL_LOCK:
        if MODEL is None:
            raise HTTPException(status_code=503, detail="Local model is not loaded.")
        return MODEL, dict(MODEL_METADATA)


def record_to_dataframe(record):
    values = record.model_dump()
    return pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


def predict_records(records):
    started = time.perf_counter()
    if INFERENCE_MODE == "local":
        model, metadata = get_model_snapshot()
        frame = pd.DataFrame(
            [record.model_dump() for record in records],
            columns=FEATURE_COLUMNS,
        )
        predictions = [float(x) for x in model.predict(frame)]
        version = metadata.get("model_version", "unknown")
        source = "local"
    else:
        payload = {
            "instances": [
                {key: value for key, value in record.model_dump().items()}
                for record in records
            ]
        }
        response = SM_CLIENT.invoke_endpoint(
            EndpointName=SAGEMAKER_ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload),
        )
        result = json.loads(response["Body"].read().decode("utf-8"))
        predictions = [float(x) for x in result["predictions"]]
        version = "sagemaker"
        source = "sagemaker"

    latency = (time.perf_counter() - started) * 1000
    return predictions, version, source, latency


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None if INFERENCE_MODE == "local" else True,
        "inference_mode": INFERENCE_MODE,
        "model_version": MODEL_METADATA.get("model_version") if INFERENCE_MODE == "local" else "sagemaker",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionInput, background_tasks: BackgroundTasks):
    try:
        predictions, version, source, latency = predict_records([request])
        prediction = predictions[0]
        background_tasks.add_task(write_audit_log, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict",
            "prediction": prediction,
            "model_version": version,
            "latency_ms": latency,
            "inference_source": source,
            "status": "success",
        })
        return PredictionResponse(
            prediction=prediction,
            model_version=version,
            latency_ms=round(latency, 3),
            inference_source=source,
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionInput, background_tasks: BackgroundTasks):
    try:
        predictions, version, source, latency = predict_records(request.records)
        background_tasks.add_task(write_audit_log, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict/batch",
            "record_count": len(predictions),
            "model_version": version,
            "latency_ms": latency,
            "inference_source": source,
            "status": "success",
        })
        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            model_version=version,
            latency_ms=round(latency, 3),
            inference_source=source,
        )
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/model/info")
async def model_info():
    if INFERENCE_MODE == "sagemaker":
        return {"model_version": "sagemaker", "inference_mode": INFERENCE_MODE, "endpoint": SAGEMAKER_ENDPOINT_NAME}
    _, metadata = get_model_snapshot()
    return metadata


@app.get("/stats")
async def monitoring_stats():
    if not STATS_PATH.exists():
        return {"available": False, "message": "No batch statistics found yet."}
    try:
        with STATS_PATH.open("r", encoding="utf-8") as file:
            return {"available": True, **json.load(file)}
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Could not read monitoring statistics.") from exc


@app.post("/model/reload")
async def reload_model():
    if INFERENCE_MODE != "local":
        raise HTTPException(status_code=400, detail="Reload is available only in local mode.")
    try:
        load_champion()
        return {"status": "reloaded", "model_version": MODEL_METADATA.get("model_version")}
    except Exception as exc:
        logger.exception("Model reload failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
