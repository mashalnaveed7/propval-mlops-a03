import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

TARGET_COLUMN = "MedHouseVal"


def build_model():
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=150,
                    learning_rate=0.08,
                    max_depth=8,
                    random_state=42,
                ),
            ),
        ]
    )


def train_model(train_path, model_dir):
    train_path = Path(train_path)

    if train_path.is_dir():
        csv_files = list(train_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV training file found in {train_path}"
            )
        train_path = csv_files[0]

    df = pd.read_csv(train_path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Training dataset is empty.")

    X_train = df[FEATURE_COLUMNS]
    y_train = df[TARGET_COLUMN]

    model = build_model()
    model.fit(X_train, y_train)

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "model.joblib")
    joblib.dump(model, model_path)

    print(f"Training completed using {len(df)} records.")
    print(f"Model saved to: {model_path}")


def model_fn(model_dir):
    model_path = os.path.join(model_dir, "model.joblib")
    return joblib.load(model_path)


def input_fn(request_body, content_type):
    if content_type != "application/json":
        raise ValueError("Only application/json is supported.")

    data = json.loads(request_body)

    if isinstance(data, dict):
        data = data.get("instances", data.get("data"))

    if not isinstance(data, list) or not data:
        raise ValueError("Input must contain a non-empty instances list.")

    if isinstance(data[0], dict):
        frame = pd.DataFrame(data)
        missing = [
            col for col in FEATURE_COLUMNS if col not in frame.columns
        ]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        frame = frame[FEATURE_COLUMNS]
    else:
        frame = pd.DataFrame(data, columns=FEATURE_COLUMNS)

    if frame.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError("Exactly 8 features are required.")

    return frame


def predict_fn(input_data, model):
    predictions = model.predict(input_data)
    return predictions.tolist()


def output_fn(prediction, accept):
    if accept != "application/json":
        raise ValueError("Only application/json output is supported.")

    return json.dumps({"predictions": prediction})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"),
    )

    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
    )

    parser.add_argument("--seed", type=int, default=42)

    args, _ = parser.parse_known_args()

    train_model(args.train, args.model_dir)
