
from pathlib import Path
import json
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "isolation_forest_model.pkl"
SCALER_PATH = MODEL_DIR / "isolation_forest_scaler.pkl"
METADATA_PATH = MODEL_DIR / "isolation_forest_metadata.json"

# Load saved artifacts
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

FEATURES = metadata["features"]
THRESHOLD = float(metadata["threshold"])


def detect_anomaly(transaction: dict) -> dict:

    # Preserve exact training feature order
    input_df = pd.DataFrame([transaction])[FEATURES]

    # Apply the original training scaler
    scaled_data = scaler.transform(input_df)

    # Higher scores indicate more anomalous transactions
    anomaly_score = float(-model.decision_function(scaled_data)[0])

    is_anomaly = anomaly_score >= THRESHOLD

    return {
        "anomaly_score": anomaly_score,
        "threshold": THRESHOLD,
        "is_anomaly": bool(is_anomaly),
        "status": "ANOMALOUS" if is_anomaly else "NORMAL"
    }
