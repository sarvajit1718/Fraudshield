
from pathlib import Path
import json
import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# Load saved artifacts once when the service starts
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

THRESHOLD = float(metadata["threshold"])
FEATURES = metadata["features"]


def predict_transaction(transaction: dict) -> dict:
    # Arrange inputs in the exact training feature order
    input_df = pd.DataFrame([transaction])[FEATURES]

    # Apply the same preprocessing used during training
    processed_data = preprocessor.transform(input_df)

    # Get probability of fraud (class 1)
    fraud_probability = float(
        model.predict_proba(processed_data)[0][1]
    )

    prediction = (
        "FRAUD"
        if fraud_probability >= THRESHOLD
        else "LEGITIMATE"
    )

    return {
        "fraud_probability": fraud_probability,
        "prediction": prediction,
        "threshold": THRESHOLD
    }
