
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

def predict_batch(transactions: pd.DataFrame) -> pd.DataFrame:
    """Validate and predict fraud for a batch of transactions."""

    if not isinstance(transactions, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")

    if transactions.empty:
        raise ValueError("The uploaded CSV contains no transactions.")

    if transactions.columns.duplicated().any():
        raise ValueError("CSV contains duplicate column names.")

    missing = [feature for feature in FEATURES if feature not in transactions.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = transactions.copy().reset_index(drop=True)

    # Validate and normalize transaction type
    data["type"] = data["type"].astype("string").str.strip().str.upper()

    allowed_types = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
    invalid_types = sorted(set(data["type"].dropna()) - allowed_types)

    if data["type"].isna().any() or invalid_types:
        raise ValueError(
            f"Invalid transaction types: {invalid_types}. "
            f"Allowed values: {sorted(allowed_types)}"
        )

    # Validate numerical model features
    numeric_features = ["step", "amount", "oldbalanceOrg", "oldbalanceDest"]

    for feature in numeric_features:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")

        if data[feature].isna().any():
            raise ValueError(f"Column '{feature}' contains missing or non-numeric values.")

        if not data[feature].map(
            lambda value: float("-inf") < value < float("inf")
        ).all():
            raise ValueError(f"Column '{feature}' contains infinite values.")

        if (data[feature] < 0).any():
            raise ValueError(f"Column '{feature}' cannot contain negative values.")

    if (data["step"] < 1).any() or (data["step"] % 1 != 0).any():
        raise ValueError("'step' must contain positive whole numbers.")

    # Use the exact training feature order and saved preprocessor
    model_input = data[FEATURES]
    processed_data = preprocessor.transform(model_input)

    # Locate the probability corresponding to fraud class 1
    fraud_class_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(processed_data)[:, fraud_class_index]

    predictions = [
        "FRAUD" if probability >= THRESHOLD else "LEGITIMATE"
        for probability in probabilities
    ]

    data.insert(0, "row_number", range(1, len(data) + 1))
    data["fraud_probability"] = probabilities
    data["prediction"] = predictions
    data["threshold"] = THRESHOLD

    return data
