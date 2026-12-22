
from pathlib import Path
import json
import joblib
import numpy as np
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
NUMERIC_FEATURES = ("step", "amount", "oldbalanceOrg", "oldbalanceDest")
ALLOWED_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


def _validate_and_normalize(transactions: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(transactions, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")
    if transactions.empty:
        raise ValueError("The input contains no transactions.")
    if transactions.columns.duplicated().any():
        raise ValueError("Input contains duplicate column names.")

    missing = [feature for feature in FEATURES if feature not in transactions.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = transactions.copy().reset_index(drop=True)
    normalized_types = data["type"].map(
        lambda value: value.strip().upper() if isinstance(value, str) else None
    )
    invalid_types = sorted(
        value for value in normalized_types.dropna().unique()
        if value not in ALLOWED_TYPES
    )
    if normalized_types.isna().any() or invalid_types:
        raise ValueError(
            f"Invalid transaction types: {invalid_types}. "
            f"Allowed values: {sorted(ALLOWED_TYPES)}"
        )
    data["type"] = normalized_types

    for feature in NUMERIC_FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")
        try:
            values = data[feature].to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Column '{feature}' contains invalid numeric values."
            ) from exc

        if np.isnan(values).any():
            raise ValueError(
                f"Column '{feature}' contains missing or non-numeric values."
            )
        if not np.isfinite(values).all():
            raise ValueError(f"Column '{feature}' contains infinite values.")
        if (values < 0).any():
            raise ValueError(f"Column '{feature}' cannot contain negative values.")

    if (data["step"] < 1).any() or (data["step"] % 1 != 0).any():
        raise ValueError("'step' must contain positive whole numbers.")

    return data


def _predict_fraud_probabilities(model_input: pd.DataFrame) -> np.ndarray:
    classes = list(model.classes_)
    fraud_class_indices = [index for index, label in enumerate(classes) if label == 1]
    if len(fraud_class_indices) != 1:
        raise ValueError("The model classes must contain fraud class 1 exactly once.")

    processed_data = preprocessor.transform(model_input[FEATURES])
    probabilities = np.asarray(model.predict_proba(processed_data))
    if probabilities.ndim != 2:
        raise ValueError("Model predict_proba must return a 2D array.")
    if probabilities.shape[0] != len(model_input):
        raise ValueError(
            "Model probability output row count does not match transaction count."
        )
    if probabilities.shape[1] != len(classes):
        raise ValueError(
            "Model probability output class-column count does not match model classes."
        )

    try:
        probabilities = probabilities.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Model probability output must contain numeric values.") from exc

    if not np.isfinite(probabilities).all():
        raise ValueError("Model probability output must contain only finite values.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model probabilities must be within [0, 1].")

    return probabilities[:, fraud_class_indices[0]]


def _result(probability: float) -> dict:
    return {
        "fraud_probability": probability,
        "prediction": "FRAUD" if probability >= THRESHOLD else "LEGITIMATE",
        "threshold": THRESHOLD,
    }


def predict_transaction(transaction: dict) -> dict:
    """Validate and predict one transaction using the saved model artifacts."""
    if not isinstance(transaction, dict):
        raise ValueError("Input must be a transaction mapping.")

    data = _validate_and_normalize(pd.DataFrame([transaction]))
    probability = float(_predict_fraud_probabilities(data)[0])
    return _result(probability)


def predict_batch(transactions: pd.DataFrame) -> pd.DataFrame:
    """Validate and predict a batch while preserving non-model CSV columns."""
    data = _validate_and_normalize(transactions)
    probabilities = _predict_fraud_probabilities(data)

    row_number_column = "row_number"
    if row_number_column in data.columns:
        row_number_column = "prediction_row_number"
        suffix = 2
        while row_number_column in data.columns:
            row_number_column = f"prediction_row_number_{suffix}"
            suffix += 1
    data.insert(0, row_number_column, range(1, len(data) + 1))
    data["fraud_probability"] = probabilities
    data["prediction"] = [
        _result(float(probability))["prediction"] for probability in probabilities
    ]
    data["threshold"] = THRESHOLD
    return data
