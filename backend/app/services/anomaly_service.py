
from pathlib import Path
import json
import joblib
import numpy as np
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

ALLOWED_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}


def generate_historical_anomaly_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Generate the notebook-defined anomaly features without future-step leakage."""
    if not isinstance(transactions, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")
    if transactions.empty:
        raise ValueError("The input contains no transactions.")

    required = {"step", "type", "amount", "nameDest"}
    missing = sorted(required - set(transactions.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = transactions.copy()
    data["_inference_row_order"] = np.arange(len(data), dtype=np.int64)

    data["step"] = pd.to_numeric(data["step"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")

    if data["step"].isna().any() or data["amount"].isna().any():
        raise ValueError("Step and amount must contain numeric values.")
    if not np.isfinite(data["step"].to_numpy(dtype=np.float64)).all():
        raise ValueError("Step contains infinite values.")
    if not np.isfinite(data["amount"].to_numpy(dtype=np.float64)).all():
        raise ValueError("Amount contains infinite values.")
    if (data["step"] < 1).any() or (data["step"] % 1 != 0).any():
        raise ValueError("Step must contain positive whole numbers.")
    if (data["amount"] < 0).any():
        raise ValueError("Amount cannot contain negative values.")

    if data["nameDest"].isna().any():
        raise ValueError("nameDest cannot contain missing values.")

    types = data["type"].map(
        lambda value: value.strip().upper() if isinstance(value, str) else None
    )
    invalid_types = sorted(
        value for value in types.dropna().unique()
        if value not in ALLOWED_TYPES
    )
    if types.isna().any() or invalid_types:
        raise ValueError(
            f"Invalid transaction types: {invalid_types}. "
            f"Allowed values: {sorted(ALLOWED_TYPES)}"
        )
    data["type"] = types

    data = data.sort_values(
        ["step", "_inference_row_order"],
        kind="stable",
    ).reset_index(drop=True)

    from collections import defaultdict, deque

    amount_history = defaultdict(lambda: deque(maxlen=500))
    receiver_history = defaultdict(int)

    data["mad_score"] = np.float32(0.0)
    data["amount_mad_flag"] = np.int8(0)
    data["receiver_in_degree"] = np.int32(0)

    for step, group in data.groupby("step", sort=True):
        indices = group.index
        mad_scores = np.zeros(len(group), dtype=np.float32)
        mad_flags = np.zeros(len(group), dtype=np.int8)
        receiver_counts = np.zeros(len(group), dtype=np.int32)

        for i, (amount, transaction_type, receiver) in enumerate(
            zip(
                group["amount"].to_numpy(),
                group["type"].to_numpy(),
                group["nameDest"].to_numpy(),
            )
        ):
            history = amount_history[transaction_type]
            if len(history) >= 10:
                values = np.asarray(history, dtype=np.float64)
                median = np.median(values)
                mad = np.median(np.abs(values - median))

                if mad > 0:
                    score = 0.6745 * abs(float(amount) - median) / mad
                    mad_scores[i] = min(score, 10000.0)
                    mad_flags[i] = int(score >= 3.5)
                elif float(amount) != median:
                    mad_scores[i] = 10000.0
                    mad_flags[i] = 1

            receiver_counts[i] = receiver_history[receiver]

        data.loc[indices, "mad_score"] = mad_scores
        data.loc[indices, "amount_mad_flag"] = mad_flags
        data.loc[indices, "receiver_in_degree"] = receiver_counts

        for amount, transaction_type, receiver in zip(
            group["amount"].to_numpy(),
            group["type"].to_numpy(),
            group["nameDest"].to_numpy(),
        ):
            amount_history[transaction_type].append(float(amount))
            receiver_history[receiver] += 1

    return data


def _validate_anomaly_transaction(transaction: dict) -> pd.DataFrame:
    if not isinstance(transaction, dict):
        raise ValueError("Input must be a transaction mapping.")

    required = set(FEATURES)
    missing = sorted(required - set(transaction))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame = pd.DataFrame([transaction])
    for feature in FEATURES:
        if feature not in frame:
            raise ValueError(f"Missing required columns: {[feature]}")

    numeric_features = [
        "step",
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "mad_score",
    ]
    for feature in numeric_features:
        value = pd.to_numeric(frame.iloc[0][feature], errors="coerce")
        if pd.isna(value) or not np.isfinite(float(value)):
            raise ValueError(f"Column '{feature}' contains missing or infinite values.")
        if float(value) < 0:
            raise ValueError(f"Column '{feature}' cannot contain negative values.")

    step = float(frame.iloc[0]["step"])
    if step < 1 or step % 1 != 0:
        raise ValueError("'step' must contain a positive whole number.")

    mad_flag = pd.to_numeric(
        frame.iloc[0]["amount_mad_flag"],
        errors="coerce",
    )
    receiver_degree = pd.to_numeric(
        frame.iloc[0]["receiver_in_degree"],
        errors="coerce",
    )
    if pd.isna(mad_flag) or mad_flag not in (0, 1):
        raise ValueError("'amount_mad_flag' must be 0 or 1.")
    if pd.isna(receiver_degree) or float(receiver_degree) < 0:
        raise ValueError("'receiver_in_degree' cannot contain negative values.")
    if float(receiver_degree) % 1 != 0:
        raise ValueError("'receiver_in_degree' must contain a whole number.")

    frame["amount_mad_flag"] = int(mad_flag)
    frame["receiver_in_degree"] = int(receiver_degree)
    return frame


def detect_anomaly(transaction: dict) -> dict:
    input_df = _validate_anomaly_transaction(transaction)[FEATURES]

    # Apply the original training scaler
    scaled_data = scaler.transform(input_df)

    # Higher scores indicate more anomalous transactions
    anomaly_score = float(-model.decision_function(scaled_data)[0])

    is_anomaly = anomaly_score >= THRESHOLD

    return {
        "anomaly_score": anomaly_score,
        "threshold": THRESHOLD,
        "is_anomaly": bool(is_anomaly),
        "status": "ANOMALOUS" if is_anomaly else "NORMAL",
        "signal_type": "experimental_isolation_forest",
    }


def detect_anomaly_batch(transactions: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(transactions, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")
    if transactions.empty:
        raise ValueError("The input contains no transactions.")

    missing = sorted(set(FEATURES) - set(transactions.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    values = transactions[FEATURES].apply(
        pd.to_numeric,
        errors="coerce",
    )
    array = values.to_numpy(dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("Anomaly feature values must be finite.")
    if (array < 0).any():
        raise ValueError("Anomaly feature values cannot contain negative values.")

    scores = -np.asarray(
        model.decision_function(scaler.transform(values)),
        dtype=np.float64,
    )
    if scores.ndim != 1 or len(scores) != len(transactions):
        raise ValueError("Anomaly model output row count is invalid.")
    if not np.isfinite(scores).all():
        raise ValueError("Anomaly scores must contain only finite values.")

    result = transactions.copy()
    result["anomaly_score"] = scores
    result["is_anomaly"] = scores >= THRESHOLD
    result["anomaly_status"] = np.where(
        result["is_anomaly"],
        "ANOMALOUS",
        "NORMAL",
    )
    result["anomaly_signal_type"] = "experimental_isolation_forest"
    result["anomaly_threshold"] = THRESHOLD
    return result
