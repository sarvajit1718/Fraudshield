
import shap
import numpy as np
import pandas as pd

from backend.app.services.prediction_service import (
    _predict_fraud_probabilities,
    _validate_and_normalize,
    model,
    preprocessor,
    FEATURES
)


# Create SHAP explainer once
explainer = shap.TreeExplainer(model)


def _get_fraud_class_index() -> int:
    classes = list(model.classes_)
    fraud_class_indices = [
        index for index, label in enumerate(classes) if label == 1
    ]
    if len(fraud_class_indices) != 1:
        raise ValueError("The model classes must contain fraud class 1 exactly once.")
    return fraud_class_indices[0]


def _get_base_value(fraud_class_index: int) -> float:
    base_values = np.asarray(explainer.expected_value)
    if base_values.ndim == 0:
        return float(base_values)
    if base_values.ndim != 1:
        raise ValueError("SHAP base values must be a scalar or a 1D array.")
    if fraud_class_index >= len(base_values):
        raise ValueError("SHAP base values do not align with model classes.")
    return float(base_values[fraud_class_index])


def _extract_fraud_contributions(
    shap_values,
    fraud_class_index: int,
    row_count: int,
) -> np.ndarray:
    if isinstance(shap_values, list):
        if len(shap_values) <= fraud_class_index:
            raise ValueError("SHAP output does not align with model classes.")
        values = np.asarray(shap_values[fraud_class_index])
    else:
        values = np.asarray(shap_values)

    if values.ndim == 1:
        if row_count != 1:
            raise ValueError("SHAP output row count does not match transaction count.")
        values = values.reshape(1, -1)
    elif values.ndim == 2:
        if values.shape[0] == row_count:
            # Legacy format: (rows, features)
            pass
        elif values.shape[1] == row_count:
            # Unusual format: (features, rows)
            values = values.T
        else:
            raise ValueError("SHAP output row count does not match transaction count.")
    elif values.ndim == 3:
        if values.shape[0] == row_count and values.shape[2] > fraud_class_index:
            # SHAP 0.51 format: (rows, features, classes)
            values = values[:, :, fraud_class_index]
        elif values.shape[0] > fraud_class_index and values.shape[1] == row_count:
            # Legacy multi-class format: (classes, rows, features)
            values = values[fraud_class_index]
        elif values.shape[0] == row_count and values.shape[1] > fraud_class_index:
            # Format: (rows, classes, features)
            values = values[:, fraud_class_index, :]
        else:
            raise ValueError("SHAP output dimensions do not align with model classes.")
    else:
        raise ValueError("SHAP output has unsupported dimensions.")

    if values.shape[0] != row_count:
        raise ValueError("SHAP output row count does not match transaction count.")
    return values


def explain_transaction(transaction: dict) -> dict:
    if not isinstance(transaction, dict):
        raise ValueError("Input must be a transaction mapping.")

    input_df = _validate_and_normalize(pd.DataFrame([transaction]))
    processed_data = preprocessor.transform(input_df[FEATURES])
    fraud_class_index = _get_fraud_class_index()
    shap_values = explainer.shap_values(processed_data)
    fraud_values = _extract_fraud_contributions(
        shap_values,
        fraud_class_index,
        row_count=1,
    )[0]

    feature_names = np.asarray(
        preprocessor.get_feature_names_out(),
        dtype=object,
    )
    if fraud_values.shape[0] != len(feature_names):
        raise ValueError(
            "SHAP contribution count does not match transformed feature names."
        )
    if not np.isfinite(fraud_values).all():
        raise ValueError("SHAP contributions must contain only finite values.")

    base_value = _get_base_value(fraud_class_index)
    fraud_probability = float(
        _predict_fraud_probabilities(input_df)[0]
    )

    contributions = [
        {"feature": str(name), "contribution": float(value)}
        for name, value in zip(feature_names, fraud_values)
    ]

    contributions.sort(
        key=lambda x: abs(x["contribution"]),
        reverse=True
    )

    return {
        "explanation": contributions,
        "base_value": base_value,
        "fraud_probability": fraud_probability,
        "output_scale": "probability",
    }
