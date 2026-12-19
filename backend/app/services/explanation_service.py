
import shap
import numpy as np
import pandas as pd

from backend.app.services.prediction_service import (
    model,
    preprocessor,
    FEATURES
)


# Create SHAP explainer once
explainer = shap.TreeExplainer(model)


def explain_transaction(transaction: dict) -> dict:

    # Prepare transaction
    input_df = pd.DataFrame([transaction])[FEATURES]

    # Apply training preprocessing
    processed_data = preprocessor.transform(input_df)

    # Calculate SHAP values
    shap_values = explainer.shap_values(processed_data)

    # Handle binary classification output formats
    if isinstance(shap_values, list):
        fraud_values = np.asarray(shap_values[1])[0]
    else:
        values = np.asarray(shap_values)

        if values.ndim == 3:
            fraud_values = values[0, :, 1]
        else:
            fraud_values = values[0]

    # Feature names after preprocessing
    feature_names = preprocessor.get_feature_names_out()

    contributions = []

    for name, value in zip(feature_names, fraud_values):
        contributions.append({
            "feature": str(name),
            "contribution": float(value)
        })

    contributions.sort(
        key=lambda x: abs(x["contribution"]),
        reverse=True
    )

    return {
        "explanation": contributions
    }
