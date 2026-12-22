import numpy as np
import pandas as pd
import pytest

from backend.app.services import explanation_service as service


VALID = {
    "step": 12,
    "type": "TRANSFER",
    "amount": 175.5,
    "oldbalanceOrg": 400.0,
    "oldbalanceDest": 25.0,
}


def test_real_shap_explanation_reconciles_with_fraud_probability():
    result = service.explain_transaction(VALID)
    names = [
        item["feature"] for item in result["explanation"]
    ]
    contributions = {
        item["feature"]: item["contribution"]
        for item in result["explanation"]
    }

    assert names
    assert len(contributions) == len(
        service.preprocessor.get_feature_names_out()
    )
    assert result["output_scale"] == "probability"
    assert result["base_value"] == pytest.approx(
        float(np.asarray(service.explainer.expected_value)[
            list(service.model.classes_).index(1)
        ])
    )

    reproduced = result["base_value"] + sum(contributions.values())
    assert reproduced == pytest.approx(
        result["fraud_probability"],
        abs=1e-6,
    )


def test_real_explanation_resolves_binary_fraud_class():
    result = service.explain_transaction(VALID)
    processed = service.preprocessor.transform(
        pd.DataFrame([VALID])[service.FEATURES]
    )
    raw = np.asarray(service.explainer.shap_values(processed))
    fraud_index = list(service.model.classes_).index(1)

    assert raw.ndim == 3
    assert raw.shape[0] == 1
    assert raw.shape[1] == len(
        service.preprocessor.get_feature_names_out()
    )
    assert raw.shape[2] == len(service.model.classes_)
    assert result["fraud_probability"] == pytest.approx(
        float(service.model.predict_proba(processed)[0, fraud_index])
    )


def test_list_style_binary_shap_output(monkeypatch):
    monkeypatch.setattr(service, "model", type(
        "ReorderedModel",
        (),
        {"classes_": np.array([1, 0])},
    )())
    monkeypatch.setattr(
        service,
        "_predict_fraud_probabilities",
        lambda _data: np.array([0.61]),
    )
    monkeypatch.setattr(
        service.explainer,
        "expected_value",
        np.array([0.61, 0.39]),
    )
    monkeypatch.setattr(
        service.explainer,
        "shap_values",
        lambda _data: [
            np.array([[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]]),
            np.array([[-0.10, -0.20, -0.30, -0.40, -0.50, -0.60, -0.70, -0.80, -0.90]]),
        ],
    )

    result = service.explain_transaction(VALID)

    assert result["base_value"] == pytest.approx(0.61)
    assert result["explanation"][0]["feature"]


@pytest.mark.parametrize(
    "raw_shape",
    [
        (1, 9),
        (9, 1),
        (1, 9, 2),
        (2, 1, 9),
    ],
)
def test_supported_normal_and_unusual_shapes(raw_shape, monkeypatch):
    class TestModel:
        classes_ = np.array([0, 1])

    monkeypatch.setattr(service, "model", TestModel())
    monkeypatch.setattr(
        service.explainer,
        "expected_value",
        np.array([0.5, 0.5]),
    )

    if raw_shape == (1, 9):
        raw = np.zeros(raw_shape)
    elif raw_shape == (9, 1):
        raw = np.zeros(raw_shape)
    elif raw_shape == (1, 9, 2):
        raw = np.zeros(raw_shape)
    else:
        raw = np.zeros(raw_shape)

    values = service._extract_fraud_contributions(
        raw,
        fraud_class_index=1,
        row_count=1,
    )
    assert values.shape == (1, 9)
