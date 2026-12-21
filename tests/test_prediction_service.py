import numpy as np
import pandas as pd
import pytest

from backend.app.services import prediction_service as service
from backend.app.schemas.transaction import TransactionInput


FEATURES = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]
VALID = {
    "step": 12,
    "type": "TRANSFER",
    "amount": 175.5,
    "oldbalanceOrg": 400.0,
    "oldbalanceDest": 25.0,
}


class IdentityPreprocessor:
    def __init__(self):
        self.seen_columns = None

    def transform(self, data):
        self.seen_columns = list(data.columns)
        return np.zeros((len(data), len(FEATURES)))


class ReorderedClassModel:
    classes_ = np.array([1, 0])

    def predict_proba(self, data):
        return np.tile([0.93, 0.07], (len(data), 1))


def test_saved_artifacts_follow_metadata_feature_contract():
    assert service.FEATURES == FEATURES
    assert service.preprocessor.feature_names_in_.tolist() == FEATURES
    assert service.model.classes_.tolist() == [0, 1]


def test_single_and_batch_predictions_match_for_same_transaction():
    single = service.predict_transaction(VALID)
    batch = service.predict_batch(pd.DataFrame([VALID])).iloc[0]

    assert single["fraud_probability"] == pytest.approx(batch["fraud_probability"])
    assert single["prediction"] == batch["prediction"]
    assert single["threshold"] == batch["threshold"] == service.THRESHOLD


def test_single_and_batch_normalize_transaction_type_consistently():
    transaction = {**VALID, "type": " transfer "}

    single = service.predict_transaction(transaction)
    batch = service.predict_batch(pd.DataFrame([transaction])).iloc[0]

    assert single["fraud_probability"] == pytest.approx(batch["fraud_probability"])
    assert TransactionInput(**transaction).type == "TRANSFER"


@pytest.mark.parametrize("invalid_type", [None, "", "OTHER", 7])
def test_single_and_batch_reject_invalid_transaction_types(invalid_type):
    transaction = {**VALID, "type": invalid_type}

    with pytest.raises(ValueError, match="Invalid transaction types"):
        service.predict_transaction(transaction)
    with pytest.raises(ValueError, match="Invalid transaction types"):
        service.predict_batch(pd.DataFrame([transaction]))


def test_request_schema_rejects_unknown_transaction_type():
    with pytest.raises(ValueError):
        TransactionInput(**{**VALID, "type": "OTHER"})


@pytest.mark.parametrize("feature", ["amount", "oldbalanceOrg", "oldbalanceDest"])
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_request_schema_rejects_nonfinite_values(feature, invalid_value):
    with pytest.raises(ValueError):
        TransactionInput(**{**VALID, feature: invalid_value})


@pytest.mark.parametrize("feature", ["step", "amount", "oldbalanceOrg", "oldbalanceDest"])
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_single_and_batch_reject_nonfinite_numeric_values(feature, invalid_value):
    transaction = {**VALID, feature: invalid_value}

    with pytest.raises(ValueError, match=feature):
        service.predict_transaction(transaction)
    with pytest.raises(ValueError, match=feature):
        service.predict_batch(pd.DataFrame([transaction]))


@pytest.mark.parametrize("feature", ["amount", "oldbalanceOrg", "oldbalanceDest"])
def test_single_and_batch_reject_negative_amounts_and_balances(feature):
    transaction = {**VALID, feature: -1.0}

    with pytest.raises(ValueError, match=feature):
        service.predict_transaction(transaction)
    with pytest.raises(ValueError, match=feature):
        service.predict_batch(pd.DataFrame([transaction]))


@pytest.mark.parametrize("step", [0, -1, 1.5])
def test_single_and_batch_reject_invalid_steps(step):
    transaction = {**VALID, "step": step}

    with pytest.raises(ValueError, match="step"):
        service.predict_transaction(transaction)
    with pytest.raises(ValueError, match="step"):
        service.predict_batch(pd.DataFrame([transaction]))


@pytest.mark.parametrize("missing_feature", FEATURES)
def test_single_and_batch_reject_missing_features(missing_feature):
    transaction = {key: value for key, value in VALID.items() if key != missing_feature}

    with pytest.raises(ValueError, match="Missing required columns"):
        service.predict_transaction(transaction)
    with pytest.raises(ValueError, match="Missing required columns"):
        service.predict_batch(pd.DataFrame([transaction]))


def test_batch_rejects_duplicate_columns_and_empty_data():
    duplicate_columns = pd.DataFrame(
        [[12, 12, "TRANSFER", 175.5, 400.0, 25.0]],
        columns=[
            "step", "step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"
        ],
    )
    with pytest.raises(ValueError, match="duplicate"):
        service.predict_batch(duplicate_columns)
    with pytest.raises(ValueError, match="no transactions"):
        service.predict_batch(pd.DataFrame(columns=FEATURES))


def test_batch_preserves_extra_columns_without_using_them_as_model_features(monkeypatch):
    preprocessor = IdentityPreprocessor()
    monkeypatch.setattr(service, "preprocessor", preprocessor)
    monkeypatch.setattr(service, "model", ReorderedClassModel())
    frame = pd.DataFrame([{**VALID, "merchant_note": "keep me", "isFraud": 1}])

    result = service.predict_batch(frame)

    assert result.loc[0, "merchant_note"] == "keep me"
    assert result.loc[0, "isFraud"] == 1
    assert preprocessor.seen_columns == FEATURES
    assert result.loc[0, "fraud_probability"] == pytest.approx(0.93)
    assert result.loc[0, "prediction"] == "FRAUD"


def test_single_prediction_resolves_probability_by_fraud_class_label(monkeypatch):
    preprocessor = IdentityPreprocessor()
    monkeypatch.setattr(service, "preprocessor", preprocessor)
    monkeypatch.setattr(service, "model", ReorderedClassModel())

    result = service.predict_transaction(VALID)

    assert preprocessor.seen_columns == FEATURES
    assert result["fraud_probability"] == pytest.approx(0.93)
    assert result["prediction"] == "FRAUD"


def test_prediction_fails_if_fraud_class_is_missing(monkeypatch):
    class NoFraudClassModel:
        classes_ = np.array([0, 2])

    monkeypatch.setattr(service, "preprocessor", IdentityPreprocessor())
    monkeypatch.setattr(service, "model", NoFraudClassModel())

    with pytest.raises(ValueError, match="fraud class 1"):
        service.predict_transaction(VALID)


class FixedProbabilityModel:
    classes_ = np.array([1, 0])

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict_proba(self, data):
        return self.probabilities


def test_batch_preserves_input_row_number_columns():
    frame = pd.DataFrame([
        {**VALID, "row_number": "source-1", "prediction_row_number": "source-a"},
        {**VALID, "row_number": "source-2", "prediction_row_number": "source-b"},
    ])

    result = service.predict_batch(frame)

    assert result["row_number"].tolist() == ["source-1", "source-2"]
    assert result["prediction_row_number"].tolist() == ["source-a", "source-b"]
    assert result["prediction_row_number_2"].tolist() == [1, 2]


def test_model_probability_output_must_be_two_dimensional(monkeypatch):
    monkeypatch.setattr(service, "preprocessor", IdentityPreprocessor())
    monkeypatch.setattr(service, "model", FixedProbabilityModel([0.7, 0.3]))

    with pytest.raises(ValueError, match="2D array"):
        service.predict_transaction(VALID)


def test_model_probability_row_count_must_match_transactions(monkeypatch):
    monkeypatch.setattr(service, "preprocessor", IdentityPreprocessor())
    monkeypatch.setattr(
        service, "model", FixedProbabilityModel(np.array([[0.7, 0.3]]))
    )

    with pytest.raises(ValueError, match="row count.*transaction count"):
        service.predict_batch(pd.DataFrame([VALID, VALID]))


def test_model_probability_column_count_must_match_model_classes(monkeypatch):
    monkeypatch.setattr(service, "preprocessor", IdentityPreprocessor())
    monkeypatch.setattr(
        service, "model", FixedProbabilityModel(np.array([[0.7]]))
    )

    with pytest.raises(ValueError, match="class-column count.*model classes"):
        service.predict_transaction(VALID)


@pytest.mark.parametrize(
    "probabilities",
    [
        [[np.nan, 0.3]],
        [[np.inf, 0.3]],
        [[-np.inf, 0.3]],
        [[-0.01, 1.01]],
        [["invalid", 0.3]],
    ],
)
def test_model_probabilities_must_be_finite_numeric_and_in_range(
    monkeypatch, probabilities
):
    monkeypatch.setattr(service, "preprocessor", IdentityPreprocessor())
    monkeypatch.setattr(
        service,
        "model",
        FixedProbabilityModel(np.asarray(probabilities, dtype=object)),
    )

    with pytest.raises(ValueError, match="Model"):
        service.predict_transaction(VALID)
