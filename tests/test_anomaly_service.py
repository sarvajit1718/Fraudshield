import numpy as np
import pandas as pd
import pytest

from backend.app.services import anomaly_service as service


def test_historical_features_follow_notebook_formula():
    frame = pd.DataFrame([
        {
            "step": 2,
            "type": "TRANSFER",
            "amount": 10.0,
            "nameDest": "B",
            "oldbalanceOrg": 100.0,
            "oldbalanceDest": 0.0,
        },
        {
            "step": 1,
            "type": "TRANSFER",
            "amount": 10.0,
            "nameDest": "A",
            "oldbalanceOrg": 100.0,
            "oldbalanceDest": 0.0,
        },
    ])

    result = service.generate_historical_anomaly_features(frame)

    assert result["step"].tolist() == [1, 2]
    assert result["mad_score"].tolist() == [0.0, 0.0]
    assert result["amount_mad_flag"].tolist() == [0, 0]
    assert result["receiver_in_degree"].tolist() == [0, 0]


def test_multiple_transactions_in_same_step_use_prior_history_only():
    frame = pd.DataFrame([
        {
            "step": 1,
            "type": "TRANSFER",
            "amount": amount,
            "nameDest": receiver,
        }
        for amount, receiver in [
            (10.0, "A"),
            (11.0, "A"),
            (12.0, "B"),
        ]
    ])

    result = service.generate_historical_anomaly_features(frame)

    assert result["receiver_in_degree"].tolist() == [0, 0, 0]
    assert result["mad_score"].tolist() == [0.0, 0.0, 0.0]


def test_history_updates_after_complete_step():
    frame = pd.DataFrame([
        {"step": 2, "type": "TRANSFER", "amount": 12.0, "nameDest": "A"},
        {"step": 1, "type": "TRANSFER", "amount": 10.0, "nameDest": "A"},
        {"step": 1, "type": "TRANSFER", "amount": 11.0, "nameDest": "B"},
    ])

    result = service.generate_historical_anomaly_features(frame)

    assert result.loc[0, "receiver_in_degree"] == 0
    assert result.loc[1, "receiver_in_degree"] == 0
    assert result.loc[2, "receiver_in_degree"] == 1
    assert result.loc[2, "mad_score"] == 0.0


def test_enough_history_mad_formula_and_receiver_counts():
    amounts = list(np.linspace(10.0, 19.0, 10))
    frame = pd.DataFrame([
        {
            "step": 1,
            "type": "TRANSFER",
            "amount": amount,
            "nameDest": f"R{i}",
        }
        for i, amount in enumerate(amounts)
    ])
    frame = pd.concat([
        frame,
        pd.DataFrame([{
            "step": 2,
            "type": "TRANSFER",
            "amount": 100.0,
            "nameDest": "R0",
        }]),
    ], ignore_index=True)

    result = service.generate_historical_anomaly_features(frame)
    mad_score = result.iloc[-1]["mad_score"]

    assert mad_score > 0
    assert result.iloc[-1]["amount_mad_flag"] == 1
    assert result.iloc[-1]["receiver_in_degree"] == 1


def test_unseen_type_and_receiver_are_safe():
    frame = pd.DataFrame([{
        "step": 1.0,
        "type": "DEBIT",
        "amount": 100.0,
        "nameDest": "NEW-ACCOUNT",
    }])

    result = service.generate_historical_anomaly_features(frame)

    assert result.iloc[0]["mad_score"] == 0.0
    assert result.iloc[0]["amount_mad_flag"] == 0
    assert result.iloc[0]["receiver_in_degree"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"step": 0},
        {"step": 1.5},
        {"amount": -1},
        {"amount": np.inf},
        {"type": "UNKNOWN"},
        {"nameDest": None},
    ],
)
def test_historical_feature_validation(changes):
    frame = pd.DataFrame([{
        "step": 1.0,
        "type": "TRANSFER",
        "amount": 10.0,
        "nameDest": "A",
    }])
    frame.loc[0, changes.keys()] = list(changes.values())

    with pytest.raises(ValueError):
        service.generate_historical_anomaly_features(frame)


def test_training_feature_order_and_model_signal(monkeypatch):
    class TestScaler:
        def transform(self, frame):
            assert frame.columns.tolist() == service.FEATURES
            return frame.to_numpy(dtype=float)

    class TestModel:
        def decision_function(self, values):
            return np.array([-0.12])

    monkeypatch.setattr(service, "scaler", TestScaler())
    monkeypatch.setattr(service, "model", TestModel())

    transaction = {
        "step": 500,
        "amount": 150000.0,
        "oldbalanceOrg": 200000.0,
        "oldbalanceDest": 50000.0,
        "mad_score": 1.5,
        "amount_mad_flag": 0,
        "receiver_in_degree": 5,
    }
    result = service.detect_anomaly(transaction)

    assert result["anomaly_score"] == pytest.approx(0.12)
    assert result["threshold"] == service.THRESHOLD
    assert result["is_anomaly"] is (0.12 >= service.THRESHOLD)
    assert result["signal_type"] == "experimental_isolation_forest"


@pytest.mark.parametrize(
    "changes",
    [
        {"step": 0},
        {"amount": np.inf},
        {"mad_score": np.nan},
        {"amount_mad_flag": 2},
        {"receiver_in_degree": -1},
    ],
)
def test_anomaly_transaction_validation(changes):
    transaction = {
        "step": 500,
        "amount": 150000.0,
        "oldbalanceOrg": 200000.0,
        "oldbalanceDest": 50000.0,
        "mad_score": 1.5,
        "amount_mad_flag": 0,
        "receiver_in_degree": 5,
    }
    transaction.update(changes)

    with pytest.raises(ValueError):
        service.detect_anomaly(transaction)


def test_batch_anomaly_generation_and_detection_remain_experimental():
    frame = pd.DataFrame([
        {
            "step": 1,
            "type": "TRANSFER",
            "amount": 100.0,
            "oldbalanceOrg": 500.0,
            "oldbalanceDest": 100.0,
            "nameDest": "A",
        },
        {
            "step": 2,
            "type": "TRANSFER",
            "amount": 200.0,
            "oldbalanceOrg": 400.0,
            "oldbalanceDest": 300.0,
            "nameDest": "B",
        },
    ])

    historical = service.generate_historical_anomaly_features(frame)
    result = service.detect_anomaly_batch(historical)

    assert len(result) == 2
    assert "anomaly_score" in result
    assert "is_anomaly" in result
    assert set(result["anomaly_signal_type"]) == {
        "experimental_isolation_forest"
    }
