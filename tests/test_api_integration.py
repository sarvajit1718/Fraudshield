import io
import sqlite3

import pytest
from fastapi.testclient import TestClient

import backend.app.main as main_module
from backend.app.main import app
from backend.app.services import network_service


client = TestClient(app)


VALID_TRANSACTION = {
    "step": 12,
    "type": "TRANSFER",
    "amount": 175.5,
    "oldbalanceOrg": 400.0,
    "oldbalanceDest": 25.0,
}

VALID_ANOMALY = {
    "step": 500,
    "amount": 150000.0,
    "oldbalanceOrg": 200000.0,
    "oldbalanceDest": 50000.0,
    "mad_score": 1.5,
    "amount_mad_flag": 0,
    "receiver_in_degree": 5,
}


def test_health_is_accurate_liveness_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_readiness_reports_artifact_components():
    response = client.get("/ready")

    assert response.status_code in (200, 503)
    body = response.json()
    assert body["status"] in ("ready", "not_ready")
    assert set(body["components"]) == {
        "prediction_model",
        "anomaly_model",
        "network_database",
    }


def test_readiness_returns_503_when_artifact_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        main_module,
        "MODEL_PATH",
        tmp_path / "missing-model.pkl",
    )

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"]["components"]["prediction_model"] is False


def test_predict_valid_and_invalid_inputs():
    valid = client.post("/predict", json=VALID_TRANSACTION)
    invalid = client.post(
        "/predict",
        json={**VALID_TRANSACTION, "amount": -1},
    )

    assert valid.status_code == 200
    assert set(valid.json()) == {
        "fraud_probability",
        "prediction",
        "threshold",
    }
    assert invalid.status_code == 422


def test_explain_valid_and_invalid_inputs():
    valid = client.post("/explain", json=VALID_TRANSACTION)
    invalid = client.post(
        "/explain",
        json={**VALID_TRANSACTION, "oldbalanceOrg": -1},
    )

    assert valid.status_code == 200
    assert "explanation" in valid.json()
    assert "base_value" in valid.json()
    assert "fraud_probability" in valid.json()
    assert invalid.status_code == 422


def test_anomaly_valid_and_invalid_inputs():
    valid = client.post("/anomaly", json=VALID_ANOMALY)
    invalid = client.post(
        "/anomaly",
        json={**VALID_ANOMALY, "amount_mad_flag": 2},
    )

    assert valid.status_code == 200
    assert valid.json()["signal_type"] == "experimental_isolation_forest"
    assert invalid.status_code == 422


def test_scan_valid_csv_returns_original_columns_and_predictions():
    content = (
        "step,type,amount,oldbalanceOrg,oldbalanceDest,nameOrig,nameDest\n"
        "1,TRANSFER,100,100,0,A,B\n"
        "2,PAYMENT,50,500,100,C,D\n"
    )

    response = client.post(
        "/scan",
        files={"file": ("transactions.csv", content.encode("utf-8"), "text/csv")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["total_transactions"] == 2
    assert body["results"][0]["nameOrig"] == "A"
    assert body["results"][0]["nameDest"] == "B"
    assert "fraud_probability" in body["results"][0]
    assert "anomaly_score" in body["results"][0]
    assert body["results"][0]["anomaly_signal_type"] == (
        "experimental_isolation_forest"
    )


def test_scan_rejects_empty_malformed_duplicate_and_oversized_files():
    empty = client.post(
        "/scan",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    malformed = client.post(
        "/scan",
        files={"file": ("bad.csv", b"not,a,csv\n", "text/csv")},
    )
    missing_columns = client.post(
        "/scan",
        files={
            "file": (
                "missing.csv",
                b"step,type,amount\n1,TRANSFER,100\n",
                "text/csv",
            )
        },
    )
    duplicate = client.post(
        "/scan",
        files={
            "file": (
                "duplicate.csv",
                (
                    b"step,type,step,amount,oldbalanceOrg,oldbalanceDest\n"
                    b"1,TRANSFER,1,100,100,0\n"
                ),
                "text/csv",
            )
        },
    )
    oversized = client.post(
        "/scan",
        files={
            "file": (
                "large.csv",
                b"x" * (20 * 1024 * 1024 + 1),
                "text/csv",
            )
        },
    )

    assert empty.status_code == 400
    assert malformed.status_code == 400
    assert missing_columns.status_code == 422
    assert duplicate.status_code == 400
    assert oversized.status_code == 413


def test_scan_rejects_excessively_wide_csv():
    header = ",".join([f"column_{index}" for index in range(101)])
    response = client.post(
        "/scan",
        files={
            "file": (
                "wide.csv",
                f"{header}\n" + ",".join(["0"] * 101),
                "text/csv",
            )
        },
    )

    assert response.status_code == 400
    assert "100" in response.json()["detail"]


def create_api_network_db(path):
    connection = sqlite3.connect(path)
    connection.execute("""
        CREATE TABLE transactions (
            id INTEGER PRIMARY KEY,
            step INTEGER NOT NULL,
            type TEXT NOT NULL,
            amount REAL NOT NULL,
            nameOrig TEXT NOT NULL,
            nameDest TEXT NOT NULL,
            isFraud INTEGER NOT NULL
        )
    """)
    connection.execute(
        "INSERT INTO transactions "
        "(id,step,type,amount,nameOrig,nameDest,isFraud) "
        "VALUES (1,1,'TRANSFER',100,'A','B',0)"
    )
    connection.commit()
    connection.close()


def test_network_unknown_and_database_unavailable(monkeypatch, tmp_path):
    db_path = tmp_path / "network.db"
    create_api_network_db(db_path)
    monkeypatch.setattr(network_service, "DB_PATH", db_path)

    unknown = client.get("/network/UNKNOWN")
    known = client.get("/network/A?limit=10&offset=0")

    assert unknown.status_code == 404
    assert known.status_code == 200
    assert known.json()["account_id"] == "A"

    monkeypatch.setattr(
        network_service,
        "DB_PATH",
        tmp_path / "missing.db",
    )
    unavailable = client.get("/network/A")
    assert unavailable.status_code == 503


def test_invalid_network_account_and_pagination():
    network = client.get("/network/%20?limit=50&offset=0")
    invalid_limit = client.get("/network/A?limit=0")
    invalid_offset = client.get("/network/A?offset=-1")

    assert network.status_code in (400, 404)
    assert invalid_limit.status_code == 422
    assert invalid_offset.status_code == 422
