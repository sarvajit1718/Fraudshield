import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas.network import NetworkResponse
from backend.app.services import network_service
from backend.migrate_network_db import migrate_database


def create_network_db(path):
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
        "CREATE INDEX idx_transactions_sender ON transactions(nameOrig)"
    )
    connection.execute(
        "CREATE INDEX idx_transactions_receiver ON transactions(nameDest)"
    )
    connection.commit()
    connection.close()


@pytest.fixture
def network_db(tmp_path):
    path = tmp_path / "network.db"
    create_network_db(path)
    connection = sqlite3.connect(path)
    connection.executemany(
        """
        INSERT INTO transactions
        (id, step, type, amount, nameOrig, nameDest, isFraud)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, 10, "TRANSFER", 100.0, "A", "B", 0),
            (2, 11, "TRANSFER", 50.0, "A", "B", 1),
            (3, 12, "PAYMENT", 25.0, "A", "B", 0),
            (4, 13, "CASH_OUT", 75.0, "C", "A", 1),
        ],
    )
    connection.commit()
    connection.close()
    return path


def test_repeated_transactions_and_fraud_labels_are_aggregated(network_db):
    result = network_service.get_account_network("A", 50, 0, network_db)

    transfer_edges = [
        edge for edge in result["graph"]["edges"]
        if edge["source"] == "A"
        and edge["target"] == "B"
        and edge["transaction_type"] == "TRANSFER"
    ]
    assert len(transfer_edges) == 1
    assert transfer_edges[0]["amount"] == 150.0
    assert transfer_edges[0]["transaction_count"] == 2
    assert transfer_edges[0]["fraud_count"] == 1
    assert transfer_edges[0]["is_fraud"] is True

    assert result["outgoing_transactions"] == 3
    assert result["incoming_transactions"] == 1
    assert result["fraud_transactions"] == 2


def test_mixed_transaction_types_remain_separate(network_db):
    result = network_service.get_account_network("A", 50, 0, network_db)

    ab_edges = [
        edge for edge in result["graph"]["edges"]
        if edge["source"] == "A" and edge["target"] == "B"
    ]
    types = {edge["transaction_type"] for edge in ab_edges}

    assert types == {"TRANSFER", "PAYMENT"}
    assert len(ab_edges) == 2


def test_direction_and_connected_account_are_correct(network_db):
    outgoing = network_service.get_account_network("A", 50, 0, network_db)
    incoming = network_service.get_account_network("B", 50, 0, network_db)

    assert {item["direction"] for item in outgoing["connections"]} == {
        "OUTGOING",
        "INCOMING",
    }
    assert {item["direction"] for item in incoming["connections"]} == {
        "INCOMING",
    }
    assert incoming["incoming_transactions"] == 3


def test_unknown_account_returns_empty_statistics(network_db):
    result = network_service.get_account_network("UNKNOWN", 50, 0, network_db)

    assert result["total_transactions"] == 0
    assert result["connections"] == []
    assert result["graph"]["nodes"] == [{"id": "UNKNOWN", "type": "investigated"}]
    assert result["graph_is_complete"] is True
    assert result["legitimate_transactions"] == 0


def test_pagination_and_graph_completeness(network_db):
    first = network_service.get_account_network("A", 2, 0, network_db)
    second = network_service.get_account_network("A", 2, 2, network_db)

    assert first["returned_transactions"] == 2
    assert first["has_next"] is True
    assert first["next_offset"] == 2
    assert first["graph_is_complete"] is False
    assert first["graph_representation"] == "partial paginated account network"

    assert second["returned_transactions"] == 2
    assert second["has_previous"] is True
    assert second["previous_offset"] == 0


@pytest.mark.parametrize(
    "account_id",
    ["", "   ", None, 123],
)
def test_invalid_account_ids_are_rejected(network_db, account_id):
    with pytest.raises(ValueError, match="Account ID"):
        network_service.get_account_network(
            account_id,
            db_path=network_db,
        )


@pytest.mark.parametrize(
    "limit,offset",
    [(0, 0), (201, 0), (10, -1), (True, 0)],
)
def test_invalid_pagination_is_rejected(network_db, limit, offset):
    with pytest.raises(ValueError):
        network_service.get_account_network(
            "A",
            limit,
            offset,
            network_db,
        )


def test_database_unavailable_is_explicit(tmp_path):
    missing_db = tmp_path / "missing.db"

    with pytest.raises(network_service.NetworkDatabaseUnavailable):
        network_service.get_account_network("A", db_path=missing_db)


def test_api_unknown_account_returns_404(monkeypatch, network_db):
    monkeypatch.setattr(network_service, "DB_PATH", network_db)
    client = TestClient(app)

    response = client.get("/network/UNKNOWN")

    assert response.status_code == 404
    assert response.json()["detail"] == "No transactions found for this account"


def test_api_database_unavailable_returns_503(monkeypatch, tmp_path):
    monkeypatch.setattr(
        network_service,
        "DB_PATH",
        tmp_path / "missing.db",
    )
    client = TestClient(app)

    response = client.get("/network/A")

    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"].lower()


def test_network_response_schema_accepts_backward_compatible_result(network_db):
    result = network_service.get_account_network("A", 50, 0, network_db)
    response = NetworkResponse.model_validate(result)

    assert response.account_id == "A"
    assert response.graph_is_complete is True
    assert response.signal_context["ground_truth"] == "Dataset isFraud labels"
    assert response.connections


def test_network_migration_dry_run_is_non_destructive(network_db, tmp_path):
    dry_run = migrate_database(
        network_db,
        tmp_path / "backups",
        apply=False,
    )

    assert dry_run["applied"] is False
    assert dry_run["planned_indexes"] == [
        "idx_transactions_sender_step",
        "idx_transactions_receiver_step",
    ]

    connection = sqlite3.connect(network_db)
    indexes = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='index'"
    ).fetchall()
    connection.close()
    assert ("idx_transactions_sender_step",) not in indexes
    assert ("idx_transactions_receiver_step",) not in indexes


def test_network_migration_apply_creates_indexes_and_backup(network_db, tmp_path):
    result = migrate_database(
        network_db,
        tmp_path / "backups",
        apply=True,
    )

    assert result["applied"] is True
    assert __import__("pathlib").Path(result["backup"]).exists()
    assert "idx_transactions_sender_step" in result["timings_seconds"]
    assert "idx_transactions_receiver_step" in result["timings_seconds"]

    connection = sqlite3.connect(network_db)
    indexes = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )
    }
    connection.close()
    assert "idx_transactions_sender_step" in indexes
    assert "idx_transactions_receiver_step" in indexes
