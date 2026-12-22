from pathlib import Path
import sqlite3
from typing import Optional

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = PROJECT_ROOT / "data" / "processed" / "transactions.db"


class NetworkDatabaseUnavailable(RuntimeError):
    pass


def _validate_pagination(limit: int, offset: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 200:
        raise ValueError("Limit must be between 1 and 200.")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("Offset must be zero or greater.")


def get_account_network(
    account_id: str,
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> dict:
    if not isinstance(account_id, str) or not account_id.strip():
        raise ValueError("Account ID must not be empty.")
    account_id = account_id.strip()
    _validate_pagination(limit, offset)

    database_path = db_path or DB_PATH
    if not Path(database_path).exists():
        raise NetworkDatabaseUnavailable("Network database is not available")

    try:
        connection = sqlite3.connect(database_path)
        connection.row_factory = sqlite3.Row

        stats = connection.execute("""
            SELECT
                COUNT(*) AS total_transactions,
                SUM(CASE WHEN direction = 'INCOMING' THEN 1 ELSE 0 END)
                    AS incoming_transactions,
                SUM(CASE WHEN direction = 'OUTGOING' THEN 1 ELSE 0 END)
                    AS outgoing_transactions,
                SUM(is_fraud) AS fraud_transactions
            FROM (
                SELECT 'OUTGOING' AS direction, isFraud AS is_fraud
                FROM transactions
                WHERE nameOrig = ?
                UNION ALL
                SELECT 'INCOMING' AS direction, isFraud AS is_fraud
                FROM transactions
                WHERE nameDest = ?
            )
        """, (account_id, account_id)).fetchone()

        total = int(stats["total_transactions"] or 0)
        incoming_count = int(stats["incoming_transactions"] or 0)
        outgoing_count = int(stats["outgoing_transactions"] or 0)
        fraud_count = int(stats["fraud_transactions"] or 0)

        rows = connection.execute("""
            SELECT *
            FROM (
                SELECT
                    id,
                    nameOrig AS source,
                    nameDest AS target,
                    'OUTGOING' AS direction,
                    amount,
                    step,
                    type AS transaction_type,
                    isFraud AS is_fraud
                FROM transactions
                WHERE nameOrig = ?
                UNION ALL
                SELECT
                    id,
                    nameOrig AS source,
                    nameDest AS target,
                    'INCOMING' AS direction,
                    amount,
                    step,
                    type AS transaction_type,
                    isFraud AS is_fraud
                FROM transactions
                WHERE nameDest = ?
            )
            ORDER BY step ASC, id ASC
            LIMIT ? OFFSET ?
        """, (account_id, account_id, limit, offset)).fetchall()
    except sqlite3.DatabaseError as exc:
        raise NetworkDatabaseUnavailable("Network database is unavailable") from exc
    finally:
        if "connection" in locals():
            connection.close()

    graph = nx.MultiDiGraph()
    graph.add_node(account_id, node_type="investigated")
    connections = []
    relationship_counts = {}

    for row in rows:
        source = row["source"]
        target = row["target"]
        amount = float(row["amount"])
        is_fraud = bool(row["is_fraud"])

        graph.add_node(source, node_type="connected")
        graph.add_node(target, node_type="connected")
        graph.nodes[account_id]["node_type"] = "investigated"

        relationship_key = (
            source,
            target,
            row["direction"],
            row["transaction_type"],
        )
        relationship = relationship_counts.setdefault(
            relationship_key,
            {
                "amount": 0.0,
                "transaction_count": 0,
                "fraud_count": 0,
            },
        )
        relationship["amount"] += amount
        relationship["transaction_count"] += 1
        relationship["fraud_count"] += int(is_fraud)

        connections.append({
            "connected_account": (
                target if row["direction"] == "OUTGOING" else source
            ),
            "direction": row["direction"],
            "amount": amount,
            "step": int(row["step"]),
            "transaction_type": row["transaction_type"],
            "is_fraud": is_fraud,
        })

    graph_edges = []
    for (
        source,
        target,
        direction,
        transaction_type,
    ), relationship in relationship_counts.items():
        graph.add_edge(
            source,
            target,
            key=f"{direction}:{transaction_type}",
            amount=relationship["amount"],
            transaction_count=relationship["transaction_count"],
            fraud_count=relationship["fraud_count"],
            is_fraud=relationship["fraud_count"] > 0,
            direction=direction,
            transaction_type=transaction_type,
        )
        graph_edges.append({
            "source": source,
            "target": target,
            "amount": relationship["amount"],
            "transaction_count": relationship["transaction_count"],
            "fraud_count": relationship["fraud_count"],
            "direction": direction,
            "transaction_type": transaction_type,
            "transaction_types": [transaction_type],
            "is_fraud": relationship["fraud_count"] > 0,
        })

    graph_nodes = [
        {"id": node, "type": attributes["node_type"]}
        for node, attributes in graph.nodes(data=True)
    ]

    returned = len(connections)
    next_offset = offset + returned if offset + returned < total else None
    previous_offset = max(0, offset - limit)
    graph_is_complete = returned == total and offset == 0

    return {
        "account_id": account_id,
        "total_transactions": total,
        "incoming_transactions": incoming_count,
        "outgoing_transactions": outgoing_count,
        "fraud_transactions": fraud_count,
        "legitimate_transactions": total - fraud_count,
        "limit": limit,
        "offset": offset,
        "returned_transactions": returned,
        "next_offset": next_offset,
        "previous_offset": previous_offset if offset > 0 else None,
        "has_previous": offset > 0,
        "has_next": next_offset is not None,
        "graph_is_complete": graph_is_complete,
        "graph_representation": (
            "complete paginated account network"
            if graph_is_complete
            else "partial paginated account network"
        ),
        "signal_context": {
            "ground_truth": "Dataset isFraud labels",
            "random_forest": "Not included in network data",
            "isolation_forest": "Not included in network data",
        },
        "connections": connections,
        "graph": {
            "nodes": graph_nodes,
            "edges": graph_edges,
        },
    }
