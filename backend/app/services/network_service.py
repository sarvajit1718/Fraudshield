
from pathlib import Path
import sqlite3

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transactions.db"
)


def get_account_network(
    account_id: str,
    limit: int = 50,
    offset: int = 0
) -> dict:

    if not DB_PATH.exists():
        raise FileNotFoundError("Network database not found")

    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row

        stats = connection.execute("""
            SELECT
                COUNT(*) AS total_transactions,
                SUM(CASE WHEN direction = 'INCOMING' THEN 1 ELSE 0 END)
                    AS incoming_transactions,
                SUM(CASE WHEN direction = 'OUTGOING' THEN 1 ELSE 0 END)
                    AS outgoing_transactions,
                SUM(isFraud) AS fraud_transactions
            FROM (
                SELECT 'OUTGOING' AS direction, isFraud
                FROM transactions
                WHERE nameOrig = ?

                UNION ALL

                SELECT 'INCOMING' AS direction, isFraud
                FROM transactions
                WHERE nameDest = ?
            )
        """, (account_id, account_id)).fetchone()

        total = stats["total_transactions"] or 0
        incoming_count = stats["incoming_transactions"] or 0
        outgoing_count = stats["outgoing_transactions"] or 0
        fraud_count = stats["fraud_transactions"] or 0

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

    # Construct a directed NetworkX graph from this page.
    graph = nx.DiGraph()

    graph.add_node(account_id, node_type="investigated")

    connections = []

    for row in rows:
        source = row["source"]
        target = row["target"]

        amount = float(row["amount"])
        is_fraud = bool(row["is_fraud"])

        graph.add_node(source, node_type="connected")
        graph.add_node(target, node_type="connected")

        if account_id in (source, target):
            graph.nodes[account_id]["node_type"] = "investigated"

        # Aggregate repeated transactions between the same accounts.
        if graph.has_edge(source, target):
            edge = graph[source][target]
            edge["amount"] += amount
            edge["transaction_count"] += 1
            edge["fraud_count"] += int(is_fraud)
            edge["is_fraud"] = edge["fraud_count"] > 0
        else:
            graph.add_edge(
                source,
                target,
                amount=amount,
                transaction_count=1,
                fraud_count=int(is_fraud),
                is_fraud=is_fraud,
                direction=row["direction"],
                transaction_type=row["transaction_type"],
            )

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

    graph_nodes = [
        {
            "id": node,
            "type": attributes["node_type"],
        }
        for node, attributes in graph.nodes(data=True)
    ]

    graph_edges = [
        {
            "source": source,
            "target": target,
            "amount": attributes["amount"],
            "direction": attributes["direction"],
            "transaction_type": attributes["transaction_type"],
            "is_fraud": attributes["is_fraud"],
        }
        for source, target, attributes in graph.edges(data=True)
    ]

    return {
        "account_id": account_id,
        "total_transactions": total,
        "incoming_transactions": incoming_count,
        "outgoing_transactions": outgoing_count,
        "fraud_transactions": fraud_count,
        "legitimate_transactions": total - fraud_count,
        "limit": limit,
        "offset": offset,
        "returned_transactions": len(connections),
        "connections": connections,
        "graph": {
            "nodes": graph_nodes,
            "edges": graph_edges,
        },
    }
