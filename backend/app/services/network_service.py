
from pathlib import Path
import sqlite3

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

        # Calculate complete account statistics
        stats = connection.execute("""
            SELECT
                COUNT(*) AS total_transactions,
                SUM(CASE WHEN direction = 'INCOMING' THEN 1 ELSE 0 END)
                    AS incoming_transactions,
                SUM(CASE WHEN direction = 'OUTGOING' THEN 1 ELSE 0 END)
                    AS outgoing_transactions,
                SUM(isFraud) AS fraud_transactions
            FROM (
                SELECT
                    'OUTGOING' AS direction,
                    isFraud
                FROM transactions
                WHERE nameOrig = ?

                UNION ALL

                SELECT
                    'INCOMING' AS direction,
                    isFraud
                FROM transactions
                WHERE nameDest = ?
            )
        """, (account_id, account_id)).fetchone()

        total = stats["total_transactions"]
        incoming_count = stats["incoming_transactions"] or 0
        outgoing_count = stats["outgoing_transactions"] or 0
        fraud_count = stats["fraud_transactions"] or 0

        # Fetch only the requested page
        rows = connection.execute("""
            SELECT *
            FROM (
                SELECT
                    id,
                    nameDest AS connected_account,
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
                    nameOrig AS connected_account,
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

        connections = [
            {
                "connected_account": row["connected_account"],
                "direction": row["direction"],
                "amount": float(row["amount"]),
                "step": int(row["step"]),
                "transaction_type": row["transaction_type"],
                "is_fraud": bool(row["is_fraud"])
            }
            for row in rows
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
        "connections": connections
    }
