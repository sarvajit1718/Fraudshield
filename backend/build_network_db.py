
from pathlib import Path
import sqlite3
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = PROJECT_ROOT / "data" / "paysim.csv"

DB_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transactions.db"
)

COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "nameDest",
    "isFraud"
]

def build_database():

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Connect to SQLite
    connection = sqlite3.connect(DB_PATH)

    try:
        cursor = connection.cursor()

        # Bulk-import optimisation settings.
        # This database is rebuildable from the original CSV.
        cursor.execute("PRAGMA journal_mode = OFF")
        cursor.execute("PRAGMA synchronous = OFF")
        cursor.execute("PRAGMA temp_store = MEMORY")
        cursor.execute("PRAGMA cache_size = -200000")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY,
                step INTEGER NOT NULL,
                type TEXT NOT NULL,
                amount REAL NOT NULL,
                nameOrig TEXT NOT NULL,
                nameDest TEXT NOT NULL,
                isFraud INTEGER NOT NULL
            )
        """)

        # Start clean if rebuilding
        cursor.execute("DELETE FROM transactions")
        connection.commit()

        total_rows = 0
        batch_size = 100_000

        print("Starting CSV import...")

        for chunk in pd.read_csv(
            CSV_PATH,
            usecols=COLUMNS,
            chunksize=batch_size
        ):

            rows = [
                (
                    int(step),
                    str(transaction_type),
                    float(amount),
                    str(sender),
                    str(receiver),
                    int(fraud)
                )
                for step, transaction_type, amount,
                    sender, receiver, fraud
                in chunk.itertuples(index=False, name=None)
            ]

            cursor.executemany("""
                INSERT INTO transactions (
                    step,
                    type,
                    amount,
                    nameOrig,
                    nameDest,
                    isFraud
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, rows)

            total_rows += len(rows)
            connection.commit()

            print(f"Imported {total_rows:,} transactions")

        print("\nCreating account indexes...")

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_transactions_sender
            ON transactions(nameOrig)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_transactions_receiver
            ON transactions(nameDest)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_transactions_sender_step
            ON transactions(nameOrig, step, id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_transactions_receiver_step
            ON transactions(nameDest, step, id)
        """)

        connection.commit()

        print("\nDatabase build complete!")
        print(f"Total transactions: {total_rows:,}")
        print(f"Database location: {DB_PATH}")
        print(
            f"Database size: "
            f"{DB_PATH.stat().st_size / (1024**2):.2f} MB"
        )

    finally:
        connection.close()


if __name__ == "__main__":
    build_database()

