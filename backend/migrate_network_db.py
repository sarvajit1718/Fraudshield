import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sqlite3
import time


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "processed" / "transactions.db"
BACKUP_DIR = PROJECT_ROOT / "data" / "backups"


INDEXES = [
    (
        "idx_transactions_sender_step",
        "CREATE INDEX IF NOT EXISTS idx_transactions_sender_step "
        "ON transactions(nameOrig, step, id)",
    ),
    (
        "idx_transactions_receiver_step",
        "CREATE INDEX IF NOT EXISTS idx_transactions_receiver_step "
        "ON transactions(nameDest, step, id)",
    ),
]


def disk_free_bytes(directory: Path) -> int:
    return shutil.disk_usage(directory).free


def create_backup(database_path: Path, backup_directory: Path) -> Path:
    backup_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_path = backup_directory / f"{database_path.name}.{timestamp}.backup"

    source = sqlite3.connect(database_path)
    backup = sqlite3.connect(backup_path)
    try:
        source.backup(backup)
    finally:
        backup.close()
        source.close()
    return backup_path


def restore_backup(database_path: Path, backup_path: Path) -> None:
    restored = sqlite3.connect(database_path)
    backup = sqlite3.connect(backup_path)
    try:
        backup.backup(restored)
    finally:
        backup.close()
        restored.close()


def apply_indexes(database_path: Path) -> dict:
    connection = sqlite3.connect(database_path)
    timings = {}
    try:
        for index_name, sql in INDEXES:
            start = time.perf_counter()
            connection.execute(sql)
            connection.commit()
            timings[index_name] = time.perf_counter() - start

        sender_plan = connection.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT id FROM transactions "
            "WHERE nameOrig = ? ORDER BY step ASC, id ASC "
            "LIMIT 50",
            ("EXAMPLE_ACCOUNT",),
        ).fetchall()
        receiver_plan = connection.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT id FROM transactions "
            "WHERE nameDest = ? ORDER BY step ASC, id ASC "
            "LIMIT 50",
            ("EXAMPLE_ACCOUNT",),
        ).fetchall()
    finally:
        connection.close()

    return {
        "timings_seconds": timings,
        "sender_query_plan": sender_plan,
        "receiver_query_plan": receiver_plan,
    }


def migrate_database(
    database_path: Path,
    backup_directory: Path,
    apply: bool,
) -> dict:
    database_path = Path(database_path)
    backup_directory = Path(backup_directory)

    if not database_path.exists():
        raise FileNotFoundError(f"Database not found: {database_path}")

    database_size = database_path.stat().st_size
    free_space = disk_free_bytes(backup_directory.parent)
    if free_space < database_size * 2:
        raise RuntimeError(
            "Insufficient disk space: migration requires at least "
            f"{database_size * 2:,} bytes."
        )

    if not apply:
        return {
            "applied": False,
            "database": str(database_path),
            "database_size_bytes": database_size,
            "required_free_bytes": database_size * 2,
            "available_free_bytes": free_space,
            "planned_indexes": [name for name, _ in INDEXES],
        }

    backup_path = create_backup(database_path, backup_directory)
    try:
        result = apply_indexes(database_path)
    except Exception:
        restore_backup(database_path, backup_path)
        raise

    return {
        "applied": True,
        "database": str(database_path),
        "backup": str(backup_path),
        **result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Safely add network query indexes to the SQLite database."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Create a backup and apply the indexes.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DB_PATH,
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=BACKUP_DIR,
    )
    args = parser.parse_args()

    result = migrate_database(
        args.database,
        args.backup_dir,
        args.apply,
    )
    print(result)


if __name__ == "__main__":
    main()
