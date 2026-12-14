from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.storage.db import migrate_forward_db


def backup_sqlite_db(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(src_path))
    dst = sqlite3.connect(str(dst_path))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WAL-safe backup and migrate legacy forward_test.db into data/btc_sniper.db."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--remove-legacy", action="store_true")
    args = parser.parse_args()

    data_dir: Path = args.data_dir
    unified_db = data_dir / "btc_sniper.db"
    forward_db = data_dir / "forward_test.db"

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = data_dir / "backups" / ts
    for db_file in (unified_db, forward_db):
        if db_file.exists():
            backup_sqlite_db(db_file, backup_dir / db_file.name)
            print(f"[Backup] {db_file} -> {backup_dir / db_file.name}")

    counts = migrate_forward_db(forward_db, unified_db)
    print(f"[Migrated] {unified_db} row counts: {counts}")

    if args.remove_legacy and forward_db.exists():
        if counts.get("round_predictions", 0) == 0 and counts.get("manual_trades", 0) == 0:
            raise RuntimeError("Refusing to remove legacy forward_test.db: migrated counts are 0")
        for p in data_dir.glob("forward_test.db*"):
            p.unlink()
            print(f"[Removed] {p}")


if __name__ == "__main__":
    main()
