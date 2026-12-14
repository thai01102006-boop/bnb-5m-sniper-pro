from __future__ import annotations

import gzip
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from app.storage.db import export_sqlite_backup_gzip

try:
    import psycopg
except ImportError:  # pragma: no cover - optional locally when Postgres is unset
    psycopg = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_SNAPSHOT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS db_snapshots (
    id INTEGER PRIMARY KEY,
    gz_blob BYTEA NOT NULL,
    round_count INTEGER NOT NULL DEFAULT 0,
    settled_count INTEGER NOT NULL DEFAULT 0,
    trade_count INTEGER NOT NULL DEFAULT 0,
    updated_at_ms BIGINT NOT NULL
);
"""

LAST_SYNC_STATUS: dict[str, Any] = {
    "enabled": False,
    "ok": None,
    "last_sync_ms": None,
    "round_count": 0,
    "settled_count": 0,
    "trade_count": 0,
    "source": None,
    "error": None,
}


def is_cloud_sync_enabled() -> bool:
    return bool(os.environ.get("DATABASE_URL", "").strip()) and (psycopg is not None)


def get_cloud_sync_status() -> dict[str, Any]:
    out = dict(LAST_SYNC_STATUS)
    out["enabled"] = is_cloud_sync_enabled()
    return out


def inspect_sqlite_counts(path: Path) -> tuple[int, int, int]:
    """Return (round_predictions_count, settled_count, manual_trades_count) or (-1,-1,-1) if invalid."""
    if not path.exists() or path.stat().st_size == 0:
        return (-1, -1, -1)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(path), timeout=5.0)
        chk = conn.execute("PRAGMA quick_check").fetchone()
        if not chk or chk[0] != "ok":
            return (-1, -1, -1)
        n_rounds = int(conn.execute("SELECT COUNT(*) FROM round_predictions").fetchone()[0])
        n_settled = int(
            conn.execute(
                "SELECT COUNT(*) FROM round_predictions WHERE outcome IN ('UP', 'DOWN')"
            ).fetchone()[0]
        )
        n_trades = int(conn.execute("SELECT COUNT(*) FROM manual_trades").fetchone()[0])
        return (n_rounds, n_settled, n_trades)
    except sqlite3.Error:
        return (-1, -1, -1)
    finally:
        if conn is not None:
            conn.close()


def _write_gz_to_sqlite(gz_bytes: bytes, dest_path: Path) -> tuple[int, int, int]:
    raw_db = gzip.decompress(gz_bytes)
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tf.write(raw_db)
        tmp_path = Path(tf.name)
    try:
        counts = inspect_sqlite_counts(tmp_path)
        if counts[0] < 0:
            raise ValueError("Decompressed SQLite backup failed quick_check")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(f"{dest_path}{suffix}").unlink(missing_ok=True)
        shutil.copy2(tmp_path, dest_path)
        return counts
    finally:
        tmp_path.unlink(missing_ok=True)


def _rank_key(counts: tuple[int, int, int]) -> tuple[int, int, int]:
    n_rounds, n_settled, n_trades = counts
    return (n_settled, n_rounds, n_trades)


def restore_from_postgres_or_seed(
    db_path: Path,
    seed_gz_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Restore SQLite state from Render PostgreSQL snapshot (or initial seed if Postgres empty)."""
    local_counts = inspect_sqlite_counts(db_path)
    best_counts = local_counts
    best_source = "local"
    best_gz: Optional[bytes] = None

    db_url = os.environ.get("DATABASE_URL", "").strip()
    pg_counts = (-1, -1, -1)
    if db_url and psycopg is not None:
        try:
            with psycopg.connect(db_url, connect_timeout=10) as pg:
                with pg.cursor() as cur:
                    cur.execute(_SNAPSHOT_TABLE_SQL)
                    row = cur.execute(
                        "SELECT gz_blob, round_count, settled_count, trade_count FROM db_snapshots WHERE id = 1"
                    ).fetchone()
                    pg.commit()
                    if row and row[0]:
                        pg_blob = bytes(row[0])
                        pg_counts = (int(row[1] or 0), int(row[2] or 0), int(row[3] or 0))
                        if _rank_key(pg_counts) > _rank_key(best_counts):
                            best_counts = pg_counts
                            best_source = "postgres"
                            best_gz = pg_blob
        except Exception as exc:
            logger.warning("Postgres snapshot restore skipped (%s)", exc)
            LAST_SYNC_STATUS["error"] = str(exc)

    if seed_gz_path is not None and seed_gz_path.exists() and seed_gz_path.stat().st_size > 0:
        try:
            seed_gz = seed_gz_path.read_bytes()
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
                tf.write(gzip.decompress(seed_gz))
                seed_tmp = Path(tf.name)
            try:
                seed_counts = inspect_sqlite_counts(seed_tmp)
            finally:
                seed_tmp.unlink(missing_ok=True)
            if _rank_key(seed_counts) > _rank_key(best_counts):
                best_counts = seed_counts
                best_source = "seed"
                best_gz = seed_gz
        except Exception as exc:
            logger.warning("Seed snapshot inspect warning (%s)", exc)

    restored = False
    if best_gz is not None and best_source in ("postgres", "seed"):
        try:
            written_counts = _write_gz_to_sqlite(best_gz, db_path)
            best_counts = written_counts
            restored = True
            LAST_SYNC_STATUS.update(
                {
                    "ok": True,
                    "source": best_source,
                    "round_count": written_counts[0],
                    "settled_count": written_counts[1],
                    "trade_count": written_counts[2],
                    "error": None,
                }
            )
            if best_source == "seed" and db_url and psycopg is not None:
                push_snapshot_to_postgres(db_path)
        except Exception as exc:
            logger.warning("Failed writing restored SQLite (%s)", exc)
            LAST_SYNC_STATUS["error"] = str(exc)

    return {
        "restored": restored,
        "source": best_source,
        "rounds": best_counts[0],
        "settled": best_counts[1],
        "trades": best_counts[2],
        "pg_available": bool(db_url and psycopg is not None),
    }


def push_snapshot_to_postgres(db_path: Path) -> dict[str, Any]:
    """Push compressed SQLite snapshot to PostgreSQL with monotonic guard against data loss."""
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if not db_url or psycopg is None:
        return {"pushed": False, "reason": "disabled"}

    if not db_path.exists():
        return {"pushed": False, "reason": "missing_db"}

    try:
        local_counts = inspect_sqlite_counts(db_path)
        if local_counts[0] < 0:
            return {"pushed": False, "reason": "invalid_local_db"}

        gz_bytes, n_rounds, n_trades = export_sqlite_backup_gzip(db_path)
        _, n_settled, _ = local_counts
        now_ms = int(time.time() * 1000)

        with psycopg.connect(db_url, connect_timeout=10) as pg:
            with pg.cursor() as cur:
                cur.execute(_SNAPSHOT_TABLE_SQL)
                row = cur.execute(
                    "SELECT round_count, settled_count, trade_count FROM db_snapshots WHERE id = 1"
                ).fetchone()
                if row is not None:
                    ex_rounds, ex_settled, ex_trades = int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)
                    if ex_settled > n_settled or (
                        ex_settled == n_settled and ex_rounds > n_rounds and ex_trades >= n_trades
                    ):
                        pg.commit()
                        return {
                            "pushed": False,
                            "reason": "monotonic_guard",
                            "existing": (ex_rounds, ex_settled, ex_trades),
                            "local": (n_rounds, n_settled, n_trades),
                        }
                cur.execute(
                    """
                    INSERT INTO db_snapshots (id, gz_blob, round_count, settled_count, trade_count, updated_at_ms)
                    VALUES (1, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        gz_blob = EXCLUDED.gz_blob,
                        round_count = EXCLUDED.round_count,
                        settled_count = EXCLUDED.settled_count,
                        trade_count = EXCLUDED.trade_count,
                        updated_at_ms = EXCLUDED.updated_at_ms
                    """,
                    (psycopg.Binary(gz_bytes), n_rounds, n_settled, n_trades, now_ms),
                )
            pg.commit()

        LAST_SYNC_STATUS.update(
            {
                "enabled": True,
                "ok": True,
                "last_sync_ms": now_ms,
                "round_count": n_rounds,
                "settled_count": n_settled,
                "trade_count": n_trades,
                "source": "postgres",
                "error": None,
            }
        )
        return {
            "pushed": True,
            "rounds": n_rounds,
            "settled": n_settled,
            "trades": n_trades,
            "bytes": len(gz_bytes),
        }
    except Exception as exc:
        logger.warning("Postgres snapshot push failed (%s)", exc)
        LAST_SYNC_STATUS.update({"ok": False, "error": str(exc)})
        return {"pushed": False, "reason": str(exc)}
