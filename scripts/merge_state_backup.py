from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
import time


def _read_gz(gz_path: Path) -> bytes:
    return gzip.decompress(gz_path.read_bytes())


def merge_sqlite_gz(
    existing_gz: Path | None,
    incoming_gz: Path,
    out_gz: Path,
    keep_ticks_hours: int = 24,
) -> dict[str, int | bool]:
    """Merge incoming SQLite snapshot monotonically into existing snapshot without losing history."""
    in_bytes = _read_gz(incoming_gz)
    tmp_files: list[Path] = []

    def _write_tmp(raw: bytes) -> Path:
        tf = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tf.write(raw)
        tf.close()
        p = Path(tf.name)
        tmp_files.append(p)
        return p

    try:
        in_db_path = _write_tmp(in_bytes)
        if existing_gz is not None and existing_gz.exists() and existing_gz.stat().st_size > 0:
            base_db_path = _write_tmp(_read_gz(existing_gz))
        else:
            base_db_path = _write_tmp(in_bytes)
            base_conn = sqlite3.connect(str(base_db_path))
            n_rounds = int(base_conn.execute("SELECT COUNT(*) FROM round_predictions").fetchone()[0])
            base_conn.close()
            out_gz.parent.mkdir(parents=True, exist_ok=True)
            out_gz.write_bytes(gzip.compress(base_db_path.read_bytes(), compresslevel=6))
            return {"base_rounds": 0, "incoming_rounds": n_rounds, "merged_rounds": n_rounds, "changed": True}

        conn = sqlite3.connect(str(base_db_path))
        in_conn = sqlite3.connect(str(in_db_path))
        base_rounds = int(conn.execute("SELECT COUNT(*) FROM round_predictions").fetchone()[0])
        incoming_rounds = int(in_conn.execute("SELECT COUNT(*) FROM round_predictions").fetchone()[0])
        in_conn.close()

        before_changes = conn.total_changes
        conn.execute("ATTACH DATABASE ? AS inc", (str(in_db_path).replace("'", "''"),))

        # 1. rounds: insert new epochs or replace when incoming is SETTLED / richer
        conn.execute(
            """
            INSERT OR REPLACE INTO main.rounds
            SELECT i.*
            FROM inc.rounds i
            LEFT JOIN main.rounds b ON b.epoch = i.epoch
            WHERE b.epoch IS NULL
               OR (b.status != 'SETTLED' AND i.status = 'SETTLED')
               OR (i.updated_at_ms > b.updated_at_ms)
            """
        )

        # 2. round_predictions: keep union by epoch; prefer settled outcome or more captured snapshots
        rp_cols = [r[1] for r in conn.execute("PRAGMA main.table_info(round_predictions)").fetchall()]
        inc_cols = {r[1] for r in conn.execute("PRAGMA inc.table_info(round_predictions)").fetchall()}
        shared_rp_cols = [c for c in rp_cols if c in inc_cols]
        col_list = ", ".join(shared_rp_cols)
        i_col_list = ", ".join(f"i.{c}" for c in shared_rp_cols)
        conn.execute(
            f"""
            INSERT OR REPLACE INTO main.round_predictions ({col_list})
            SELECT {i_col_list}
            FROM inc.round_predictions i
            LEFT JOIN main.round_predictions b ON b.epoch = i.epoch
            WHERE b.epoch IS NULL
               OR (b.outcome IS NULL AND i.outcome IS NOT NULL)
               OR (
                   COALESCE(b.outcome, '') = COALESCE(i.outcome, '')
                   AND (
                       (CASE WHEN i.pred_dir_240 IS NOT NULL THEN 1 ELSE 0 END)
                     + (CASE WHEN i.pred_dir_180 IS NOT NULL THEN 1 ELSE 0 END)
                     + (CASE WHEN i.pred_dir_60 IS NOT NULL THEN 1 ELSE 0 END)
                   ) > (
                       (CASE WHEN b.pred_dir_240 IS NOT NULL THEN 1 ELSE 0 END)
                     + (CASE WHEN b.pred_dir_180 IS NOT NULL THEN 1 ELSE 0 END)
                     + (CASE WHEN b.pred_dir_60 IS NOT NULL THEN 1 ELSE 0 END)
                   )
               )
               OR (COALESCE(b.had_signal, 0) = 0 AND COALESCE(i.had_signal, 0) = 1)
            """
        )

        # 3. manual_trades: monotonic append by (epoch, created_ts, mode, direction) + update settlement
        mt_cols = [c for c in ("epoch", "mode", "direction", "binance_entry_price", "entry_implied_prob", "payout_ratio", "stake_usdt", "app_pmax", "poly_ask_at_entry", "above_pmax", "note", "created_ts", "outcome", "pnl_usdt") if c in {r[1] for r in conn.execute("PRAGMA inc.table_info(manual_trades)").fetchall()}]
        mt_c = ", ".join(mt_cols)
        mt_i = ", ".join(f"i.{c}" for c in mt_cols)
        conn.execute(
            f"""
            INSERT INTO main.manual_trades ({mt_c})
            SELECT {mt_i}
            FROM inc.manual_trades i
            WHERE NOT EXISTS (
                SELECT 1 FROM main.manual_trades b
                WHERE b.epoch = i.epoch AND b.created_ts = i.created_ts AND b.mode = i.mode AND b.direction = i.direction
            )
            """
        )
        conn.execute(
            """
            UPDATE main.manual_trades
            SET outcome = (
                    SELECT i.outcome FROM inc.manual_trades i
                    WHERE i.epoch = main.manual_trades.epoch
                      AND i.created_ts = main.manual_trades.created_ts
                      AND i.mode = main.manual_trades.mode
                      AND i.direction = main.manual_trades.direction
                    LIMIT 1
                ),
                pnl_usdt = (
                    SELECT i.pnl_usdt FROM inc.manual_trades i
                    WHERE i.epoch = main.manual_trades.epoch
                      AND i.created_ts = main.manual_trades.created_ts
                      AND i.mode = main.manual_trades.mode
                      AND i.direction = main.manual_trades.direction
                    LIMIT 1
                )
            WHERE outcome IS NULL
              AND EXISTS (
                SELECT 1 FROM inc.manual_trades i
                WHERE i.epoch = main.manual_trades.epoch
                  AND i.created_ts = main.manual_trades.created_ts
                  AND i.mode = main.manual_trades.mode
                  AND i.direction = main.manual_trades.direction
                  AND i.outcome IS NOT NULL
              )
            """
        )

        # 4. signals: append unseen (epoch, ts_ms, mode, direction)
        sig_cols = [c for c in ("epoch", "ts_ms", "profile", "action", "mode", "grade", "direction", "model_prob", "p_phys_up", "target_share_ask", "max_share_price", "effective_cost", "expected_value", "stake_usdt", "shares", "outcome", "pnl_usdt", "brier_score", "summary_vi", "summary_en") if c in {r[1] for r in conn.execute("PRAGMA inc.table_info(signals)").fetchall()}]
        sig_c = ", ".join(sig_cols)
        sig_i = ", ".join(f"i.{c}" for c in sig_cols)
        conn.execute(
            f"""
            INSERT INTO main.signals ({sig_c})
            SELECT {sig_i}
            FROM inc.signals i
            WHERE NOT EXISTS (
                SELECT 1 FROM main.signals b
                WHERE b.epoch = i.epoch AND b.ts_ms = i.ts_ms AND b.mode = i.mode AND b.direction = i.direction
            )
            """
        )

        # 5. risk_state: replace only if incoming updated_at_ms is newer
        rs_cols = [r[1] for r in conn.execute("PRAGMA main.table_info(risk_state)").fetchall()]
        inc_rs_cols = {r[1] for r in conn.execute("PRAGMA inc.table_info(risk_state)").fetchall()}
        shared_rs = [c for c in rs_cols if c in inc_rs_cols]
        rs_c = ", ".join(shared_rs)
        rs_i = ", ".join(f"i.{c}" for c in shared_rs)
        conn.execute(
            f"""
            INSERT OR REPLACE INTO main.risk_state ({rs_c})
            SELECT {rs_i}
            FROM inc.risk_state i
            LEFT JOIN main.risk_state b ON b.id = i.id
            WHERE b.id IS NULL OR i.updated_at_ms > b.updated_at_ms
            """
        )

        # 6. market_ticks: keep recent 24h union
        cutoff_ms = int((time.time() - max(1, int(keep_ticks_hours)) * 3600) * 1000)
        conn.execute(
            """
            INSERT INTO main.market_ticks (epoch, ts_ms, spot_price, futures_mark, up_mid, down_mid, p_cal_up)
            SELECT i.epoch, i.ts_ms, i.spot_price, i.futures_mark, i.up_mid, i.down_mid, i.p_cal_up
            FROM inc.market_ticks i
            WHERE i.ts_ms >= ?
              AND NOT EXISTS (SELECT 1 FROM main.market_ticks b WHERE b.epoch = i.epoch AND b.ts_ms = i.ts_ms)
            """,
            (cutoff_ms,),
        )
        conn.execute("DELETE FROM main.market_ticks WHERE ts_ms < ?", (cutoff_ms,))

        total_changes = conn.total_changes - before_changes
        conn.commit()
        conn.execute("DETACH DATABASE inc")
        merged_rounds = int(conn.execute("SELECT COUNT(*) FROM round_predictions").fetchone()[0])
        if total_changes > 0 or not out_gz.exists():
            conn.execute("VACUUM")
        conn.close()

        if total_changes > 0 or not out_gz.exists():
            out_gz.parent.mkdir(parents=True, exist_ok=True)
            out_gz.write_bytes(gzip.compress(base_db_path.read_bytes(), compresslevel=6))

        return {
            "base_rounds": base_rounds,
            "incoming_rounds": incoming_rounds,
            "merged_rounds": merged_rounds,
            "changed": total_changes > 0,
        }
    finally:
        for p in tmp_files:
            p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monotonic merge of BNB SQLite gzipped backups.")
    parser.add_argument("--existing", type=Path, default=None)
    parser.add_argument("--incoming", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = merge_sqlite_gz(args.existing, args.incoming, args.out)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
