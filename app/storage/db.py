from __future__ import annotations

import gzip
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Literal, Optional

import aiosqlite

from app.models import ProbEstimate, RiskState, SessionStats, SignalDecision, SizedOrder, StrikeState
from app.quant.risk import (
    accuracy_summary,
    bucket_accuracy,
    stop_criteria,
    trade_pnl,
)

_PREDICTION_COLUMNS = (
    "round_start_ms",
    "round_end_ms",
    "strike_240",
    "pred_dir_240",
    "p_up_240",
    "tau_240",
    "ts_240",
    "poly_up_ask_240",
    "poly_down_ask_240",
    "strike_60",
    "pred_dir_60",
    "p_up_60",
    "tau_60",
    "ts_60",
    "strike_180",
    "pred_dir_180",
    "p_up_180",
    "tau_180",
    "ts_180",
    "signal_mode",
    "signal_dir",
    "poly_up_ask_60",
    "poly_down_ask_60",
    "lock_mode_240",
    "lock_mode_180",
)

_PRED_240_COLUMNS: tuple[tuple[str, str], ...] = (
    ("strike_240", "REAL"),
    ("pred_dir_240", "TEXT"),
    ("p_up_240", "REAL"),
    ("tau_240", "REAL"),
    ("ts_240", "INTEGER"),
    ("poly_up_ask_240", "REAL"),
    ("poly_down_ask_240", "REAL"),
    ("correct_240", "INTEGER"),
    ("lock_mode_240", "TEXT"),
    ("lock_mode_180", "TEXT"),
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rounds (
    epoch INTEGER PRIMARY KEY,
    round_start_ms INTEGER NOT NULL,
    round_end_ms INTEGER NOT NULL,
    binance_open_strike REAL,
    polymarket_strike REAL,
    manual_strike REAL,
    active_strike REAL,
    strike_source TEXT,
    final_price REAL,
    outcome TEXT,
    status TEXT NOT NULL DEFAULT 'OPEN',
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS strike_overrides (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    manual_strike REAL NOT NULL,
    previous_strike REAL,
    created_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    profile TEXT NOT NULL,
    action TEXT NOT NULL,
    mode TEXT NOT NULL,
    grade TEXT NOT NULL,
    direction TEXT NOT NULL,
    model_prob REAL NOT NULL,
    p_phys_up REAL NOT NULL,
    target_share_ask REAL,
    max_share_price REAL,
    effective_cost REAL,
    expected_value REAL,
    stake_usdt REAL NOT NULL DEFAULT 0.0,
    shares REAL NOT NULL DEFAULT 0.0,
    outcome TEXT,
    pnl_usdt REAL,
    brier_score REAL,
    summary_vi TEXT,
    summary_en TEXT
);

CREATE INDEX IF NOT EXISTS idx_signals_epoch ON signals(epoch);

CREATE TABLE IF NOT EXISTS market_ticks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    spot_price REAL,
    futures_mark REAL,
    up_mid REAL,
    down_mid REAL,
    p_cal_up REAL
);

CREATE TABLE IF NOT EXISTS risk_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    bankroll_usdt REAL NOT NULL,
    daily_start_bankroll_usdt REAL NOT NULL,
    peak_bankroll_usdt REAL NOT NULL,
    daily_pnl_usdt REAL NOT NULL DEFAULT 0.0,
    daily_drawdown_pct REAL NOT NULL DEFAULT 0.0,
    peak_drawdown_pct REAL NOT NULL DEFAULT 0.0,
    consecutive_losses INTEGER NOT NULL DEFAULT 0,
    signals_this_round INTEGER NOT NULL DEFAULT 0,
    last_signal_epoch INTEGER,
    kill_switch_active INTEGER NOT NULL DEFAULT 0,
    kill_switch_reason TEXT,
    cooldown_until_ms INTEGER,
    manual_override_active INTEGER NOT NULL DEFAULT 0,
    half_size_recovery INTEGER NOT NULL DEFAULT 0,
    last_reset_utc_date TEXT NOT NULL DEFAULT '',
    regime_throttled INTEGER NOT NULL DEFAULT 0,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS round_predictions (
    epoch INTEGER PRIMARY KEY,
    round_start_ms INTEGER,
    round_end_ms INTEGER,
    strike_240 REAL,
    pred_dir_240 TEXT,
    p_up_240 REAL,
    tau_240 REAL,
    ts_240 INTEGER,
    poly_up_ask_240 REAL,
    poly_down_ask_240 REAL,
    strike_60 REAL,
    pred_dir_60 TEXT,
    p_up_60 REAL,
    tau_60 REAL,
    ts_60 INTEGER,
    strike_180 REAL,
    pred_dir_180 TEXT,
    p_up_180 REAL,
    tau_180 REAL,
    ts_180 INTEGER,
    had_signal INTEGER NOT NULL DEFAULT 0,
    signal_mode TEXT,
    signal_dir TEXT,
    poly_up_ask_60 REAL,
    poly_down_ask_60 REAL,
    final_price REAL,
    outcome TEXT,
    correct_240 INTEGER,
    correct_60 INTEGER,
    correct_180 INTEGER,
    settled_ts INTEGER,
    lock_mode_240 TEXT,
    lock_mode_180 TEXT
);

CREATE TABLE IF NOT EXISTS manual_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('A','B','C','P5','CT')),
    direction TEXT NOT NULL CHECK(direction IN ('UP','DOWN')),
    binance_entry_price REAL NOT NULL,
    entry_implied_prob REAL,
    payout_ratio REAL,
    stake_usdt REAL NOT NULL,
    app_pmax REAL,
    poly_ask_at_entry REAL,
    above_pmax INTEGER NOT NULL DEFAULT 0,
    note TEXT,
    created_ts INTEGER NOT NULL,
    outcome TEXT,
    pnl_usdt REAL
);

CREATE INDEX IF NOT EXISTS idx_manual_trades_epoch ON manual_trades(epoch);
"""

_MANUAL_TRADES_REBUILD_SQL = """
CREATE TABLE manual_trades_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch INTEGER NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('A','B','C','P5','CT')),
    direction TEXT NOT NULL CHECK(direction IN ('UP','DOWN')),
    binance_entry_price REAL NOT NULL,
    entry_implied_prob REAL,
    payout_ratio REAL,
    stake_usdt REAL NOT NULL,
    app_pmax REAL,
    poly_ask_at_entry REAL,
    above_pmax INTEGER NOT NULL DEFAULT 0,
    note TEXT,
    created_ts INTEGER NOT NULL,
    outcome TEXT,
    pnl_usdt REAL
);
INSERT INTO manual_trades_new (
    id, epoch, mode, direction, binance_entry_price, entry_implied_prob, payout_ratio,
    stake_usdt, app_pmax, poly_ask_at_entry, above_pmax, note, created_ts, outcome, pnl_usdt
)
SELECT
    id, epoch, mode, direction, binance_entry_price,
    binance_entry_price,
    CASE WHEN binance_entry_price > 0.01 AND binance_entry_price < 0.99
         THEN ROUND((1.0 / binance_entry_price) - 1.0, 4) ELSE NULL END,
    stake_usdt, app_pmax, poly_ask_at_entry, above_pmax, note, created_ts, outcome, pnl_usdt
FROM manual_trades;
DROP TABLE manual_trades;
ALTER TABLE manual_trades_new RENAME TO manual_trades;
CREATE INDEX IF NOT EXISTS idx_manual_trades_epoch ON manual_trades(epoch);
"""


def _ensure_early_schema_sync(conn: sqlite3.Connection) -> None:
    """Idempotently migrate existing SQLite DBs for @240s columns and Binance manual trade modes/fields."""
    cols = {
        str(r[1]) for r in conn.execute("PRAGMA table_info(round_predictions)").fetchall()
    }
    for col_name, col_type in _PRED_240_COLUMNS:
        if col_name not in cols:
            conn.execute(f"ALTER TABLE round_predictions ADD COLUMN {col_name} {col_type}")

    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='manual_trades'"
    ).fetchone()
    if row is not None:
        ddl = str(row[0] or "")
        if ("'C'" not in ddl and '"C"' not in ddl) or ("'P5'" not in ddl and '"P5"' not in ddl):
            conn.executescript(_MANUAL_TRADES_REBUILD_SQL)
        mt_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(manual_trades)").fetchall()}
        if "entry_implied_prob" not in mt_cols:
            conn.execute("ALTER TABLE manual_trades ADD COLUMN entry_implied_prob REAL")
            conn.execute("UPDATE manual_trades SET entry_implied_prob = binance_entry_price WHERE entry_implied_prob IS NULL")
        if "payout_ratio" not in mt_cols:
            conn.execute("ALTER TABLE manual_trades ADD COLUMN payout_ratio REAL")
            conn.execute("UPDATE manual_trades SET payout_ratio = ROUND((1.0 / binance_entry_price) - 1.0, 4) WHERE payout_ratio IS NULL AND binance_entry_price > 0.01 AND binance_entry_price < 0.99")


async def _ensure_early_schema_async(conn: aiosqlite.Connection) -> None:
    """Async idempotent migration for round_predictions and manual_trades."""
    cur = await conn.execute("PRAGMA table_info(round_predictions)")
    cols = {str(r[1]) for r in await cur.fetchall()}
    for col_name, col_type in _PRED_240_COLUMNS:
        if col_name not in cols:
            await conn.execute(f"ALTER TABLE round_predictions ADD COLUMN {col_name} {col_type}")

    cur_ddl = await conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='manual_trades'"
    )
    row = await cur_ddl.fetchone()
    if row is not None:
        ddl = str(row[0] or "")
        if ("'C'" not in ddl and '"C"' not in ddl) or ("'P5'" not in ddl and '"P5"' not in ddl):
            await conn.executescript(_MANUAL_TRADES_REBUILD_SQL)
        cur_mt = await conn.execute("PRAGMA table_info(manual_trades)")
        mt_cols = {str(r[1]) for r in await cur_mt.fetchall()}
        if "entry_implied_prob" not in mt_cols:
            await conn.execute("ALTER TABLE manual_trades ADD COLUMN entry_implied_prob REAL")
            await conn.execute("UPDATE manual_trades SET entry_implied_prob = binance_entry_price WHERE entry_implied_prob IS NULL")
        if "payout_ratio" not in mt_cols:
            await conn.execute("ALTER TABLE manual_trades ADD COLUMN payout_ratio REAL")
            await conn.execute("UPDATE manual_trades SET payout_ratio = ROUND((1.0 / binance_entry_price) - 1.0, 4) WHERE payout_ratio IS NULL AND binance_entry_price > 0.01 AND binance_entry_price < 0.99")


def _enrich_prediction_row(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    outcome = out.get("outcome")
    sig_dir = out.get("signal_dir")
    if out.get("had_signal") and sig_dir in ("UP", "DOWN") and outcome in ("UP", "DOWN"):
        out["signal_correct"] = 1 if sig_dir == outcome else 0
    else:
        out["signal_correct"] = None

    # Honest primary round grading: anchor to actionable Stage 1 (@4p-3p30) or Stage 2 (@3:00)
    # fallback; NEVER grade ABSTAIN_SKIP / OVERPRICED_SKIP rounds as LOSS or fall back to @1:00.
    m240 = out.get("lock_mode_240")
    m180 = out.get("lock_mode_180")
    skip_modes = ("ABSTAIN_SKIP", "OVERPRICED_SKIP")
    primary_source: Optional[str] = None
    primary_dir: Optional[str] = None
    primary_p_up: Optional[float] = None
    if out.get("had_signal") and sig_dir in ("UP", "DOWN"):
        primary_source = "SIGNAL"
        primary_dir = str(sig_dir)
        primary_p_up = out.get("p_up_240") if out.get("p_up_240") is not None else (
            out.get("p_up_180") if out.get("p_up_180") is not None else out.get("p_up_60")
        )
    elif out.get("pred_dir_240") in ("UP", "DOWN") and m240 not in skip_modes:
        primary_source = "240"
        primary_dir = str(out["pred_dir_240"])
        primary_p_up = out.get("p_up_240")
    elif out.get("pred_dir_180") in ("UP", "DOWN") and m180 not in skip_modes:
        primary_source = "180"
        primary_dir = str(out["pred_dir_180"])
        primary_p_up = out.get("p_up_180")
    elif m240 in skip_modes or m180 in skip_modes:
        primary_source = None
        primary_dir = None
        primary_p_up = None
    elif out.get("pred_dir_60") in ("UP", "DOWN"):
        primary_source = "60"
        primary_dir = str(out["pred_dir_60"])
        primary_p_up = out.get("p_up_60")

    out["primary_source"] = primary_source
    out["primary_dir"] = primary_dir
    out["primary_p_up"] = primary_p_up
    primary_conf: Optional[float] = None
    if primary_p_up is not None and primary_dir in ("UP", "DOWN"):
        primary_conf = round(float(primary_p_up) if primary_dir == "UP" else (1.0 - float(primary_p_up)), 4)
    out["primary_conf"] = primary_conf

    if m240 in skip_modes or m180 in skip_modes:
        if primary_source in ("SIGNAL", "240", "180"):
            min_q_conf = 0.70 if primary_source == "240" else (0.75 if primary_source == "180" else 0.58)
            quality_tag = "CHOP_SKIP" if (primary_conf is not None and primary_conf < min_q_conf) else "QUALIFIED"
        else:
            quality_tag = "OVERPRICED_SKIP" if (m240 == "OVERPRICED_SKIP" or m180 == "OVERPRICED_SKIP") else "ABSTAIN_SKIP"
    elif primary_source == "60":
        quality_tag = "LATE_RESTART_60"
    elif primary_source == "240" and m240 is None and out.get("tau_240") is not None and float(out["tau_240"]) <= 212.5:
        quality_tag = "DEADLINE_SKIP"
    elif primary_source == "240" and primary_conf is not None and primary_conf < 0.70:
        quality_tag = "CHOP_SKIP"
    elif primary_source == "180" and primary_conf is not None and primary_conf < 0.75:
        quality_tag = "CHOP_SKIP"
    elif primary_dir in ("UP", "DOWN"):
        quality_tag = "QUALIFIED"
    else:
        quality_tag = None
    out["primary_quality_tag"] = quality_tag
    out["primary_qualified"] = bool(quality_tag == "QUALIFIED")

    if outcome in ("UP", "DOWN") and primary_dir in ("UP", "DOWN"):
        out["primary_correct"] = 1 if primary_dir == outcome else 0
        out["qualified_correct"] = out["primary_correct"] if out["primary_qualified"] else None
    else:
        out["primary_correct"] = None
        out["qualified_correct"] = None

    early_dir = (
        out.get("pred_dir_240")
        if out.get("pred_dir_240") in ("UP", "DOWN")
        else (out.get("pred_dir_180") if out.get("pred_dir_180") in ("UP", "DOWN") else None)
    )
    out["late_flip"] = (
        1
        if (early_dir in ("UP", "DOWN") and out.get("pred_dir_60") in ("UP", "DOWN") and early_dir != out.get("pred_dir_60"))
        else 0
    )
    return out


def _compute_discipline_summary(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """Split manual trades into disciplined (<= P_max) vs violated (above_pmax = 1) performance."""
    def _bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
        settled = [r for r in rows if r.get("outcome") in ("WIN", "LOSS")]
        wins = sum(1 for r in settled if r.get("outcome") == "WIN")
        pnl = round(sum(float(r.get("pnl_usdt") or 0.0) for r in settled), 4)
        payouts = [
            float(r["payout_ratio"])
            for r in rows
            if r.get("payout_ratio") is not None
        ]
        if not payouts:
            for r in rows:
                px = float(r.get("entry_implied_prob") or r.get("binance_entry_price") or 0.0)
                if 0.01 <= px < 0.99:
                    payouts.append((1.0 / px) - 1.0)
        return {
            "count": len(rows),
            "settled": len(settled),
            "wins": wins,
            "win_rate": round(wins / len(settled), 4) if settled else 0.0,
            "pnl_usdt": pnl,
            "avg_payout_ratio": round(sum(payouts) / len(payouts), 3) if payouts else None,
        }

    comp = [t for t in trades if not int(t.get("above_pmax") or 0)]
    viol = [t for t in trades if int(t.get("above_pmax") or 0)]
    return {
        "compliant": _bucket(comp),
        "violated_above_pmax": _bucket(viol),
    }


def migrate_forward_db(
    legacy_forward_db_path: str | Path,
    target_db_path: str | Path,
) -> dict[str, int]:
    """Copy `round_predictions` and `manual_trades` from legacy forward_test.db into unified DB."""
    src_path = Path(legacy_forward_db_path)
    dst_path = Path(target_db_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    dst_conn = sqlite3.connect(str(dst_path))
    dst_conn.row_factory = sqlite3.Row
    try:
        dst_conn.execute("PRAGMA journal_mode=WAL;")
        dst_conn.execute("PRAGMA synchronous=NORMAL;")
        dst_conn.executescript(_SCHEMA_SQL)
        _ensure_early_schema_sync(dst_conn)

        if src_path.exists():
            src_conn = sqlite3.connect(str(src_path))
            src_conn.row_factory = sqlite3.Row
            try:
                preds = src_conn.execute("SELECT * FROM round_predictions").fetchall()
                for row in preds:
                    d = dict(row)
                    cols = list(d.keys())
                    placeholders = ", ".join("?" for _ in cols)
                    dst_conn.execute(
                        f"INSERT OR IGNORE INTO round_predictions ({', '.join(cols)}) VALUES ({placeholders})",
                        [d[c] for c in cols],
                    )

                trades = src_conn.execute("SELECT * FROM manual_trades").fetchall()
                for row in trades:
                    d = dict(row)
                    cols = list(d.keys())
                    placeholders = ", ".join("?" for _ in cols)
                    dst_conn.execute(
                        f"INSERT OR IGNORE INTO manual_trades ({', '.join(cols)}) VALUES ({placeholders})",
                        [d[c] for c in cols],
                    )
            finally:
                src_conn.close()

        dst_conn.commit()
        dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

        counts = {}
        for tbl in (
            "rounds",
            "market_ticks",
            "risk_state",
            "signals",
            "strike_overrides",
            "round_predictions",
            "manual_trades",
        ):
            counts[tbl] = int(dst_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return counts
    finally:
        dst_conn.close()


class DatabaseRepository:
    """Async SQLite persistence for 5m rounds, signals, predictions, manual trades & risk state."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: Optional[aiosqlite.Connection] = None

    async def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.executescript(_SCHEMA_SQL)
        await _ensure_early_schema_async(self._conn)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("DatabaseRepository not initialized. Call initialize() first.")
        return self._conn

    async def upsert_round(self, state: StrikeState, updated_at_ms: Optional[int] = None) -> None:
        ts = updated_at_ms if updated_at_ms is not None else int(time.time() * 1000)
        await self.conn.execute(
            """
            INSERT INTO rounds (
                epoch, round_start_ms, round_end_ms,
                binance_open_strike, polymarket_strike, manual_strike,
                active_strike, strike_source, final_price, outcome, status, updated_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(epoch) DO UPDATE SET
                binance_open_strike = COALESCE(excluded.binance_open_strike, rounds.binance_open_strike),
                polymarket_strike = COALESCE(excluded.polymarket_strike, rounds.polymarket_strike),
                manual_strike = COALESCE(excluded.manual_strike, rounds.manual_strike),
                active_strike = excluded.active_strike,
                strike_source = excluded.strike_source,
                final_price = COALESCE(excluded.final_price, rounds.final_price),
                outcome = COALESCE(excluded.outcome, rounds.outcome),
                status = excluded.status,
                updated_at_ms = excluded.updated_at_ms
            """,
            (
                state.epoch,
                state.round_start_ms,
                state.round_end_ms,
                state.binance_open_strike,
                state.polymarket_strike,
                state.manual_strike,
                state.active_strike,
                state.strike_source,
                state.current_price if state.status == "SETTLED" else None,
                state.outcome,
                state.status,
                ts,
            ),
        )
        await self.conn.commit()

    async def get_round(self, epoch: int) -> Optional[dict[str, Any]]:
        cur = await self.conn.execute("SELECT * FROM rounds WHERE epoch = ?", (epoch,))
        row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def record_strike_override(
        self,
        epoch: int,
        manual_strike: float,
        previous_strike: Optional[float],
        ts_ms: Optional[int] = None,
    ) -> None:
        now = ts_ms if ts_ms is not None else int(time.time() * 1000)
        await self.conn.execute(
            """
            INSERT INTO strike_overrides (epoch, manual_strike, previous_strike, created_at_ms)
            VALUES (?, ?, ?, ?)
            """,
            (epoch, manual_strike, previous_strike, now),
        )
        await self.conn.execute(
            """
            UPDATE rounds
            SET manual_strike = ?, active_strike = ?, strike_source = 'MANUAL', updated_at_ms = ?
            WHERE epoch = ?
            """,
            (manual_strike, manual_strike, now, epoch),
        )
        await self.conn.commit()

    async def get_latest_manual_strike(self, epoch: int) -> Optional[float]:
        cur = await self.conn.execute(
            """
            SELECT manual_strike FROM strike_overrides
            WHERE epoch = ?
            ORDER BY id DESC LIMIT 1
            """,
            (epoch,),
        )
        row = await cur.fetchone()
        return float(row["manual_strike"]) if row is not None else None

    async def clear_strike_override(self, epoch: int, ts_ms: Optional[int] = None) -> None:
        now = ts_ms if ts_ms is not None else int(time.time() * 1000)
        await self.conn.execute("DELETE FROM strike_overrides WHERE epoch = ?", (epoch,))
        await self.conn.execute(
            """
            UPDATE rounds
            SET manual_strike = NULL, updated_at_ms = ?
            WHERE epoch = ?
            """,
            (now, epoch),
        )
        await self.conn.commit()

    async def record_signal(
        self,
        epoch: int,
        decision: SignalDecision,
        prob: ProbEstimate,
        order: SizedOrder,
    ) -> int:
        cur = await self.conn.execute(
            """
            INSERT INTO signals (
                epoch, ts_ms, profile, action, mode, grade, direction,
                model_prob, p_phys_up, target_share_ask, max_share_price,
                effective_cost, expected_value, stake_usdt, shares,
                summary_vi, summary_en
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                epoch,
                decision.ts_ms,
                decision.profile,
                decision.action,
                decision.mode,
                decision.grade,
                decision.direction,
                decision.model_prob,
                prob.p_phys_up,
                decision.target_share_ask,
                decision.max_share_price,
                decision.effective_cost,
                decision.expected_value,
                order.stake_usdt if order.approved else 0.0,
                order.shares if order.approved else 0.0,
                decision.summary_vi,
                decision.summary_en,
            ),
        )
        await self.conn.commit()
        return int(cur.lastrowid or 0)

    async def get_signals_for_epoch(self, epoch: int) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM signals WHERE epoch = ? ORDER BY id ASC", (epoch,)
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def grade_round_signals(
        self, epoch: int, round_outcome: Literal["UP", "DOWN"]
    ) -> list[dict[str, Any]]:
        """Grade open actionable signals for `epoch` against `round_outcome`."""
        cur = await self.conn.execute(
            """
            SELECT * FROM signals
            WHERE epoch = ? AND outcome IS NULL AND action IN ('BUY_UP', 'BUY_DOWN')
            """,
            (epoch,),
        )
        open_signals = [dict(r) for r in await cur.fetchall()]
        graded: list[dict[str, Any]] = []
        y_up = 1.0 if round_outcome == "UP" else 0.0

        for sig in open_signals:
            sig_dir = sig["direction"]
            won = sig_dir == round_outcome
            sig_outcome = "WIN" if won else "LOSS"

            stake = float(sig["stake_usdt"] or 0.0)
            shares = float(sig["shares"] or 0.0)
            eff_cost = sig["effective_cost"]
            if stake > 0 and shares > 0:
                pnl = (shares * 1.0 - stake) if won else (-stake)
            elif eff_cost is not None and float(eff_cost) > 0:
                c = float(eff_cost)
                pnl = ((1.0 - c) / c) if won else -1.0
            else:
                pnl = 0.0

            p_dir = float(sig["model_prob"])
            y_dir = 1.0 if sig_dir == "UP" else 0.0
            brier = (p_dir - y_dir) ** 2

            await self.conn.execute(
                """
                UPDATE signals
                SET outcome = ?, pnl_usdt = ?, brier_score = ?
                WHERE id = ?
                """,
                (sig_outcome, round(pnl, 4), round(brier, 6), sig["id"]),
            )
            sig["outcome"] = sig_outcome
            sig["pnl_usdt"] = round(pnl, 4)
            sig["brier_score"] = round(brier, 6)
            sig["y_up"] = y_up
            graded.append(sig)

        await self.conn.commit()
        return graded

    async def mark_no_signal_if_empty(self, epoch: int) -> None:
        cur = await self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM signals WHERE epoch = ? AND action IN ('BUY_UP', 'BUY_DOWN')",
            (epoch,),
        )
        row = await cur.fetchone()
        cnt = int(row["cnt"]) if row else 0
        if cnt == 0:
            await self.conn.execute(
                """
                UPDATE rounds
                SET outcome = COALESCE(outcome, 'NO-SIGNAL')
                WHERE epoch = ?
                """,
                (epoch,),
            )
            await self.conn.commit()

    async def record_market_tick(
        self,
        epoch: int,
        ts_ms: int,
        spot_price: float,
        futures_mark: float,
        up_mid: Optional[float],
        down_mid: Optional[float],
        p_cal_up: float,
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO market_ticks (epoch, ts_ms, spot_price, futures_mark, up_mid, down_mid, p_cal_up)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (epoch, ts_ms, spot_price, futures_mark, up_mid, down_mid, p_cal_up),
        )
        await self.conn.commit()

    async def get_recent_rounds(self, limit: int = 20) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM rounds ORDER BY epoch DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in await cur.fetchall()]

    async def get_recent_signals(self, limit: int = 30) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM signals ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in await cur.fetchall()]

    async def get_session_stats(self) -> SessionStats:
        cur_r = await self.conn.execute("SELECT COUNT(*) AS cnt FROM rounds WHERE status = 'SETTLED'")
        total_rounds = int((await cur_r.fetchone())["cnt"])

        cur_s = await self.conn.execute(
            """
            SELECT mode, outcome, pnl_usdt, brier_score
            FROM signals
            WHERE action IN ('BUY_UP', 'BUY_DOWN')
            """
        )
        rows = await cur_s.fetchall()

        total_signals = len(rows)
        wins = 0
        losses = 0
        gross_win = 0.0
        gross_loss = 0.0
        total_pnl = 0.0
        briers: list[float] = []
        mode_a_wins = 0
        mode_a_losses = 0
        mode_b_wins = 0
        mode_b_losses = 0
        mode_c_wins = 0
        mode_c_losses = 0

        for r in rows:
            out = r["outcome"]
            pnl = float(r["pnl_usdt"] or 0.0)
            mode = r["mode"]
            if r["brier_score"] is not None:
                briers.append(float(r["brier_score"]))
            if out == "WIN":
                wins += 1
                total_pnl += pnl
                gross_win += max(0.0, pnl)
                if mode == "MODE_A_SNIPER":
                    mode_a_wins += 1
                elif mode == "MODE_B_REVERSAL":
                    mode_b_wins += 1
                elif mode == "MODE_C_EARLY":
                    mode_c_wins += 1
            elif out == "LOSS":
                losses += 1
                total_pnl += pnl
                gross_loss += abs(min(0.0, pnl))
                if mode == "MODE_A_SNIPER":
                    mode_a_losses += 1
                elif mode == "MODE_B_REVERSAL":
                    mode_b_losses += 1
                elif mode == "MODE_C_EARLY":
                    mode_c_losses += 1

        decided = wins + losses
        win_rate = (wins / decided) if decided > 0 else 0.0
        profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (gross_win if gross_win > 0 else 0.0)
        avg_brier = (sum(briers) / len(briers)) if briers else None

        cur_ns = await self.conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM rounds r
            WHERE r.status = 'SETTLED'
              AND NOT EXISTS (
                SELECT 1 FROM signals s
                WHERE s.epoch = r.epoch AND s.action IN ('BUY_UP', 'BUY_DOWN')
              )
            """
        )
        no_signal_rounds = int((await cur_ns.fetchone())["cnt"])

        return SessionStats(
            total_rounds=total_rounds,
            total_signals=total_signals,
            wins=wins,
            losses=losses,
            no_signal_rounds=no_signal_rounds,
            win_rate=round(win_rate, 4),
            total_pnl_usdt=round(total_pnl, 4),
            profit_factor=round(profit_factor, 4),
            avg_brier=round(avg_brier, 6) if avg_brier is not None else None,
            mode_a_wins=mode_a_wins,
            mode_a_losses=mode_a_losses,
            mode_b_wins=mode_b_wins,
            mode_b_losses=mode_b_losses,
            mode_c_wins=mode_c_wins,
            mode_c_losses=mode_c_losses,
        )

    async def save_risk_state(
        self, risk_state: RiskState, updated_at_ms: Optional[int] = None
    ) -> None:
        ts = updated_at_ms if updated_at_ms is not None else int(time.time() * 1000)
        await self.conn.execute(
            """
            INSERT INTO risk_state (
                id, bankroll_usdt, daily_start_bankroll_usdt, peak_bankroll_usdt,
                daily_pnl_usdt, daily_drawdown_pct, peak_drawdown_pct,
                consecutive_losses, signals_this_round, last_signal_epoch,
                kill_switch_active, kill_switch_reason, cooldown_until_ms,
                manual_override_active, half_size_recovery, last_reset_utc_date,
                regime_throttled, updated_at_ms
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                bankroll_usdt = excluded.bankroll_usdt,
                daily_start_bankroll_usdt = excluded.daily_start_bankroll_usdt,
                peak_bankroll_usdt = excluded.peak_bankroll_usdt,
                daily_pnl_usdt = excluded.daily_pnl_usdt,
                daily_drawdown_pct = excluded.daily_drawdown_pct,
                peak_drawdown_pct = excluded.peak_drawdown_pct,
                consecutive_losses = excluded.consecutive_losses,
                signals_this_round = excluded.signals_this_round,
                last_signal_epoch = excluded.last_signal_epoch,
                kill_switch_active = excluded.kill_switch_active,
                kill_switch_reason = excluded.kill_switch_reason,
                cooldown_until_ms = excluded.cooldown_until_ms,
                manual_override_active = excluded.manual_override_active,
                half_size_recovery = excluded.half_size_recovery,
                last_reset_utc_date = excluded.last_reset_utc_date,
                regime_throttled = excluded.regime_throttled,
                updated_at_ms = excluded.updated_at_ms
            """,
            (
                risk_state.bankroll_usdt,
                risk_state.daily_start_bankroll_usdt,
                risk_state.peak_bankroll_usdt,
                risk_state.daily_pnl_usdt,
                risk_state.daily_drawdown_pct,
                risk_state.peak_drawdown_pct,
                risk_state.consecutive_losses,
                risk_state.signals_this_round,
                risk_state.last_signal_epoch,
                1 if risk_state.kill_switch_active else 0,
                risk_state.kill_switch_reason,
                risk_state.cooldown_until_ms,
                1 if risk_state.manual_override_active else 0,
                1 if risk_state.half_size_recovery else 0,
                risk_state.last_reset_utc_date,
                1 if risk_state.regime_throttled else 0,
                ts,
            ),
        )
        await self.conn.commit()

    async def load_risk_state(self) -> Optional[RiskState]:
        cur = await self.conn.execute("SELECT * FROM risk_state WHERE id = 1")
        row = await cur.fetchone()
        if row is None:
            return None
        return RiskState(
            bankroll_usdt=float(row["bankroll_usdt"]),
            daily_start_bankroll_usdt=float(row["daily_start_bankroll_usdt"]),
            peak_bankroll_usdt=float(row["peak_bankroll_usdt"]),
            daily_pnl_usdt=float(row["daily_pnl_usdt"]),
            daily_drawdown_pct=float(row["daily_drawdown_pct"]),
            peak_drawdown_pct=float(row["peak_drawdown_pct"]),
            consecutive_losses=int(row["consecutive_losses"]),
            signals_this_round=int(row["signals_this_round"]),
            last_signal_epoch=row["last_signal_epoch"],
            kill_switch_active=bool(row["kill_switch_active"]),
            kill_switch_reason=row["kill_switch_reason"],
            cooldown_until_ms=row["cooldown_until_ms"],
            manual_override_active=bool(row["manual_override_active"]),
            half_size_recovery=bool(row["half_size_recovery"]),
            last_reset_utc_date=str(row["last_reset_utc_date"] or ""),
            regime_throttled=bool(row["regime_throttled"]),
        )

    # ------------------------------------------------------------------
    # Unified Forward-Test: round_predictions & manual_trades
    # ------------------------------------------------------------------

    async def upsert_prediction(self, epoch: int, **fields: Any) -> None:
        """Insert or update round prediction without overwriting earlier non-NULL captures."""
        filtered = {k: fields[k] for k in _PREDICTION_COLUMNS if k in fields}
        had_signal = int(bool(fields.get("had_signal", False)))

        cols = ["epoch", "had_signal"] + list(filtered.keys())
        placeholders = ", ".join("?" for _ in cols)
        values = [int(epoch), had_signal] + list(filtered.values())

        updates = ["had_signal = MAX(round_predictions.had_signal, excluded.had_signal)"]
        for col in filtered:
            updates.append(f"{col} = COALESCE(round_predictions.{col}, excluded.{col})")

        sql = (
            f"INSERT INTO round_predictions ({', '.join(cols)}) "
            f"VALUES ({placeholders}) "
            f"ON CONFLICT(epoch) DO UPDATE SET {', '.join(updates)}"
        )
        await self.conn.execute(sql, values)
        await self.conn.commit()

    async def get_prediction(self, epoch: int) -> Optional[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM round_predictions WHERE epoch = ?", (int(epoch),)
        )
        row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def list_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM round_predictions ORDER BY epoch DESC LIMIT ?", (int(limit),)
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def list_all_predictions(self) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM round_predictions ORDER BY epoch DESC"
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def list_unsettled_predictions(self, before_epoch: int) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM round_predictions WHERE epoch < ? AND outcome IS NULL ORDER BY epoch ASC",
            (int(before_epoch),),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def list_unsettled_trade_epochs(self, before_epoch: int) -> list[int]:
        cur = await self.conn.execute(
            "SELECT DISTINCT epoch FROM manual_trades WHERE epoch < ? AND outcome IS NULL ORDER BY epoch ASC",
            (int(before_epoch),),
        )
        rows = await cur.fetchall()
        return [int(r["epoch"]) for r in rows]

    async def settle_forward_round(
        self,
        epoch: int,
        final_price: Optional[float],
        outcome: Literal["UP", "DOWN"],
        settled_ts: Optional[int] = None,
        fee_rate: float = 0.05,
    ) -> None:
        """Grade round predictions and open manual trades for a settled 5m round (post-fee)."""
        ts = settled_ts if settled_ts is not None else int(time.time() * 1000)
        await self.conn.execute(
            """
            UPDATE round_predictions
            SET final_price = COALESCE(final_price, ?),
                outcome = ?,
                settled_ts = COALESCE(settled_ts, ?),
                correct_240 = CASE
                    WHEN pred_dir_240 IS NOT NULL THEN (CASE WHEN pred_dir_240 = ? THEN 1 ELSE 0 END)
                    ELSE NULL
                END,
                correct_60 = CASE
                    WHEN pred_dir_60 IS NOT NULL THEN (CASE WHEN pred_dir_60 = ? THEN 1 ELSE 0 END)
                    ELSE NULL
                END,
                correct_180 = CASE
                    WHEN pred_dir_180 IS NOT NULL THEN (CASE WHEN pred_dir_180 = ? THEN 1 ELSE 0 END)
                    ELSE NULL
                END
            WHERE epoch = ?
            """,
            (final_price, outcome, ts, outcome, outcome, outcome, int(epoch)),
        )

        cur = await self.conn.execute(
            "SELECT id, direction, binance_entry_price, stake_usdt FROM manual_trades WHERE epoch = ? AND outcome IS NULL",
            (int(epoch),),
        )
        trades = await cur.fetchall()
        for tr in trades:
            tr_outcome = "WIN" if tr["direction"] == outcome else "LOSS"
            pnl = trade_pnl(
                float(tr["stake_usdt"]),
                float(tr["binance_entry_price"]),
                tr_outcome,
                fee_rate=fee_rate,
            )
            await self.conn.execute(
                "UPDATE manual_trades SET outcome = ?, pnl_usdt = ? WHERE id = ?",
                (tr_outcome, pnl, int(tr["id"])),
            )
        await self.conn.commit()

    async def add_manual_trade(
        self,
        *,
        epoch: int,
        mode: Literal["A", "B", "C", "P5", "CT"],
        direction: Literal["UP", "DOWN"],
        binance_entry_price: Optional[float] = None,
        entry_implied_prob: Optional[float] = None,
        payout_ratio: Optional[float] = None,
        stake_usdt: float,
        app_pmax: Optional[float] = None,
        poly_ask_at_entry: Optional[float] = None,
        above_pmax: bool = False,
        note: Optional[str] = None,
        created_ts: Optional[int] = None,
    ) -> dict[str, Any]:
        ts = created_ts if created_ts is not None else int(time.time() * 1000)
        if payout_ratio is not None and payout_ratio > 0:
            net_pr = round(float(payout_ratio), 4)
            imp = round(max(0.01, min(0.99, 1.0 / (1.0 + net_pr))), 4)
        else:
            raw_imp = entry_implied_prob if entry_implied_prob is not None else binance_entry_price
            if raw_imp is None:
                raise ValueError("Must supply binance_entry_price, entry_implied_prob, or payout_ratio")
            imp = round(max(0.01, min(0.99, float(raw_imp))), 4)
            net_pr = round((1.0 / imp) - 1.0, 4) if 0.01 <= imp < 0.99 else None
        cur = await self.conn.execute(
            """
            INSERT INTO manual_trades (
                epoch, mode, direction, binance_entry_price, entry_implied_prob, payout_ratio,
                stake_usdt, app_pmax, poly_ask_at_entry, above_pmax, note, created_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(epoch),
                mode,
                direction,
                imp,
                imp,
                net_pr,
                float(stake_usdt),
                float(app_pmax) if app_pmax is not None else None,
                float(poly_ask_at_entry) if poly_ask_at_entry is not None else None,
                1 if above_pmax else 0,
                note,
                ts,
            ),
        )
        await self.conn.commit()
        row_id = cur.lastrowid
        cur2 = await self.conn.execute("SELECT * FROM manual_trades WHERE id = ?", (row_id,))
        row = await cur2.fetchone()
        return dict(row) if row is not None else {}

    async def delete_manual_trade(self, trade_id: int) -> bool:
        cur = await self.conn.execute("DELETE FROM manual_trades WHERE id = ?", (int(trade_id),))
        await self.conn.commit()
        return cur.rowcount > 0

    async def list_manual_trades(self, limit: int = 20) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM manual_trades ORDER BY created_ts DESC, id DESC LIMIT ?", (int(limit),)
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def list_all_manual_trades(self) -> list[dict[str, Any]]:
        cur = await self.conn.execute(
            "SELECT * FROM manual_trades ORDER BY created_ts DESC, id DESC"
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def export_forward_rows(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "predictions": await self.list_all_predictions(),
            "trades": await self.list_all_manual_trades(),
        }

    async def get_forward_summary(
        self,
        live_info: Optional[dict[str, Any]] = None,
        limit: int = 320,
        fee_rate: float = 0.05,
    ) -> dict[str, Any]:
        all_preds = [_enrich_prediction_row(r) for r in await self.list_all_predictions()]
        rounds = all_preds[:limit]
        settled_preds = [r for r in all_preds if r.get("outcome") in ("UP", "DOWN")]
        last_round = settled_preds[0] if settled_preds else None
        signal_rounds = [
            r
            for r in settled_preds
            if r.get("had_signal") and r.get("signal_correct") is not None
        ]

        all_trades = await self.list_all_manual_trades()
        recent_trades = all_trades[:20]

        default_live = {
            "epoch": None,
            "tau_sec": None,
            "scan_dir": None,
            "price_scan_dir": None,
            "ai_dir": None,
            "ai_locked_dir": None,
            "ai_lock_status": "MONITORING",
            "ai_active_window": None,
            "ai_hold_info": None,
            "ai_status_headline_vi": "AI Canh Chốt: Đang khởi tạo...",
            "ai_status_detail_vi": "Đang chờ dữ liệu Spot + Futures + Index.",
            "z_dist": 0.0,
            "strike_delta_usd": 0.0,
            "p_up": None,
            "chart_dir": None,
            "counter_chart": False,
            "mu_drift_z": 0.0,
            "vol_scale": 1.0,
            "drivers_vi": [],
            "model_version": None,
            "strike": None,
            "spot": None,
            "mode_a_triggered": False,
            "mode_b_triggered": False,
            "mode_c_triggered": False,
            "pmax_a": None,
            "pmax_b": None,
            "pmax_c": None,
            "alert_dir": None,
            "captured_240": False,
            "captured_60": False,
            "captured_180": False,
            "pred_dir_240": None,
            "p_up_240": None,
            "pred_dir_180": None,
            "p_up_180": None,
            "pred_dir_60": None,
            "p_up_60": None,
        }
        return {
            "live": live_info if live_info is not None else default_live,
            "last_round": last_round,
            "rounds": rounds,
            "total_settled_rounds": len(settled_preds),
            "accuracy_primary": accuracy_summary(settled_preds, "primary_correct"),
            "accuracy_qualified": accuracy_summary(settled_preds, "qualified_correct"),
            "skipped_chop_or_late_count": sum(1 for r in settled_preds if not r.get("primary_qualified")),
            "accuracy_240": accuracy_summary(settled_preds, "correct_240"),
            "accuracy_60": accuracy_summary(settled_preds, "correct_60"),
            "accuracy_180": accuracy_summary(settled_preds, "correct_180"),
            "accuracy_on_signal_rounds": accuracy_summary(signal_rounds, "signal_correct"),
            "buckets_240": bucket_accuracy(settled_preds, "p_up_240", "correct_240"),
            "buckets_60": bucket_accuracy(settled_preds, "p_up_60", "correct_60"),
            "trades": recent_trades,
            "trade_stats": stop_criteria(all_trades, fee_rate=fee_rate),
            "discipline_summary": _compute_discipline_summary(all_trades),
            "server_ts": int(time.time() * 1000),
        }


def export_sqlite_backup_gzip(db_path: Path, keep_ticks_hours: int = 24) -> tuple[bytes, int, int]:
    """Create a WAL-safe, compact gzipped snapshot of the SQLite database."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tmp_path = Path(tf.name)

    try:
        src = sqlite3.connect(str(db_path), timeout=15.0)
        dst = sqlite3.connect(str(tmp_path))
        try:
            src.backup(dst)
        finally:
            src.close()

        cutoff_ms = int((time.time() - max(1, int(keep_ticks_hours)) * 3600) * 1000)
        try:
            dst.execute("DELETE FROM market_ticks WHERE ts_ms < ?", (cutoff_ms,))
        except sqlite3.OperationalError:
            pass
        try:
            n_rounds = int(dst.execute("SELECT COUNT(*) FROM round_predictions").fetchone()[0])
        except sqlite3.OperationalError:
            n_rounds = 0
        try:
            n_trades = int(dst.execute("SELECT COUNT(*) FROM manual_trades").fetchone()[0])
        except sqlite3.OperationalError:
            n_trades = 0
        dst.commit()
        dst.execute("VACUUM")
        dst.close()

        gz_bytes = gzip.compress(tmp_path.read_bytes(), compresslevel=6)
        return gz_bytes, n_rounds, n_trades
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
