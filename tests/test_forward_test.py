from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import pytest
from fastapi.testclient import TestClient

from app.config import HoldoutGuardConfig, Settings
from app.engine.live_runner import LiveRunner
from app.main import create_app
from app.models import BinanceSnapshot, KlineBar, PolymarketSnapshot
from app.quant.risk import (
    accuracy_summary,
    bucket_accuracy,
    stop_criteria,
    trade_pnl,
    wilson_ci,
)
from app.storage.db import DatabaseRepository, migrate_forward_db


class _FakeBinanceFeed:
    def __init__(self, snapshot: BinanceSnapshot) -> None:
        self.snapshot = snapshot

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(self, now_ms: Optional[int] = None) -> BinanceSnapshot:
        return self.snapshot


class _FakePolyFeed:
    def __init__(self, snapshot: PolymarketSnapshot) -> None:
        self.snapshot = snapshot

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(
        self,
        epoch: int,
        now_ms: Optional[int] = None,
        synthetic_fair_up: Optional[float] = None,
    ) -> PolymarketSnapshot:
        return self.snapshot.model_copy(
            update={"epoch": epoch, "slug": f"btc-updown-5m-{epoch}"}
        )


def _minimal_binance_snapshot(epoch: int, now_ms: int) -> BinanceSnapshot:
    start_ms = epoch * 1000
    bars_1m = [
        KlineBar(
            open_time_ms=start_ms - (20 - i) * 60_000,
            open=60900.0 + i * 5.0,
            high=60910.0 + i * 5.0,
            low=60895.0 + i * 5.0,
            close=60905.0 + i * 5.0,
            volume=50.0,
            close_time_ms=start_ms - (20 - i) * 60_000 + 59_999,
            taker_buy_base_vol=30.0,
            is_closed=True,
        )
        for i in range(21)
    ]
    bars_5m = [
        KlineBar(
            open_time_ms=start_ms - (10 - j) * 300_000,
            open=60700.0 + j * 20.0,
            high=60725.0 + j * 20.0,
            low=60695.0 + j * 20.0,
            close=60718.0 + j * 20.0,
            volume=200.0,
            close_time_ms=start_ms - (10 - j) * 300_000 + 299_999,
            taker_buy_base_vol=120.0,
            is_closed=True,
        )
        for j in range(10)
    ]
    bars_15m = [
        KlineBar(
            open_time_ms=start_ms - (10 - k) * 900_000,
            open=60500.0 + k * 40.0,
            high=60545.0 + k * 40.0,
            low=60495.0 + k * 40.0,
            close=60535.0 + k * 40.0,
            volume=600.0,
            close_time_ms=start_ms - (10 - k) * 900_000 + 899_999,
            taker_buy_base_vol=350.0,
            is_closed=True,
        )
        for k in range(10)
    ]
    return BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=61020.0,
        futures_mark=61024.0,
        binance_index=61021.0,
        funding_rate=0.0001,
        basis_bps=0.6,
        lead_lag_10s=2.0,
        cvd_15s=1.2,
        cvd_60s=3.5,
        cvd_300s=8.0,
        spot_obi5=0.2,
        fut_obi5=0.25,
        klines_1m=bars_1m,
        klines_5m=bars_5m,
        klines_15m=bars_15m,
        feed_age_ms=50,
        spot_connected=True,
        futures_connected=True,
    )


def test_stats_wilson_postfee_and_realized_stop_criteria() -> None:
    lo, hi = wilson_ci(12, 13)
    assert abs(lo - 0.667) < 0.015
    assert abs(hi - 0.986) < 0.015
    assert wilson_ci(0, 0) == (0.0, 0.0)

    # Post-fee PnL at $0.50 with 5% fee_rate: fee=0.0125, eff=0.5125 -> 10/0.5125 - 10 = 9.5122
    assert trade_pnl(10.0, 0.50, "WIN", fee_rate=0.05) == pytest.approx(9.5122, abs=1e-4)
    assert trade_pnl(10.0, 0.50, "WIN", fee_rate=0.0) == pytest.approx(10.0, abs=1e-4)
    assert trade_pnl(10.0, 0.50, "LOSS") == -10.0

    rows = [
        {"p_up_60": 0.75, "correct_60": 1},
        {"p_up_60": 0.25, "correct_60": 0},
        {"p_up_60": 0.85, "correct_60": 1},
    ]
    acc = accuracy_summary(rows, "correct_60")
    assert acc["all"]["n"] == 3
    assert acc["all"]["correct"] == 2

    buckets = bucket_accuracy(rows, "p_up_60", "correct_60")
    b70 = next(b for b in buckets if b["bucket"] == "70-80%")
    assert b70["n"] == 2
    assert b70["correct"] == 1

    # 29 Mode A trades -> CONTINUE with needed_more=1
    a29 = [{"mode": "A", "outcome": "WIN", "pnl_usdt": 1.0} for _ in range(29)]
    sc29 = stop_criteria(a29)
    assert sc29["mode_a"]["status"] == "CONTINUE"
    assert sc29["mode_a"]["needed_more"] == 1

    # 30 Mode A trades at realized $0.60 entry (be_wr ~ 0.612) and 70% WR -> CONTINUE!
    a30_cheap = [
        {
            "mode": "A",
            "outcome": "WIN" if i < 21 else "LOSS",
            "binance_entry_price": 0.60,
            "stake_usdt": 2.0,
            "pnl_usdt": 1.27 if i < 21 else -2.0,
        }
        for i in range(30)
    ]
    sc_cheap = stop_criteria(a30_cheap)
    assert sc_cheap["mode_a"]["break_even_wr"] == pytest.approx(0.612, abs=1e-3)
    assert sc_cheap["mode_a"]["status"] == "CONTINUE"

    # 30 Mode A trades at $0.76 entry (be_wr ~ 0.769), 21W/9L with negative PnL -> STOP_MODE_A via PnL < 0
    a30_exp = [
        {
            "mode": "A",
            "outcome": "WIN" if i < 21 else "LOSS",
            "binance_entry_price": 0.76,
            "stake_usdt": 2.0,
            "pnl_usdt": 0.60 if i < 21 else -2.0,
        }
        for i in range(30)
    ]
    sc_exp = stop_criteria(a30_exp)
    assert sc_exp["mode_a"]["break_even_wr"] == pytest.approx(0.7691, abs=1e-3)
    assert sc_exp["mode_a"]["status"] == "STOP_MODE_A"

    # 30 Mode A trades near break-even (22/30 = 73.3% < 75.9% BE, Wilson upper 85.9% >= 75.9%) & PnL >= 0
    # Must CONTINUE (no ~50% point-estimate false-stop)
    a30_be_no_false_stop = [
        {
            "mode": "A",
            "outcome": "WIN" if i < 22 else "LOSS",
            "binance_entry_price": 0.75,
            "stake_usdt": 2.0,
            "pnl_usdt": 0.75 if i < 22 else -2.0,  # +0.50 net PnL
        }
        for i in range(30)
    ]
    sc_be = stop_criteria(a30_be_no_false_stop)
    assert sc_be["mode_a"]["wilson_below_be"] is False
    assert sc_be["mode_a"]["status"] == "CONTINUE"

    # 30 Mode A trades where upper 95% Wilson CI < break-even (17/30 = 56.7%, CI_hi = 0.726 < 0.769) -> STOP_MODE_A
    a30_wilson_fail = [
        {
            "mode": "A",
            "outcome": "WIN" if i < 17 else "LOSS",
            "binance_entry_price": 0.76,
            "stake_usdt": 2.0,
            "pnl_usdt": 2.0 if i < 17 else -1.0,  # positive PnL, but Wilson CI strictly below BE
        }
        for i in range(30)
    ]
    sc_wilson_a = stop_criteria(a30_wilson_fail)
    assert sc_wilson_a["mode_a"]["wilson_below_be"] is True
    assert sc_wilson_a["mode_a"]["status"] == "STOP_MODE_A"

    # 50 Mode B trades at 18% WR and negative PnL -> STOP_MODE_B
    b50_low_wr = [{"mode": "B", "outcome": "WIN" if i < 9 else "LOSS", "pnl_usdt": 3.0 if i < 9 else -1.0} for i in range(50)]
    assert stop_criteria(b50_low_wr)["mode_b"]["status"] == "STOP_MODE_B"

    # 50 Mode B trades at 18% WR (CI_hi = 30.8% >= 20% BE) with positive PnL -> CONTINUE (no false-stop)
    b50_ci_ok = [{"mode": "B", "outcome": "WIN" if i < 9 else "LOSS", "pnl_usdt": 5.0 if i < 9 else -1.0} for i in range(50)]
    sc_b_ok = stop_criteria(b50_ci_ok)
    assert sc_b_ok["mode_b"]["wilson_below_be"] is False
    assert sc_b_ok["mode_b"]["status"] == "CONTINUE"

    # 50 Mode B trades where upper 95% Wilson CI < 20% (4/50 = 8%, CI_hi = 18.8% < 20%) -> STOP_MODE_B
    b50_wilson_fail = [{"mode": "B", "outcome": "WIN" if i < 4 else "LOSS", "pnl_usdt": 15.0 if i < 4 else -1.0} for i in range(50)]
    sc_b_w = stop_criteria(b50_wilson_fail)
    assert sc_b_w["mode_b"]["wilson_below_be"] is True
    assert sc_b_w["mode_b"]["status"] == "STOP_MODE_B"

    # 50 Mode B trades at 22% WR but negative PnL -> STOP_MODE_B
    b50_neg_pnl = [{"mode": "B", "outcome": "WIN" if i < 11 else "LOSS", "pnl_usdt": 1.0 if i < 11 else -1.0} for i in range(50)]
    assert stop_criteria(b50_neg_pnl)["mode_b"]["status"] == "STOP_MODE_B"


@pytest.mark.asyncio
async def test_unified_db_forward_crud_and_settle(tmp_path: Path) -> None:
    db = DatabaseRepository(tmp_path / "btc_sniper.db")
    await db.initialize()
    try:
        ep = 1_796_500_200
        await db.upsert_prediction(
            ep,
            round_start_ms=ep * 1000,
            round_end_ms=(ep + 300) * 1000,
            strike_60=61000.0,
            pred_dir_60="UP",
            p_up_60=0.78,
            tau_60=58.0,
            ts_60=ep * 1000 + 242_000,
        )
        # Later upsert must NOT overwrite earlier non-NULL pred_dir_60
        await db.upsert_prediction(
            ep,
            strike_60=61500.0,
            pred_dir_60="DOWN",
            p_up_60=0.31,
            had_signal=1,
            signal_mode="A",
            signal_dir="UP",
        )
        row = await db.get_prediction(ep)
        assert row is not None
        assert row["pred_dir_60"] == "UP"
        assert row["strike_60"] == 61000.0
        assert row["had_signal"] == 1
        assert row["signal_dir"] == "UP"

        tr_win = await db.add_manual_trade(
            epoch=ep,
            mode="A",
            direction="UP",
            binance_entry_price=0.50,
            stake_usdt=10.0,
            app_pmax=0.75,
        )
        tr_loss = await db.add_manual_trade(
            epoch=ep,
            mode="B",
            direction="DOWN",
            binance_entry_price=0.20,
            stake_usdt=5.0,
            app_pmax=0.25,
        )

        await db.settle_forward_round(ep, final_price=61120.0, outcome="UP", fee_rate=0.05)

        settled_pred = await db.get_prediction(ep)
        assert settled_pred is not None
        assert settled_pred["outcome"] == "UP"
        assert settled_pred["correct_60"] == 1
        assert settled_pred["final_price"] == 61120.0

        trades = await db.list_manual_trades(limit=10)
        by_id = {t["id"]: t for t in trades}
        assert by_id[tr_win["id"]]["outcome"] == "WIN"
        assert by_id[tr_win["id"]]["pnl_usdt"] == pytest.approx(9.5122, abs=1e-4)
        assert by_id[tr_loss["id"]]["outcome"] == "LOSS"
        assert by_id[tr_loss["id"]]["pnl_usdt"] == pytest.approx(-5.0, abs=1e-4)

        assert await db.delete_manual_trade(tr_loss["id"]) is True
        assert await db.delete_manual_trade(999999) is False
        exported = await db.export_forward_rows()
        assert len(exported["predictions"]) == 1
        assert len(exported["trades"]) == 1
    finally:
        await db.close()


def test_migrate_legacy_forward_db_preserves_ids_and_rows(tmp_path: Path) -> None:
    legacy_db = tmp_path / "forward_test.db"
    target_db = tmp_path / "btc_sniper.db"

    c_leg = sqlite3.connect(str(legacy_db))
    c_leg.executescript(
        """
        CREATE TABLE round_predictions (
            epoch INTEGER PRIMARY KEY, round_start_ms INTEGER, round_end_ms INTEGER,
            strike_60 REAL, pred_dir_60 TEXT, p_up_60 REAL, tau_60 REAL, ts_60 INTEGER,
            strike_180 REAL, pred_dir_180 TEXT, p_up_180 REAL, tau_180 REAL, ts_180 INTEGER,
            had_signal INTEGER NOT NULL DEFAULT 0, signal_mode TEXT, signal_dir TEXT,
            poly_up_ask_60 REAL, poly_down_ask_60 REAL, final_price REAL, outcome TEXT,
            correct_60 INTEGER, correct_180 INTEGER, settled_ts INTEGER
        );
        CREATE TABLE manual_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT, epoch INTEGER NOT NULL,
            mode TEXT NOT NULL, direction TEXT NOT NULL, binance_entry_price REAL NOT NULL,
            stake_usdt REAL NOT NULL, app_pmax REAL, poly_ask_at_entry REAL,
            above_pmax INTEGER NOT NULL DEFAULT 0, note TEXT, created_ts INTEGER NOT NULL,
            outcome TEXT, pnl_usdt REAL
        );
        INSERT INTO round_predictions (epoch, pred_dir_60, outcome, correct_60)
        VALUES (1796572200, 'UP', 'UP', 1), (1796572500, 'DOWN', 'UP', 0);
        INSERT INTO manual_trades (id, epoch, mode, direction, binance_entry_price, stake_usdt, created_ts, outcome, pnl_usdt)
        VALUES (7, 1796572200, 'A', 'UP', 0.73, 3.10, 1796572400000, 'WIN', 1.1466);
        """
    )
    c_leg.commit()
    c_leg.close()

    counts = migrate_forward_db(legacy_db, target_db)
    assert counts["round_predictions"] == 2
    assert counts["manual_trades"] == 1

    # Idempotent re-run does not duplicate rows
    counts2 = migrate_forward_db(legacy_db, target_db)
    assert counts2["round_predictions"] == 2
    assert counts2["manual_trades"] == 1

    chk = sqlite3.connect(str(target_db))
    tr_id = chk.execute("SELECT id, pnl_usdt FROM manual_trades").fetchone()
    chk.close()
    assert tr_id[0] == 7
    assert tr_id[1] == pytest.approx(1.1466)


@pytest.mark.asyncio
async def test_live_runner_capture_windows_and_auto_settlement(tmp_path: Path) -> None:
    epoch = 1_796_500_200
    # Start at tau = 225s (@4:00–3:30 early capture window 210..240s)
    now_holder = {"ms": (epoch + 75) * 1000}
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "btc_sniper.db",
    )
    b_snap = _minimal_binance_snapshot(epoch, now_holder["ms"])
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=61000.0,
        up_best_bid=0.69,
        up_best_ask=0.71,
        down_best_bid=0.28,
        down_best_ask=0.30,
        status="ACTIVE",
        feed_age_ms=100,
    )
    b_feed = _FakeBinanceFeed(b_snap)
    runner = LiveRunner(
        settings=cfg,
        binance_feed=b_feed,
        poly_feed=_FakePolyFeed(p_snap),
        enable_live_feeds=False,
        now_fn=lambda: now_holder["ms"],
    )
    await runner.start()
    try:
        p0 = runner.get_latest_payload()
        assert p0 is not None
        assert p0.forward_summary["live"]["captured_240"] is True
        assert p0.forward_summary["live"]["pred_dir_240"] in ("UP", "DOWN")
        assert p0.forward_summary["live"]["p_up_240"] is not None
        assert p0.forward_summary["live"]["captured_180"] is False
        assert p0.forward_summary["live"]["captured_60"] is False

        # Advance to tau = 170s (@3:00 capture window 165..180s)
        now_holder["ms"] = (epoch + 130) * 1000
        b_feed.snapshot = b_snap.model_copy(update={"ts_ms": now_holder["ms"]})
        p1 = await runner.recompute_now(broadcast=False)
        assert p1.forward_summary["live"]["captured_240"] is True
        assert p1.forward_summary["live"]["captured_180"] is True
        assert p1.forward_summary["live"]["pred_dir_180"] in ("UP", "DOWN")
        assert p1.forward_summary["live"]["p_up_180"] is not None
        assert p1.forward_summary["live"]["captured_60"] is False

        # Advance to tau = 55s (@1:00 capture window 45..60s)
        now_holder["ms"] = (epoch + 245) * 1000
        b_feed.snapshot = b_snap.model_copy(update={"ts_ms": now_holder["ms"]})
        p2 = await runner.recompute_now(broadcast=False)
        assert p2.forward_summary["live"]["captured_60"] is True
        assert p2.forward_summary["live"]["pred_dir_60"] in ("UP", "DOWN")
        assert p2.forward_summary["live"]["p_up_60"] is not None

        # Advance past epoch end -> RoundSynchronizer settles epoch & grades forward_summary!
        ep2 = epoch + 300
        now_holder["ms"] = (ep2 + 260) * 1000  # tau = 40s (late start -> no @4:00/@3:00/@1:00 capture for ep2)
        b_feed.snapshot = b_snap.model_copy(
            update={"ts_ms": now_holder["ms"], "spot_price": 61100.0, "binance_index": 61100.0}
        )
        p3 = await runner.recompute_now(broadcast=False)
        pred1 = await runner.db.get_prediction(epoch)
        pred2 = await runner.db.get_prediction(ep2)
        assert pred1 is not None and pred1["outcome"] in ("UP", "DOWN")
        assert pred1["correct_240"] is not None
        assert pred1["correct_180"] is not None
        assert pred1["correct_60"] is not None
        assert pred2 is not None and pred2["pred_dir_240"] is None and pred2["pred_dir_60"] is None and pred2["pred_dir_180"] is None
        assert p3.forward_summary["last_round"]["epoch"] == epoch
        assert p3.forward_summary["accuracy_240"]["all"]["n"] == 1
    finally:
        await runner.stop()


def test_unified_forward_endpoints_and_holdout_guard(tmp_path: Path) -> None:
    from app.config import BASE_DIR

    # Legacy unified-cleanup invariant
    for legacy_rel in (
        "main_plus.py",
        "app/main_plus.py",
        "scripts/run_server_plus.ps1",
        "RUNBOOK_ADDON.md",
        "app/addons",
        "web/addon",
    ):
        assert not (BASE_DIR / legacy_rel).exists(), f"Legacy path still exists: {legacy_rel}"

    # Default HoldoutGuardConfig disables all three modes for R4 capital protection
    default_hg = HoldoutGuardConfig()
    assert default_hg.mode_a_enabled is False
    assert default_hg.mode_b_enabled is False
    assert default_hg.mode_c_enabled is False
    assert len(default_hg.holdout_warnings) >= 3

    epoch = 1_796_500_200
    now_ms = epoch * 1000 + 180_000
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "btc_sniper.db",
        holdout_guard=HoldoutGuardConfig(
            mode_a_enabled=True,
            mode_b_enabled=False,
            holdout_warnings=["Mode B disabled: Holdout EV <= 0"],
        ),
    )
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    db = DatabaseRepository(cfg.db_path)
    runner = LiveRunner(
        settings=cfg,
        binance_feed=_FakeBinanceFeed(_minimal_binance_snapshot(epoch, now_ms)),
        poly_feed=_FakePolyFeed(
            PolymarketSnapshot(
                epoch=epoch,
                slug=f"btc-updown-5m-{epoch}",
                gamma_price_to_beat=61000.0,
                up_best_bid=0.69,
                up_best_ask=0.71,
                down_best_bid=0.28,
                down_best_ask=0.30,
                up_mid=0.70,
                down_mid=0.29,
                up_book_depth_usdc=2000.0,
                down_book_depth_usdc=2000.0,
                feed_age_ms=100,
                status="ACTIVE",
            )
        ),
        db=db,
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    app = create_app(runner=runner, settings=cfg, enable_live_feeds=False)

    with TestClient(app) as client:
        st = client.get("/api/state").json()
        assert "forward_summary" in st
        assert "holdout_guard" in st
        assert st["holdout_guard"]["mode_b_enabled"] is False
        assert st["mode_b_status"]["disabled_by_holdout"] is True
        assert any(c["name"] == "mode_b_holdout_guard" and not c["passed"] for c in st["mode_b_status"]["gate_checks"])

        summ = client.get("/api/forward/summary")
        assert summ.status_code == 200
        body = summ.json()
        for key in (
            "live",
            "last_round",
            "rounds",
            "accuracy_240",
            "accuracy_60",
            "accuracy_180",
            "accuracy_on_signal_rounds",
            "buckets_240",
            "buckets_60",
            "trades",
            "trade_stats",
        ):
            assert key in body
        assert "mode_c" in body["trade_stats"]

        bad = client.post(
            "/api/forward/trades",
            json={
                "mode": "A",
                "direction": "UP",
                "binance_entry_price": 1.5,
                "stake_usdt": 5.0,
            },
        )
        assert bad.status_code == 422

        good = client.post(
            "/api/forward/trades",
            json={
                "mode": "A",
                "direction": "UP",
                "binance_entry_price": 0.90,
                "stake_usdt": 5.0,
                "note": "test entry",
            },
        )
        assert good.status_code == 200
        tr = good.json()["trade"]
        assert tr["mode"] == "A"
        assert tr["binance_entry_price"] == 0.90
        if tr["app_pmax"] is not None:
            assert tr["above_pmax"] == 1

        csv_resp = client.get("/api/forward/export.csv")
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        assert "ROUND_PREDICTIONS" in csv_resp.text
        assert "pred_dir_240" in csv_resp.text
        assert "correct_240" in csv_resp.text
        assert "MANUAL_TRADES" in csv_resp.text

        good_c = client.post(
            "/api/forward/trades",
            json={
                "mode": "C",
                "direction": "UP",
                "binance_entry_price": 0.65,
                "stake_usdt": 2.0,
                "note": "mode C early test",
            },
        )
        assert good_c.status_code == 200
        assert good_c.json()["trade"]["mode"] == "C"
        assert client.delete(f"/api/forward/trades/{good_c.json()['trade']['id']}").status_code == 200

        del_resp = client.delete(f"/api/forward/trades/{tr['id']}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert client.delete(f"/api/forward/trades/{tr['id']}").status_code == 404


@pytest.mark.asyncio
async def test_legacy_sqlite_schema_upgrades_preserving_rows_for_mode_c_and_240(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_ab.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE round_predictions (
            epoch INTEGER PRIMARY KEY,
            round_start_ms INTEGER,
            round_end_ms INTEGER,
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
            correct_60 INTEGER,
            correct_180 INTEGER,
            settled_ts INTEGER
        );
        CREATE TABLE manual_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            epoch INTEGER NOT NULL,
            mode TEXT NOT NULL CHECK(mode IN ('A','B')),
            direction TEXT NOT NULL CHECK(direction IN ('UP','DOWN')),
            binance_entry_price REAL NOT NULL,
            stake_usdt REAL NOT NULL,
            app_pmax REAL,
            poly_ask_at_entry REAL,
            above_pmax INTEGER NOT NULL DEFAULT 0,
            note TEXT,
            created_ts INTEGER NOT NULL,
            outcome TEXT,
            pnl_usdt REAL
        );
        INSERT INTO round_predictions (epoch, pred_dir_60, outcome, correct_60)
        VALUES (1796572800, 'UP', 'UP', 1);
        INSERT INTO manual_trades (id, epoch, mode, direction, binance_entry_price, stake_usdt, created_ts, outcome, pnl_usdt)
        VALUES (3, 1796572800, 'A', 'UP', 0.73, 1.10, 1796572867537, 'LOSS', -1.10);
        """
    )
    conn.commit()
    conn.close()

    repo = DatabaseRepository(db_path)
    await repo.initialize()
    try:
        old_pred = await repo.get_prediction(1796572800)
        assert old_pred is not None and old_pred["correct_60"] == 1
        assert "pred_dir_240" in old_pred

        tr_c = await repo.add_manual_trade(
            epoch=1796573100,
            mode="C",
            direction="DOWN",
            binance_entry_price=0.66,
            stake_usdt=2.0,
        )
        assert tr_c["mode"] == "C"
        all_trades = await repo.list_all_manual_trades()
        ids = {t["id"] for t in all_trades}
        assert 3 in ids and tr_c["id"] in ids
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_honest_primary_grading_rejects_1m_flip_greenwash_and_returns_full_day(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "honest_grading.db"
    repo = DatabaseRepository(db_path)
    await repo.initialize()
    try:
        # Scenario matching user bug report (epoch 1796616000):
        # @4p-3p30=DOWN, @3:00=DOWN, @1:00=UP, OUTCOME=UP -> MUST grade primary_correct = 0 (WRONG!)
        await repo.upsert_prediction(
            1796616000,
            pred_dir_240="DOWN",
            p_up_240=0.42,
            pred_dir_180="DOWN",
            p_up_180=0.45,
            pred_dir_60="UP",
            p_up_60=0.91,
        )
        await repo.settle_forward_round(1796616000, final_price=70010.0, outcome="UP")

        # Insert 295 rounds total to verify full-day default limit >= 320 returns all of a 24h day (288 rounds)
        for i in range(1, 295):
            ep = 1796616000 + i * 300
            await repo.upsert_prediction(
                ep,
                pred_dir_240="UP",
                p_up_240=0.62,
                pred_dir_180="UP",
                p_up_180=0.65,
                pred_dir_60="UP",
                p_up_60=0.80,
            )
            await repo.settle_forward_round(ep, final_price=70050.0, outcome="UP")

        summary = await repo.get_forward_summary()
        assert len(summary["rounds"]) == 295
        target = next(r for r in summary["rounds"] if r["epoch"] == 1796616000)
        assert target["correct_240"] == 0
        assert target["correct_180"] == 0
        assert target["correct_60"] == 1
        assert target["primary_source"] == "240"
        assert target["primary_dir"] == "DOWN"
        assert target["primary_correct"] == 0
        assert target["late_flip"] == 1
        assert summary["accuracy_primary"]["all"]["n"] == 295
        assert summary["accuracy_primary"]["all"]["correct"] == 294
    finally:
        await repo.close()


@pytest.mark.asyncio
async def test_ai_lock_controller_holds_noisy_tick_and_locks_breakout(tmp_path: Path) -> None:
    epoch = 1_796_625_900
    now_holder = {"ms": (epoch + 61) * 1000}  # tau = 239s (start of @4p-3p30)
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "btc_sniper.db",
    )
    b_snap = _minimal_binance_snapshot(epoch, now_holder["ms"])
    # Put spot barely below strike ($61,000 vs strike $61,010) -> weak ~45-55% coin flip!
    k1 = list(b_snap.klines_1m)
    k1[-1] = k1[-1].model_copy(update={"open": 61010.0, "close": 61002.0, "low": 60995.0, "high": 61015.0})
    b_weak = b_snap.model_copy(
        update={
            "spot_price": 61002.0,
            "binance_index": 61002.0,
            "futures_mark": 61002.0,
            "klines_1m": k1,
            "cvd_15s": -0.2,
            "cvd_60s": -0.2,
            "spot_obi5": 0.0,
            "fut_obi5": 0.0,
            "lead_lag_10s": 0.0,
        }
    )
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=61010.0,
        status="ACTIVE",
        up_best_bid=0.44,
        up_best_ask=0.46,
        down_best_bid=0.54,
        down_best_ask=0.56,
        feed_age_ms=100,
    )
    b_feed = _FakeBinanceFeed(b_weak)
    runner = LiveRunner(
        settings=cfg,
        binance_feed=b_feed,
        poly_feed=_FakePolyFeed(p_snap),
        enable_live_feeds=False,
        now_fn=lambda: now_holder["ms"],
    )
    await runner.start()
    try:
        # Lock strike = 61010 and re-evaluate weak tick at tau = 239s: AI MUST HOLD, NOT lock 55% noise!
        p_hold = await runner.set_manual_strike(61010.0, epoch=epoch)
        lf = p_hold.forward_summary["live"]
        assert lf["captured_240"] is False
        assert lf["ai_lock_status"] == "HOLDING"
        assert lf["ai_active_window"] == "@4p–3p30"

        # Now price breaks out upward at tau = 221s (still inside [210, 240]) -> AI MUST LOCK UP!
        now_holder["ms"] = (epoch + 79) * 1000
        k1_brk = list(k1)
        k1_brk[-1] = k1_brk[-1].model_copy(update={"close": 61095.0, "high": 61100.0})
        b_feed.snapshot = b_weak.model_copy(
            update={
                "ts_ms": now_holder["ms"],
                "spot_price": 61095.0,
                "binance_index": 61095.0,
                "futures_mark": 61105.0,
                "klines_1m": k1_brk,
                "cvd_15s": 4.0,
                "cvd_60s": 3.5,
                "spot_obi5": 0.4,
                "fut_obi5": 0.5,
            }
        )
        p_brk = await runner.recompute_now(broadcast=False)
        lf2 = p_brk.forward_summary["live"]
        assert lf2["captured_240"] is True
        assert lf2["pred_dir_240"] == "UP"
        assert lf2["ai_locked_dir"] == "UP"
        assert lf2["ai_lock_status"] == "LOCKED"
    finally:
        await runner.stop()


@pytest.mark.asyncio
async def test_ai_lock_controller_overrides_spot_scan_on_strong_live_orderflow(tmp_path: Path) -> None:
    from copy import deepcopy
    from app.config import get_settings

    prod_weights = get_settings().model_artifact_path
    if not prod_weights.exists():
        pytest.skip("Production prob_model_weights.json not present")

    epoch = 1_796_626_200
    now_holder = {"ms": (epoch + 88) * 1000}  # tau = 212s (at @4p-3p30 AI deadline synthesis)
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "btc_sniper.db",
        model_artifact_path=prod_weights,
    )
    b_base = _minimal_binance_snapshot(epoch, now_holder["ms"])
    # Put Spot slightly BELOW Strike ($61,015 < $61,020 -> raw Spot chart = DOWN)
    # while Futures surge, 15s CVD accelerates, and L2 OBI + lead-lag are strongly UP!
    f1 = deepcopy(b_base.klines_1m)
    f1[-1] = f1[-1].model_copy(update={"close": 61085.0, "high": 61090.0, "volume": 400.0, "taker_buy_base_vol": 360.0})
    i1 = deepcopy(b_base.klines_1m)
    i1[-1] = i1[-1].model_copy(update={"close": 61070.0})
    b_strong = b_base.model_copy(
        update={
            "spot_price": 61015.0,
            "futures_mark": 61085.0,
            "binance_index": 61070.0,
            "cvd_15s": 18.0,
            "cvd_60s": 12.0,
            "spot_obi5": 0.65,
            "fut_obi5": 0.75,
            "lead_lag_10s": 0.0012,
            "fut_klines_1m": f1,
            "index_klines_1m": i1,
        }
    )
    p_snap = PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}", gamma_price_to_beat=61020.0, status="ACTIVE", feed_age_ms=100)
    db_repo = DatabaseRepository(cfg.db_path)
    await db_repo.initialize()
    await db_repo.record_strike_override(epoch, 61020.0, None)
    await db_repo.close()

    runner = LiveRunner(
        settings=cfg,
        binance_feed=_FakeBinanceFeed(b_strong),
        poly_feed=_FakePolyFeed(p_snap),
        enable_live_feeds=False,
        now_fn=lambda: now_holder["ms"],
    )
    await runner.start()
    try:
        payload = runner.get_latest_payload()
        assert payload is not None
        lf = payload.forward_summary["live"]
        assert lf["price_scan_dir"] == "DOWN"
        assert payload.probs.counter_chart is True
        assert payload.probs.ai_dir == "UP"
        assert lf["captured_240"] is True
        assert lf["pred_dir_240"] == "UP"
        assert lf["ai_locked_dir"] == "UP"
        assert lf["lock_meta_240"]["counter_chart"] is True
    finally:
        await runner.stop()
