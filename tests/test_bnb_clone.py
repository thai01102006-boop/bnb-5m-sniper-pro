from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import FeedConfig, Settings
from app.engine.live_runner import LiveRunner
from app.engine.round_sync import RoundSynchronizer
from app.feeds.binance_ws import BinanceFeed
from app.main import create_app
from app.models import BinanceSnapshot, FeatureVector, KlineBar, PolymarketSnapshot
from app.quant.features import FeatureExtractor
from app.quant.signals import evaluate_early_4m30_execution_guards
from app.storage.db import DatabaseRepository


def _make_bnb_klines(n: int = 280, start_ms: int = 1_700_000_100_000, drift: float = 0.03) -> list[KlineBar]:
    bars: list[KlineBar] = []
    px = 446.50
    for i in range(n):
        t0 = start_ms + i * 60_000
        o = px
        c = round(px + drift + (0.01 if i % 2 == 0 else -0.005), 4)
        bars.append(
            KlineBar(
                open_time_ms=t0,
                close_time_ms=t0 + 59_999,
                open=o,
                high=round(max(o, c) + 0.08, 4),
                low=round(min(o, c) - 0.08, 4),
                close=c,
                volume=120.0 + (i % 5) * 10.0,
                taker_buy_base_vol=72.0,
                is_closed=True,
            )
        )
        px = c
    return bars


class _StubPolyFeed:
    def __init__(self, snap: PolymarketSnapshot) -> None:
        self._snap = snap

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(
        self,
        epoch: int,
        now_ms: int | None = None,
        synthetic_fair_up: float | None = None,
    ) -> PolymarketSnapshot:
        return self._snap.model_copy(update={"epoch": epoch, "slug": f"bnb-updown-5m-{epoch}"})


def test_bnb_settings_and_ws_cent_precision() -> None:
    cfg = Settings()
    assert cfg.app_name == "BNB 5m Sniper Pro"
    assert cfg.port == 8001
    assert cfg.db_path.name == "bnb_sniper.db"
    assert cfg.settlement_venue == "BINANCE_SPOT"
    assert cfg.trading_agents.ticker == "BNB-USD"
    assert cfg.holdout_guard.mode_a_enabled is False

    feed = BinanceFeed(FeedConfig())
    ep = 1_700_000_100
    k5_msg = json.dumps(
        {
            "stream": "bnbusdt@kline_5m",
            "data": {
                "e": "kline",
                "k": {
                    "t": ep * 1000,
                    "T": (ep + 300) * 1000 - 1,
                    "i": "5m",
                    "o": "446.72",
                    "h": "446.80",
                    "l": "446.70",
                    "c": "446.74",
                    "v": "320.5",
                    "V": "190.0",
                    "x": False,
                },
            },
        }
    )
    feed._handle_spot_message(k5_msg)
    assert feed._klines_5m[-1].open == pytest.approx(446.72)

    agg_msg = json.dumps(
        {
            "stream": "bnbusdt@aggTrade",
            "data": {"e": "aggTrade", "p": "446.75", "q": "1.5", "T": ep * 1000 + 2500, "m": False},
        }
    )
    feed._handle_spot_message(agg_msg)
    snap = feed.get_snapshot(now_ms=ep * 1000 + 2600)
    assert snap.spot_price == pytest.approx(446.75)

    rs = RoundSynchronizer(settlement_venue="BINANCE_SPOT")
    rs._rounds[ep] = rs._get_or_init_round(ep).model_copy(
        update={"binance_open_strike": 446.72, "active_strike": 446.72, "strike_source": "BINANCE_OPEN"}
    )
    nudged = asyncio.run(rs.nudge_manual_strike(ep, 0.01, now_ms=ep * 1000 + 3000))
    assert nudged.active_strike == pytest.approx(446.73)


def test_bnb_scaled_execution_guards_and_api_ui(tmp_path: Path) -> None:
    epoch = 1_764_600_000
    now_ms = (epoch + 150) * 1000
    bars = _make_bnb_klines(280, start_ms=(epoch - 275 * 60) * 1000, drift=0.02)
    b_open_5m = bars[-3].open

    # Build a first 1m bar with buy_ratio = 45% (< 49% trap threshold)
    bars_trap = list(bars[:-2]) + [
        KlineBar(
            open_time_ms=epoch * 1000,
            close_time_ms=epoch * 1000 + 59_999,
            open=b_open_5m,
            high=446.88,
            low=446.78,
            close=446.85,
            volume=100.0,
            taker_buy_base_vol=45.0,
            is_closed=True,
        ),
        bars[-1],
    ]
    snap_trap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=446.85,
        futures_mark=446.70,  # -0.15 USD on BNB <= -0.12 threshold
        binance_index=446.84,
        klines_1m=bars_trap,
        last_update_ms=now_ms,
    )
    fv = FeatureExtractor().compute(binance=snap_trap, strike=b_open_5m, now_sec=now_ms / 1000.0)
    guards = evaluate_early_4m30_execution_guards(
        epoch=epoch, direction="UP", p_up_eff=0.72, fv=fv, poly=None, binance=snap_trap
    )
    assert guards["fut_minus_spot_usd"] == pytest.approx(-0.15)
    assert guards["fut_taker_trap_veto"] is True

    # Test API + HTML UI
    snap_live = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 0.04,
        binance_index=bars[-1].close - 0.02,
        klines_1m=bars,
        last_update_ms=now_ms,
    )
    p_snap = PolymarketSnapshot(epoch=epoch, slug=f"bnb-updown-5m-{epoch}", status="UNAVAILABLE")

    class _MockBFeed:
        def get_snapshot(self, now_ms: int | None = None) -> BinanceSnapshot:
            return snap_live

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    cfg = Settings(db_path=tmp_path / "bnb_api.db")
    db = DatabaseRepository(cfg.db_path)
    runner = LiveRunner(
        settings=cfg,
        binance_feed=_MockBFeed(),
        poly_feed=_StubPolyFeed(p_snap),
        db=db,
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    app = create_app(runner=runner, settings=cfg, enable_live_feeds=False)
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["app_name"] == "BNB 5m Sniper Pro"
        assert h["settlement_venue"] == "BINANCE_SPOT"

        st = client.get("/api/state").json()
        assert st["settlement_venue"] == "BINANCE_SPOT"
        assert 400.0 <= st["market"]["spot_price"] <= 600.0

        nudge = client.post("/api/strike/nudge", json={"delta": 0.01, "epoch": epoch})
        assert nudge.status_code == 200
        assert nudge.json()["strike_state"]["strike_source"] == "MANUAL"

        html = client.get("/").text
        assert "BNB 5m Sniper Pro" in html
        assert "BNBUSDT" in html
        assert 'data-step="-0.01"' in html
        assert 'data-step="0.01"' in html

        # Backup endpoint returns valid gzipped SQLite snapshot
        bk = client.get("/api/backup/db.gz")
        assert bk.status_code == 200
        assert bk.headers["content-type"] == "application/gzip"

        import gzip
        import sqlite3
        from scripts.merge_state_backup import merge_sqlite_gz

        # Seed existing snapshot with 1 settled round, merge with an empty snapshot -> must preserve existing row
        existing_db = tmp_path / "existing.db"
        conn = sqlite3.connect(str(existing_db))
        conn.executescript(Path("app/storage/db.py").read_text(encoding="utf-8").split('_SCHEMA_SQL = """')[1].split('"""')[0])
        conn.execute(
            "INSERT INTO round_predictions (epoch, round_start_ms, round_end_ms, outcome, correct_240, had_signal) VALUES (?, ?, ?, ?, ?, ?)",
            (1764599700, 1764599700000, 1764600000000, "UP", 1, 0),
        )
        conn.commit()
        conn.close()
        existing_gz = tmp_path / "existing.db.gz"
        existing_gz.write_bytes(gzip.compress(existing_db.read_bytes()))
        incoming_gz = tmp_path / "incoming.db.gz"
        incoming_gz.write_bytes(bk.content)
        merged_gz = tmp_path / "merged.db.gz"

        res = merge_sqlite_gz(existing_gz, incoming_gz, merged_gz)
        assert res["merged_rounds"] >= 1
        m_db = tmp_path / "verify_merged.db"
        m_db.write_bytes(gzip.decompress(merged_gz.read_bytes()))
        mc = sqlite3.connect(str(m_db))
        ep_rows = [r[0] for r in mc.execute("SELECT epoch FROM round_predictions").fetchall()]
        mc.close()
        assert 1764599700 in ep_rows


def test_cloud_seed_restore_without_postgres(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from app.storage.cloud_sync import is_cloud_sync_enabled, restore_from_postgres_or_seed

    assert is_cloud_sync_enabled() is False
    seed_gz = Path(__file__).resolve().parent.parent / "deploy" / "seed" / "bnb_sniper.db.gz"
    target_db = tmp_path / "restored.db"
    res = restore_from_postgres_or_seed(target_db, seed_gz_path=seed_gz)
    assert res["restored"] is True
    assert res["source"] == "seed"
    assert res["rounds"] >= 30
    assert target_db.exists()


def _make_bnb_early_bars(
    epoch: int, *, first_bar_delta: float = 0.08, first_bar_tbr: float = 0.75
) -> list[KlineBar]:
    start_ms = epoch * 1000 - 499 * 60_000
    bars: list[KlineBar] = []
    px = 445.00
    for i in range(499):
        t0 = start_ms + i * 60_000
        swing = 0.12 if (i // 12) % 2 == 0 else -0.12
        o = round(445.00 + swing, 4)
        c = round(o + (0.015 if i % 2 == 0 else -0.010), 4)
        bars.append(
            KlineBar(
                open_time_ms=t0,
                close_time_ms=t0 + 59_999,
                open=o,
                high=round(max(o, c) + 0.06, 4),
                low=round(min(o, c) - 0.06, 4),
                close=c,
                volume=120.0,
                taker_buy_base_vol=64.0,
                is_closed=True,
            )
        )
        px = c
    o0 = px
    c0 = round(o0 + first_bar_delta, 4)
    bars.append(
        KlineBar(
            open_time_ms=epoch * 1000,
            close_time_ms=epoch * 1000 + 59_999,
            open=o0,
            high=round(max(o0, c0) + 0.01, 4),
            low=round(min(o0, c0) - 0.01, 4),
            close=c0,
            volume=240.0,
            taker_buy_base_vol=round(240.0 * first_bar_tbr, 4),
            is_closed=True,
        )
    )
    return bars


def test_bnb_whipsaw_deadband_and_poly_gap_venue_gating() -> None:
    from app.quant.early_4m30 import evaluate_early_4m30

    epoch = 1_794_808_800
    now_ms = epoch * 1000 + 80_000
    bars = _make_bnb_early_bars(epoch, first_bar_delta=0.40, first_bar_tbr=0.82)
    strike = bars[-1].open

    # BNB $0.05 oscillations across strike must be detected as whipsaw (Fix #2: no $1.0 BTC deadband)
    ticks = [
        (epoch * 1000 + 60_000, strike + 0.05),
        (epoch * 1000 + 65_000, strike - 0.05),
        (epoch * 1000 + 70_000, strike + 0.04),
        (epoch * 1000 + 75_000, strike - 0.04),
        (epoch * 1000 + 80_000, strike + 0.05),
    ]
    res_ws = evaluate_early_4m30(
        bars_1m=bars,
        now_ms=now_ms,
        tau_sec=220.0,
        active_strike=strike,
        spot_price=strike + 0.05,
        subminute_ticks=ticks,
        settlement_venue="BINANCE_SPOT",
    )
    assert res_ws.diagnostics.subminute_flip_count >= 2
    assert "SUBMINUTE_STRIKE_WHIPSAW" in res_ws.diagnostics.failure_flags
    assert res_ws.lock_verdict == "DELAY_VETO"
    assert res_ws.should_lock is False

    # Fix #4: Polymarket $2.00 strike gap must be ignored on BINANCE_SPOT, flagged on POLYMARKET
    res_spot = evaluate_early_4m30(
        bars_1m=bars,
        now_ms=now_ms,
        tau_sec=220.0,
        active_strike=strike,
        spot_price=strike + 0.35,
        poly_strike=strike - 2.00,
        settlement_venue="BINANCE_SPOT",
    )
    assert "STRIKE_BASIS_GAP_HIGH" not in res_spot.diagnostics.failure_flags

    res_poly = evaluate_early_4m30(
        bars_1m=bars,
        now_ms=now_ms,
        tau_sec=220.0,
        active_strike=strike,
        spot_price=strike + 0.35,
        poly_strike=strike - 2.00,
        settlement_venue="POLYMARKET",
    )
    assert "STRIKE_BASIS_GAP_HIGH" in res_poly.diagnostics.failure_flags


def test_bnb_70pct_gate_qualified_and_thin_margin_warning(tmp_path: Path) -> None:
    from app.quant.early_4m30 import evaluate_early_4m30
    from app.storage.db import _enrich_prediction_row

    epoch = 1_794_808_800
    now_ms = epoch * 1000 + 65_000
    bars = _make_bnb_early_bars(epoch, first_bar_delta=0.14, first_bar_tbr=0.58)
    strike = bars[-1].open
    res_mid = evaluate_early_4m30(
        bars_1m=bars,
        now_ms=now_ms,
        tau_sec=235.0,
        active_strike=strike,
        spot_price=strike + 0.14,
        settlement_venue="BINANCE_SPOT",
    )
    if res_mid.confidence_4m30 < 0.66:
        assert res_mid.lock_verdict == "DELAY_VETO"
        assert res_mid.should_lock is False

    # DB enrichment: < 0.66 on @4p-3p30 -> CHOP_SKIP, >= 0.66 -> QUALIFIED
    low_row = _enrich_prediction_row(
        {"epoch": epoch, "pred_dir_240": "UP", "p_up_240": 0.64, "outcome": "UP", "correct_240": 1}
    )
    assert low_row["primary_quality_tag"] == "CHOP_SKIP"
    assert low_row["primary_qualified"] is False

    ok_row = _enrich_prediction_row(
        {"epoch": epoch, "pred_dir_240": "UP", "p_up_240": 0.74, "outcome": "UP", "correct_240": 1}
    )
    assert ok_row["primary_quality_tag"] == "QUALIFIED"
    assert ok_row["primary_qualified"] is True

    # Pipeline >= 92% runaway on @4p-3p30 -> OVERPRICED_SKIP
    from app.engine.signal_pipeline import SignalPipeline
    from app.agents.gemini_external_intel import GeminiExternalIntelService
    from app.agents.trading_agents_bridge import TradingAgentsBridge
    from app.models import ProbEstimate
    from app.quant.signals import SignalEngine

    cfg = Settings(db_path=tmp_path / "pipe.db")
    pipe = SignalPipeline(
        settings=cfg,
        signal_engine=SignalEngine(cfg.fee.model_copy()),
        trading_agents_bridge=TradingAgentsBridge(config=cfg.trading_agents, artifacts_dir=cfg.artifacts_dir),
        gemini_intel=GeminiExternalIntelService(data_dir=tmp_path),
    )
    bars_strong = _make_bnb_early_bars(epoch, first_bar_delta=0.65, first_bar_tbr=0.90)
    snap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars_strong[-1].close,
        futures_mark=bars_strong[-1].close + 0.05,
        binance_index=bars_strong[-1].close,
        klines_1m=bars_strong,
        last_update_ms=now_ms,
    )
    fv = FeatureExtractor().compute(binance=snap, strike=bars_strong[-1].open, now_sec=now_ms / 1000.0)
    probs_hi = ProbEstimate(
        p_phys_up=0.94, p_cal_up=0.95, p_cal_down=0.05, confidence_band=(0.90, 0.99),
        model_version="bayes-multifeed-t5-v4-bnb", oos_brier=0.16, mu_drift_z=0.45, vol_scale=0.80,
        ai_dir="UP", chart_dir="UP", counter_chart=False,
    )
    e4_hi = evaluate_early_4m30(
        bars_1m=bars_strong, now_ms=now_ms, tau_sec=212.0,
        active_strike=bars_strong[-1].open, spot_price=bars_strong[-1].close,
        settlement_venue="BINANCE_SPOT",
    )
    lock_res = pipe.evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=212.0, tau_hi=240.0, tau_lo=210.0, deadline_sec=212.5,
        conf_thresh=0.66, fv=fv, probs=probs_hi, early_4m30=e4_hi, binance=snap,
    )
    assert lock_res["should_lock"] is False
    assert lock_res["terminal_skip"] is True
    assert lock_res["mode"] == "OVERPRICED_SKIP"
    assert lock_res["thin_margin_warning"] is True


def _make_pipeline(tmp_path: Path):
    from app.agents.gemini_external_intel import GeminiExternalIntelService
    from app.agents.trading_agents_bridge import TradingAgentsBridge
    from app.engine.signal_pipeline import SignalPipeline
    from app.quant.signals import SignalEngine

    cfg = Settings(db_path=tmp_path / "pipe_unit.db")
    pipe = SignalPipeline(
        settings=cfg,
        signal_engine=SignalEngine(cfg.fee.model_copy()),
        trading_agents_bridge=TradingAgentsBridge(config=cfg.trading_agents, artifacts_dir=cfg.artifacts_dir),
        gemini_intel=GeminiExternalIntelService(data_dir=tmp_path),
    )
    return cfg, pipe


def test_two_stage_no_forced_deadline_and_stage2_fallback(tmp_path: Path) -> None:
    from app.models import ProbEstimate
    from app.quant.early_4m30 import evaluate_early_4m30
    from app.storage.db import _enrich_prediction_row

    _, pipe = _make_pipeline(tmp_path)
    epoch = 1_794_808_800
    now_ms = epoch * 1000 + 88_000  # tau = 212.0 <= deadline 212.5
    bars = _make_bnb_early_bars(epoch, first_bar_delta=0.10, first_bar_tbr=0.52)
    strike = bars[-1].open
    snap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 0.02,
        binance_index=bars[-1].close,
        klines_1m=bars,
        last_update_ms=now_ms,
    )
    fv = FeatureExtractor().compute(binance=snap, strike=strike, now_sec=now_ms / 1000.0)
    probs = ProbEstimate(
        p_phys_up=0.60, p_cal_up=0.61, p_cal_down=0.39, confidence_band=(0.55, 0.67),
        model_version="bayes-multifeed-t5-v4-bnb", oos_brier=0.16, mu_drift_z=0.05, vol_scale=0.90,
        ai_dir="UP", chart_dir="UP", counter_chart=False,
    )
    e4_veto = evaluate_early_4m30(
        bars_1m=bars, now_ms=now_ms, tau_sec=212.0,
        active_strike=strike, spot_price=bars[-1].close,
        settlement_venue="BINANCE_SPOT",
    )
    res_240 = pipe.evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=212.0, tau_hi=240.0, tau_lo=210.0, deadline_sec=212.5,
        conf_thresh=0.66, fv=fv, probs=probs, early_4m30=e4_veto, binance=snap,
    )
    assert res_240["should_lock"] is False
    assert res_240["terminal_skip"] is True
    assert res_240["mode"] == "ABSTAIN_SKIP"
    assert res_240["dir"] is None

    # Stage 2 (@3:00) clean fallback: conf=0.78, dist=$0.30 >= $0.10, |z|=0.85 >= 0.45 -> confirms
    fv_180 = fv.model_copy(update={"spot_price": strike + 0.30, "z_dist": 0.85, "market_regime": "normal"})
    probs_180 = ProbEstimate(
        p_phys_up=0.77, p_cal_up=0.78, p_cal_down=0.22, confidence_band=(0.72, 0.84),
        model_version="bayes-multifeed-t5-v4-bnb", oos_brier=0.16, mu_drift_z=0.20, vol_scale=0.88,
        ai_dir="UP", chart_dir="UP", counter_chart=False,
    )
    res_180 = pipe.evaluate_ai_window_lock(
        epoch=epoch, key="180", tau_sec=175.0, tau_hi=180.0, tau_lo=165.0, deadline_sec=167.0,
        conf_thresh=0.72, fv=fv_180, probs=probs_180, binance=snap,
    )
    assert res_180["should_lock"] is True
    assert res_180["dir"] == "UP"
    assert res_180["min_payout_ratio"] == pytest.approx(0.20)

    # DB grading shifts primary to @3:00 when Stage 1 is ABSTAIN_SKIP
    row_fb = _enrich_prediction_row(
        {
            "epoch": epoch,
            "lock_mode_240": "ABSTAIN_SKIP",
            "pred_dir_240": None,
            "p_up_240": 0.61,
            "lock_mode_180": "AI_CONFIRMED",
            "pred_dir_180": "UP",
            "p_up_180": 0.78,
            "outcome": "UP",
            "correct_180": 1,
        }
    )
    assert row_fb["primary_source"] == "180"
    assert row_fb["primary_quality_tag"] == "QUALIFIED"
    assert row_fb["primary_correct"] == 1


def test_overpriced_gate_and_low_vol_chop_prob_cap(tmp_path: Path) -> None:
    from app.models import ProbEstimate
    from app.quant.early_4m30 import evaluate_early_4m30

    _, pipe = _make_pipeline(tmp_path)
    epoch = 1_794_808_800
    now_ms = epoch * 1000 + 68_000  # tau = 232.0
    # TIGHT_USD_DISTANCE (< $0.08 on BNB) must trigger DELAY_VETO even with strong directional bar
    bars_tight = _make_bnb_early_bars(epoch, first_bar_delta=0.05, first_bar_tbr=0.85)
    strike = bars_tight[-1].open
    e4_tight = evaluate_early_4m30(
        bars_1m=bars_tight, now_ms=now_ms, tau_sec=232.0,
        active_strike=strike, spot_price=strike + 0.05,
        settlement_venue="BINANCE_SPOT",
    )
    assert e4_tight.lock_verdict == "DELAY_VETO"
    assert "TIGHT_USD_DISTANCE" in e4_tight.diagnostics.failure_flags

    # low_vol_chop regime clamps fake 99.5% probability to <= 0.94 and overpriced gate blocks > 92%
    bars_strong = _make_bnb_early_bars(epoch, first_bar_delta=0.65, first_bar_tbr=0.90)
    snap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars_strong[-1].close,
        futures_mark=bars_strong[-1].close + 0.04,
        binance_index=bars_strong[-1].close,
        klines_1m=bars_strong,
        last_update_ms=now_ms,
    )
    fv_chop = FeatureExtractor().compute(binance=snap, strike=bars_strong[-1].open, now_sec=now_ms / 1000.0)
    fv_chop = fv_chop.model_copy(update={"market_regime": "low_vol_chop"})
    probs_fake = ProbEstimate(
        p_phys_up=0.99, p_cal_up=0.005, p_cal_down=0.995, confidence_band=(0.005, 0.05),
        model_version="bayes-multifeed-t5-v4-bnb", oos_brier=0.16, mu_drift_z=-0.40, vol_scale=0.65,
        ai_dir="DOWN", chart_dir="DOWN", counter_chart=False,
    )
    res_chop = pipe.evaluate_ai_window_lock(
        epoch=epoch, key="180", tau_sec=166.0, tau_hi=180.0, tau_lo=165.0, deadline_sec=167.0,
        conf_thresh=0.72, fv=fv_chop, probs=probs_fake, binance=snap,
    )
    assert res_chop["should_lock"] is False
    assert res_chop["terminal_skip"] is True
    assert res_chop["p_up"] >= 0.06
    assert res_chop["conf"] <= 0.94
    assert res_chop["mode"] == "OVERPRICED_SKIP"

    # Regression for Polymarket $0.99 empty-book bug: on BINANCE_SPOT, poly ask=0.99 must NOT trigger OVERPRICED_SKIP
    poly_empty = PolymarketSnapshot(
        epoch=epoch, slug=f"bnb-updown-5m-{epoch}", status="ACTIVE",
        up_best_bid=0.01, up_best_ask=0.99, down_best_bid=0.01, down_best_ask=0.99,
    )
    fv_norm = fv_chop.model_copy(update={"spot_price": strike + 0.35, "z_dist": 0.90, "market_regime": "normal"})
    probs_good = ProbEstimate(
        p_phys_up=0.75, p_cal_up=0.76, p_cal_down=0.24, confidence_band=(0.70, 0.82),
        model_version="bayes-multifeed-t5-v4-bnb", oos_brier=0.16, mu_drift_z=0.20, vol_scale=0.90,
        ai_dir="UP", chart_dir="UP", counter_chart=False,
    )
    res_spot_ok = pipe.evaluate_ai_window_lock(
        epoch=epoch, key="180", tau_sec=175.0, tau_hi=180.0, tau_lo=165.0, deadline_sec=167.0,
        conf_thresh=0.72, fv=fv_norm, probs=probs_good, poly=poly_empty, binance=snap,
    )
    assert res_spot_ok["should_lock"] is True
    assert res_spot_ok["dir"] == "UP"
    assert res_spot_ok["mode"] == "AI_CONFIRMED"


def test_db_lock_mode_migration_and_abstain_grading(tmp_path: Path) -> None:
    import sqlite3
    from app.storage.db import _enrich_prediction_row

    # Build legacy DB without lock_mode_240 / lock_mode_180
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE round_predictions (
            epoch INTEGER PRIMARY KEY,
            round_start_ms INTEGER,
            round_end_ms INTEGER,
            pred_dir_240 TEXT,
            p_up_240 REAL,
            tau_240 REAL,
            pred_dir_60 TEXT,
            p_up_60 REAL,
            had_signal INTEGER NOT NULL DEFAULT 0,
            outcome TEXT,
            correct_240 INTEGER,
            correct_60 INTEGER
        );
        INSERT INTO round_predictions VALUES
            (1797243600, 1797243600000, 1797243900000, 'DOWN', 0.005, 212.01, 'UP', 0.836, 0, 'UP', 0, 1);
        """
    )
    conn.commit()
    conn.close()

    # Initialize DatabaseRepository on top of legacy DB -> must add missing columns without losing row
    repo = DatabaseRepository(legacy_db)

    async def _init_close() -> None:
        await repo.initialize()
        await repo.close()

    asyncio.run(_init_close())
    c2 = sqlite3.connect(str(legacy_db))
    cols = {r[1] for r in c2.execute("PRAGMA table_info(round_predictions)").fetchall()}
    rows = c2.execute("SELECT epoch, outcome FROM round_predictions").fetchall()
    c2.close()
    assert "lock_mode_240" in cols
    assert "lock_mode_180" in cols
    assert rows == [(1797243600, "UP")]

    # Legacy forced deadline row (tau_240 <= 212.5, lock_mode_240 is None) must be tagged DEADLINE_SKIP
    legacy_row = _enrich_prediction_row(
        {"epoch": 1797243600, "pred_dir_240": "DOWN", "p_up_240": 0.005, "tau_240": 212.01, "outcome": "UP", "correct_240": 0}
    )
    assert legacy_row["primary_quality_tag"] == "DEADLINE_SKIP"
    assert legacy_row["primary_qualified"] is False

    # Terminal skip at both Stage 1 & Stage 2 must stay ABSTAIN_SKIP and NEVER fall back to @1:00
    skip_row = _enrich_prediction_row(
        {
            "epoch": 1797244000,
            "lock_mode_240": "ABSTAIN_SKIP",
            "pred_dir_240": None,
            "lock_mode_180": "ABSTAIN_SKIP",
            "pred_dir_180": None,
            "pred_dir_60": "UP",
            "p_up_60": 0.85,
            "outcome": "DOWN",
            "correct_60": 0,
        }
    )
    assert skip_row["primary_quality_tag"] == "ABSTAIN_SKIP"
    assert skip_row["primary_source"] is None
    assert skip_row["primary_correct"] is None
    assert skip_row["primary_qualified"] is False


def test_240_never_falls_back_to_ai_deadline_when_early_invalid(tmp_path: Path) -> None:
    from app.models import ProbEstimate

    _, pipe = _make_pipeline(tmp_path)
    epoch = 1_794_808_800
    now_ms = epoch * 1000 + 88_000
    bars = _make_bnb_early_bars(epoch, first_bar_delta=0.40, first_bar_tbr=0.80)
    strike = bars[-1].open
    snap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 0.03,
        binance_index=bars[-1].close,
        klines_1m=bars,
        last_update_ms=now_ms,
    )
    fv = FeatureExtractor().compute(binance=snap, strike=strike, now_sec=now_ms / 1000.0)
    probs = ProbEstimate(
        p_phys_up=0.76, p_cal_up=0.77, p_cal_down=0.23, confidence_band=(0.71, 0.83),
        model_version="bayes-multifeed-t5-v4-bnb", oos_brier=0.16, mu_drift_z=0.15, vol_scale=0.90,
        ai_dir="UP", chart_dir="UP", counter_chart=False,
    )
    res_dead = pipe.evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=212.0, tau_hi=240.0, tau_lo=210.0, deadline_sec=212.5,
        conf_thresh=0.70, fv=fv, probs=probs, early_4m30=None, binance=snap,
    )
    assert res_dead["should_lock"] is False
    assert res_dead["terminal_skip"] is True
    assert res_dead["mode"] == "ABSTAIN_SKIP"
    assert res_dead["dir"] is None


def test_backfill_parsers_and_pre_alert_math_no_nameerror(tmp_path: Path) -> None:
    from app.feeds.binance_ws import (
        parse_gateio_klines,
        parse_mexc_klines,
        parse_okx_klines,
        synthesize_htf_bars,
    )

    now_ms = 1_794_808_920_000
    t0_s = (now_ms // 1000) - 600
    gate_rows = [
        [str(t0_s + i * 60), "1000.0", str(445.0 + i * 0.1), str(445.2 + i * 0.1), str(444.9 + i * 0.1), str(445.0 + i * 0.05), "25.0", "true"]
        for i in range(10)
    ]
    g_bars = parse_gateio_klines(gate_rows, now_ms=now_ms)
    assert len(g_bars) == 10
    assert g_bars[0].open_time_ms < g_bars[-1].open_time_ms
    assert len(synthesize_htf_bars(g_bars, 5)) >= 2

    okx_rows = [
        [str((t0_s + i * 60) * 1000), "445.0", "445.3", "444.8", "445.2", "30.0"]
        for i in range(9, -1, -1)
    ]
    o_bars = parse_okx_klines(okx_rows, now_ms=now_ms)
    assert len(o_bars) == 10
    assert o_bars[0].open_time_ms < o_bars[-1].open_time_ms

    mexc_rows = [
        [(t0_s + i * 60) * 1000, "445.0", "445.3", "444.8", "445.2", "30.0", (t0_s + i * 60) * 1000 + 59_999, "13350.0"]
        for i in range(10)
    ]
    m_bars = parse_mexc_klines(mexc_rows, now_ms=now_ms)
    assert len(m_bars) == 10

    # Regression for NameError: name 'math' is not defined in LiveRunner pre-alert @4:00
    epoch = 1_794_808_800
    pre_ms = epoch * 1000 + 55_000  # tau = 245.0s inside [240.5, 250.0]
    bars = _make_bnb_early_bars(epoch, first_bar_delta=0.45, first_bar_tbr=0.85)
    snap = BinanceSnapshot(
        ts_ms=pre_ms,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 0.04,
        binance_index=bars[-1].close,
        klines_1m=bars,
        last_update_ms=pre_ms,
    )

    class _MockFeed:
        def get_snapshot(self, now_ms: int | None = None) -> BinanceSnapshot:
            return snap

        def get_backfill_status(self) -> dict[str, object]:
            return {"source": "mock", "k1": len(bars), "k5": 0, "k15": 0, "fut": 0, "idx": 0, "errors": []}

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    cfg = Settings(db_path=tmp_path / "pre_alert.db")
    runner = LiveRunner(
        settings=cfg,
        binance_feed=_MockFeed(),
        poly_feed=_StubPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"bnb-updown-5m-{epoch}", status="UNAVAILABLE")),
        db=DatabaseRepository(cfg.db_path),
        enable_live_feeds=False,
        now_fn=lambda: pre_ms,
    )

    async def _run_pre_tick() -> None:
        await runner.db.initialize()
        try:
            payload = await runner.recompute_now(broadcast=False)
            assert payload.strike_state.tau_sec == pytest.approx(245.0)
        finally:
            await runner.db.close()

    asyncio.run(_run_pre_tick())


def test_bnb_loaded_weights_and_strict_causality() -> None:
    from app.quant.binance_patterns import _d5_predict_from_features
    from app.quant.early_4m30 import evaluate_early_4m30
    from app.quant.probability import ProbabilityModel

    root = Path(__file__).resolve().parent.parent
    pm = ProbabilityModel(root / "artifacts" / "prob_model_weights.json")
    assert pm.model_version == "bayes-multifeed-t5-v4-bnb"
    assert pm.mode == "bayes_t5_v4"

    d5_out = _d5_predict_from_features([0.0] * 35)
    assert d5_out is not None and 0.0 < d5_out[0] < 1.0

    epoch = 1_794_808_800
    now_ms = epoch * 1000 + 65_000
    bars = _make_bnb_early_bars(epoch, first_bar_delta=0.45, first_bar_tbr=0.80)
    strike = bars[-1].open
    clean = evaluate_early_4m30(
        bars_1m=bars, now_ms=now_ms, tau_sec=235.0, active_strike=strike,
        spot_price=bars[-1].close, settlement_venue="BINANCE_SPOT",
    )
    future_bar = KlineBar(
        open_time_ms=epoch * 1000 + 60_000,
        close_time_ms=epoch * 1000 + 119_999,
        open=bars[-1].close,
        high=bars[-1].close + 9.0,
        low=bars[-1].close - 9.0,
        close=bars[-1].close - 8.0,
        volume=9999.0,
        taker_buy_base_vol=100.0,
        is_closed=True,
    )
    mutated = evaluate_early_4m30(
        bars_1m=bars + [future_bar], now_ms=now_ms, tau_sec=235.0, active_strike=strike,
        spot_price=bars[-1].close, settlement_venue="BINANCE_SPOT",
    )
    assert clean.model_dump(exclude={"eval_latency_ms"}) == mutated.model_dump(exclude={"eval_latency_ms"})
