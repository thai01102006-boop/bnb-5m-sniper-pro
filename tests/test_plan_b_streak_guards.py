from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Optional

from app.agents.trading_agents_bridge import LiveBTC5mContext, TradingAgentsBridge
from app.config import BASE_DIR, HoldoutGuardConfig, Settings
from app.engine.live_runner import LiveRunner
from app.models import (
    BinanceSnapshot,
    FeatureVector,
    HoldoutGuardStatus,
    KlineBar,
    PolymarketSnapshot,
    ProbEstimate,
)
from app.quant.early_4m30 import Early4m30Diagnostics, Early4m30ScanResult
from app.quant.patterns import PatternScanResult
from app.storage.db import DatabaseRepository, _enrich_prediction_row
from tests.test_api import MockBinanceFeed, MockPolyFeed, _build_bullish_snapshot


def _make_klines_with_first_bar(epoch: int, buy_ratio_m1: float) -> list[KlineBar]:
    bars: list[KlineBar] = []
    start_ms = (epoch - 20 * 60) * 1000
    px = 47000.0
    for i in range(25):
        op = start_ms + i * 60_000
        cl = op + 59_999
        vol = 20.0
        tb = vol * (buy_ratio_m1 if op == epoch * 1000 else 0.5)
        o = px
        c = o + (18.0 if op == epoch * 1000 else -2.0)
        bars.append(
            KlineBar(
                open_time_ms=op,
                open=o,
                high=max(o, c) + 4.0,
                low=min(o, c) - 4.0,
                close=c,
                volume=vol,
                close_time_ms=cl,
                taker_buy_base_vol=tb,
                is_closed=True,
            )
        )
        px = c
    return bars


def _make_fv(epoch: int, tau_sec: float, spot: float, strike: float) -> FeatureVector:
    return FeatureVector(
        ts_ms=int((epoch + 300 - tau_sec) * 1000),
        epoch=epoch,
        tau_sec=tau_sec,
        tau_min=max(tau_sec / 60.0, 0.25),
        spot_price=spot,
        active_strike=strike,
        z_dist=0.85,
        sigma_1m=0.0009,
        mtf_score=0,
        mtf_1m=1,
        mtf_5m=-1,
        mtf_15m=-1,
        vol_zscore=0.4,
        cvd_zscore_15s=0.3,
        cvd_zscore_60s=0.2,
        obi_blended=0.1,
        lead_lag_10s=0.0,
        lead_lag_z=0.0,
        basis_bps=-3.8,
        wick_rejection_up=0.1,
        wick_rejection_down=0.2,
        spread_pct=0.02,
    )


def _scan(epoch: int, tau_sec: float, dir_: str, p_up: float) -> Early4m30ScanResult:
    conf = p_up if dir_ == "UP" else (1.0 - p_up)
    return Early4m30ScanResult(
        round_epoch=epoch,
        ts_ms=int((epoch + 300 - tau_sec) * 1000),
        tau_sec=tau_sec,
        in_window=True,
        p_up_4m30=p_up,
        p_down_4m30=1.0 - p_up,
        confidence_4m30=conf,
        direction_4m30=dir_,  # type: ignore[arg-type]
        lock_verdict="CONFIRM",
        should_lock=True,
        lock_direction=dir_,  # type: ignore[arg-type]
        lock_reason_vi="fixture confirm",
        diagnostics=Early4m30Diagnostics(first_bar_closed=True, strike_gap_usd=3.0),
        is_valid=True,
    )


def test_early_4m30_sha256_preserved() -> None:
    digest = hashlib.sha256((BASE_DIR / "app" / "quant" / "early_4m30.py").read_bytes()).hexdigest()
    assert digest == "7cb519aea8902ee9f0dd0b8300362d0fc7d49d65e73b8f47c0c3e77e2ae471b4"


def test_plan_b_blocks_streak5_traps_and_passes_clean_0750(tmp_path: Path) -> None:
    epoch = 1796690100
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "planb.db",
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(_build_bullish_snapshot(epoch, (epoch + 63) * 1000)),
        poly_feed=MockPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}")),
        enable_live_feeds=False,
    )
    fv = _make_fv(epoch, tau_sec=235.0, spot=47139.3, strike=47122.25)
    probs = ProbEstimate(
        p_phys_up=0.70, p_cal_up=0.70, p_cal_down=0.30,
        confidence_band=(0.62, 0.78), model_version="t", ai_dir="UP", chart_dir="UP",
    )

    # 1) 07:35-like Bull Trap: fut-spot=-19.5, buyR=45%, Polymarket UP mid=0.445
    b_trap = BinanceSnapshot(
        ts_ms=(epoch + 65) * 1000, spot_price=47139.3, futures_mark=47119.8,
        binance_index=47138.0, klines_1m=_make_klines_with_first_bar(epoch, 0.45),
        spot_connected=True, futures_connected=True,
    )
    p_opp = PolymarketSnapshot(
        epoch=epoch, slug="x", status="ACTIVE", up_mid=0.445, down_mid=0.555, up_best_ask=0.45, down_best_ask=0.56,
    )
    res_trap = runner._evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=235.0, tau_hi=240.0, tau_lo=210.0,
        deadline_sec=212.5, conf_thresh=0.64, fv=fv, probs=probs,
        early_4m30=_scan(epoch, 235.0, "UP", 0.72), poly=p_opp, binance=b_trap,
    )
    assert res_trap["should_lock"] is False
    assert res_trap["mode"] == "AI_VETO_CHOP"
    assert res_trap["early_verdict"] == "DELAY_VETO"

    # 2) Symmetric Bear Trap: DOWN with futures premium +18 and aggressive buying buyR=0.56
    runner._ai_window_state.clear()
    b_bear_trap = BinanceSnapshot(
        ts_ms=(epoch + 65) * 1000, spot_price=47100.0, futures_mark=47118.0,
        binance_index=47100.0, klines_1m=_make_klines_with_first_bar(epoch, 0.56),
        spot_connected=True, futures_connected=True,
    )
    res_bear = runner._evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=235.0, tau_hi=240.0, tau_lo=210.0,
        deadline_sec=212.5, conf_thresh=0.64,
        fv=_make_fv(epoch, 235.0, 47100.0, 47122.25),
        probs=ProbEstimate(p_phys_up=0.28, p_cal_up=0.28, p_cal_down=0.72, confidence_band=(0.64, 0.80), model_version="t", ai_dir="DOWN", chart_dir="DOWN"),
        early_4m30=_scan(epoch, 235.0, "DOWN", 0.28),
        poly=PolymarketSnapshot(epoch=epoch, slug="x", status="ACTIVE", up_mid=0.58, down_mid=0.42),
        binance=b_bear_trap,
    )
    assert res_bear["should_lock"] is False
    assert res_bear["mode"] == "AI_VETO_CHOP"

    # 3) 07:30-like low-conf 52.2% chop is rejected (<58%)
    runner._ai_window_state.clear()
    b_chop = BinanceSnapshot(
        ts_ms=(epoch + 65) * 1000, spot_price=47139.3, futures_mark=47137.0,
        binance_index=47139.0, klines_1m=_make_klines_with_first_bar(epoch, 0.52),
        spot_connected=True, futures_connected=True,
    )
    p_align = PolymarketSnapshot(epoch=epoch, slug="x", status="ACTIVE", up_mid=0.58, down_mid=0.42, up_best_ask=0.59)
    res_chop = runner._evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=235.0, tau_hi=240.0, tau_lo=210.0,
        deadline_sec=212.5, conf_thresh=0.64, fv=fv,
        probs=ProbEstimate(p_phys_up=0.52, p_cal_up=0.52, p_cal_down=0.48, confidence_band=(0.45, 0.59), model_version="t", ai_dir="UP", chart_dir="UP"),
        early_4m30=_scan(epoch, 235.0, "UP", 0.525), poly=p_align, binance=b_chop,
    )
    assert res_chop["should_lock"] is False

    # 4) 07:45-style spike-and-fade requires >= 10s sustained direction (HOLDING at +0s..+9s, CONFIRM at +10s)
    runner._ai_window_state.clear()
    b_good = BinanceSnapshot(
        ts_ms=(epoch + 63) * 1000, spot_price=46952.7, futures_mark=46955.0,
        binance_index=46953.0, klines_1m=_make_klines_with_first_bar(epoch, 0.77),
        spot_connected=True, futures_connected=True,
    )
    r_t0 = runner._evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=237.0, tau_hi=240.0, tau_lo=210.0,
        deadline_sec=212.5, conf_thresh=0.64, fv=fv, probs=probs,
        early_4m30=_scan(epoch, 237.0, "UP", 0.85),
        poly=PolymarketSnapshot(epoch=epoch, slug="x", status="ACTIVE", up_mid=0.84, down_mid=0.16),
        binance=b_good,
    )
    assert r_t0["should_lock"] is False
    assert r_t0["mode"] == "HOLDING"

    r_t5 = runner._evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=232.0, tau_hi=240.0, tau_lo=210.0,
        deadline_sec=212.5, conf_thresh=0.64, fv=fv, probs=probs,
        early_4m30=_scan(epoch, 232.0, "UP", 0.85),
        poly=PolymarketSnapshot(epoch=epoch, slug="x", status="ACTIVE", up_mid=0.84, down_mid=0.16),
        binance=b_good,
    )
    assert r_t5["should_lock"] is False
    assert r_t5["mode"] == "HOLDING"

    # Strong buyR=77% passes even if futures mark lags (-22.8 like 07:50!) once 10s elapsed
    r_t10 = runner._evaluate_ai_window_lock(
        epoch=epoch, key="240", tau_sec=226.0, tau_hi=240.0, tau_lo=210.0,
        deadline_sec=212.5, conf_thresh=0.64, fv=fv, probs=probs,
        early_4m30=_scan(epoch, 226.0, "UP", 0.85),
        poly=PolymarketSnapshot(epoch=epoch, slug="x", status="ACTIVE", up_mid=0.86, down_mid=0.14),
        binance=b_good.model_copy(update={"futures_mark": 46952.7 - 22.8}),
    )
    assert r_t10["should_lock"] is True
    assert r_t10["mode"] == "AI_4M30_CONFIRMED"
    assert r_t10["dir"] == "UP"


def test_trading_agents_downgrades_plan_b_bull_trap_and_poly_disagree(tmp_path: Path) -> None:
    epoch = 1796690400
    fv = _make_fv(epoch, tau_sec=230.0, spot=47072.5, strike=47043.19)
    probs = ProbEstimate(
        p_phys_up=0.72, p_cal_up=0.72, p_cal_down=0.28,
        confidence_band=(0.64, 0.80), model_version="t", ai_dir="UP", chart_dir="UP",
    )
    b_trap = BinanceSnapshot(
        ts_ms=(epoch + 70) * 1000, spot_price=47072.5, futures_mark=47053.7,
        binance_index=47071.0, klines_1m=_make_klines_with_first_bar(epoch, 0.43),
        spot_connected=True, futures_connected=True,
    )
    p_opp = PolymarketSnapshot(epoch=epoch, slug="x", status="ACTIVE", up_mid=0.44, down_mid=0.56)
    ctx = LiveBTC5mContext(
        epoch=epoch, tau_sec=230.0, stage_key="@4p-3p30|TEST_TRAP",
        binance=b_trap, fv=fv, probs=probs, poly=p_opp,
        pattern_scan=PatternScanResult(round_epoch=epoch, ts_ms=b_trap.ts_ms, tau_sec=230.0),
        holdout_guard=HoldoutGuardStatus(),
        early_4m30=_scan(epoch, 230.0, "UP", 0.747),
    )
    bridge = TradingAgentsBridge(artifacts_dir=tmp_path)
    ev = bridge.evaluate_sync(ctx)
    assert ev.intervention_action == "DELAY_VETO"
    assert ev.direction == "NONE"
    assert ev.trader_action == "Hold"


def test_db_enrichment_quality_tags_and_honest_1796616000(tmp_path: Path) -> None:
    async def _run() -> None:
        repo = DatabaseRepository(tmp_path / "qual.db")
        await repo.initialize()
        try:
            # 1) Late @1:00 restart
            await repo.upsert_prediction(epoch=1000, pred_dir_60="UP", p_up_60=0.99, ts_60=1240000)
            await repo.settle_forward_round(epoch=1000, final_price=47000.0, outcome="DOWN")
            # 2) Low-conf chop <58%
            await repo.upsert_prediction(epoch=1300, pred_dir_240="UP", p_up_240=0.522, ts_240=1365000)
            await repo.settle_forward_round(epoch=1300, final_price=47000.0, outcome="DOWN")
            # 3) Qualified >=58% win
            await repo.upsert_prediction(epoch=1600, pred_dir_240="UP", p_up_240=0.78, ts_240=1665000)
            await repo.settle_forward_round(epoch=1600, final_price=47100.0, outcome="UP")
            # 4) Epoch 1796616000 honest grading stays primary_correct == 0
            await repo.upsert_prediction(epoch=1796616000, pred_dir_240="DOWN", p_up_240=0.39, pred_dir_60="UP", p_up_60=0.85)
            await repo.settle_forward_round(epoch=1796616000, final_price=47100.0, outcome="UP")

            summary = await repo.get_forward_summary()
            by_ep = {r["epoch"]: r for r in summary["rounds"]}
            assert by_ep[1000]["primary_quality_tag"] == "LATE_RESTART_60"
            assert by_ep[1000]["primary_correct"] == 0
            assert by_ep[1000]["qualified_correct"] is None
            assert by_ep[1300]["primary_quality_tag"] == "CHOP_SKIP"
            assert by_ep[1300]["qualified_correct"] is None
            assert by_ep[1600]["primary_quality_tag"] == "QUALIFIED"
            assert by_ep[1600]["qualified_correct"] == 1
            assert by_ep[1796616000]["primary_correct"] == 0
            assert by_ep[1796616000]["primary_quality_tag"] == "QUALIFIED"
            assert summary["accuracy_qualified"]["all"]["n"] == 2
            assert summary["accuracy_qualified"]["all"]["correct"] == 1
            assert summary["skipped_chop_or_late_count"] == 2
        finally:
            await repo.close()

    asyncio.run(_run())
