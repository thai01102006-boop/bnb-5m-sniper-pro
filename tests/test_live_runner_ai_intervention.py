from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient
import pytest

from app.config import FeedConfig, Settings
from app.engine.live_runner import LiveRunner
from app.feeds.binance_ws import BinanceFeed
from app.main import create_app
from app.models import (
    BinanceSnapshot,
    FeatureVector,
    KlineBar,
    PolymarketSnapshot,
    ProbEstimate,
    TradingAgentsEvaluation,
)
from app.quant.patterns import AIIntervention, DetectedPattern, PatternScanResult
from app.quant.signals import SignalEngine
from app.storage.db import DatabaseRepository
from tests.test_api import MockBinanceFeed, MockPolyFeed, _build_bullish_snapshot


def _build_post_round_b3_snapshot(epoch: int, now_ms: int) -> BinanceSnapshot:
    start_ms = epoch * 1000
    t0 = start_ms - 520 * 60_000
    bars_1m: list[KlineBar] = []
    px = 82000.0
    for i in range(520):
        t_open = t0 + i * 60_000
        if i < 495:
            o = px
            c = px + 0.2
            h = max(o, c) + 6.0
            l = min(o, c) - 6.0
            vol = 10.0
            tb = 5.0
        elif i < 519:
            o = px
            c = px - 35.0
            h = o + 5.0
            l = c - 5.0
            vol = 18.0
            tb = 5.0
        else:
            # Reversal hammer right before round open
            o = px
            c = px + 12.0
            h = px + 18.0
            l = px - 65.0
            vol = 25.0
            tb = 16.0
        bars_1m.append(
            KlineBar(
                open_time_ms=t_open,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=vol,
                close_time_ms=t_open + 59_999,
                taker_buy_base_vol=tb,
                is_closed=True,
            )
        )
        px = c

    bars_5m: list[KlineBar] = []
    for j in range(0, 520, 5):
        grp = bars_1m[j : j + 5]
        bars_5m.append(
            KlineBar(
                open_time_ms=grp[0].open_time_ms,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
                close_time_ms=grp[-1].close_time_ms,
                taker_buy_base_vol=sum(x.taker_buy_base_vol for x in grp),
                is_closed=True,
            )
        )
    return BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=px,
        futures_mark=px + 6.0,
        binance_index=px + 2.0,
        funding_rate=0.0001,
        basis_bps=0.8,
        lead_lag_10s=0.0003,
        cvd_15s=10.0,
        cvd_60s=15.0,
        spot_obi5=0.35,
        fut_obi5=0.45,
        klines_1m=bars_1m,
        klines_5m=bars_5m,
        klines_15m=bars_5m[-10:],
        feed_age_ms=50,
        spot_connected=True,
        futures_connected=True,
    )


def test_trading_agents_rest_endpoints_and_payload_fields(tmp_path: Path) -> None:
    epoch = 1796500200
    now_ms = (epoch + 2) * 1000  # @5:00 start of round (tau = 298s)
    b_snap = _build_post_round_b3_snapshot(epoch, now_ms)
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=b_snap.spot_price,
        up_best_bid=0.50,
        up_best_ask=0.52,
        down_best_bid=0.47,
        down_best_ask=0.49,
        status="ACTIVE",
        feed_age_ms=80,
    )
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "ta_api.db",
        settlement_venue="POLYMARKET",
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_snap),
        poly_feed=MockPolyFeed(p_snap),
        db=DatabaseRepository(cfg.db_path),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    app = create_app(runner=runner, settings=cfg, enable_live_feeds=False)

    with TestClient(app) as client:
        st = client.get("/api/state").json()
        assert st["ui_version"] == "20261207f"
        assert st["holdout_guard"]["mode_a_enabled"] is False
        assert st["holdout_guard"]["mode_b_enabled"] is False
        assert st["holdout_guard"]["mode_c_enabled"] is False
        assert st["holdout_guard"]["post_round_enabled"] is True

        # @5:00 M2-verified B3_VWAP240_Z2.0_S2.0_REV signal surfaced in post_round_signal
        prs = st["post_round_signal"]
        assert prs is not None
        assert prs["rule_id"] == "B3_VWAP240_Z2.0_S2.0_REV"
        assert prs["action"] == "ENTER_UP"
        assert prs["action_label_vi"] == "VÀO TĂNG ĐẦU PHIÊN"
        assert prs["holdout_ev_verified"] is True
        assert prs["r4_gated"] is False
        assert prs["auto_signal_eligible"] is True

        # TradingAgents endpoints return real Vietnamese council output
        r_latest = client.get("/api/trading-agents/latest")
        assert r_latest.status_code == 200
        ta_lat = r_latest.json()
        assert ta_lat["ticker"] == "BTC-USD"
        assert ta_lat["rating"] in ("Buy", "Overweight", "Hold", "Underweight", "Sell")
        assert ta_lat["portfolio_decision_vi"]

        r_eval = client.post("/api/trading-agents/evaluate")
        assert r_eval.status_code == 200
        ta_ev = r_eval.json()
        assert ta_ev["epoch"] == epoch
        assert ta_ev["bull_summary_vi"]
        assert ta_ev["bear_summary_vi"]

        # @5:00 verified kèo -> exactly one deduplicated POST_ROUND_5M00 audio AlertEvent per (epoch, alert_key)
        st2 = client.get("/api/state").json()
        b3_alerts = [
            a
            for a in st2["recent_alerts"]
            if a["alert_key"] == "POST_ROUND_5M00:B3_VWAP240_Z2.0_S2.0_REV" and a["epoch"] == epoch
        ]
        assert len(b3_alerts) == 1
        b3 = b3_alerts[0]
        assert b3["alert_tier"] == "POST_ROUND_5M00"
        assert b3["direction"] == "UP"
        assert b3["auto_signal_eligible"] is True and b3["r4_gated"] is False
        assert b3["voice_vi"].startswith("Có kèo 5 phút đầu phiên: Vào Tăng")
        assert b3["alert_seq"] == b3["id"] >= 1
        assert st2["boot_id"] == b3["boot_id"]
        assert st2["early_4m30"] is not None
        assert st2["early_4m30_signal"]["action"] == "WAIT"  # tau=298s: outside @4p–3p30s window


@pytest.mark.asyncio
async def test_live_runner_ai_lock_vetos_chop_and_confirms_intra_counter_trend(tmp_path: Path) -> None:
    epoch = 1796500500
    # Start at tau = 180s (@3:00 window) with INTRA_B3_VWAP_WICK_tau180 triggered
    now_holder = {"ms": (epoch + 120) * 1000}
    b_base = _build_post_round_b3_snapshot(epoch, now_holder["ms"])
    strike = b_base.spot_price
    k1 = list(b_base.klines_1m)
    k1.append(
        KlineBar(
            open_time_ms=epoch * 1000,
            open=strike,
            high=strike + 2.0,
            low=strike - 70.0,
            close=strike - 65.0,
            volume=22.0,
            close_time_ms=epoch * 1000 + 59_999,
            taker_buy_base_vol=6.0,
            is_closed=True,
        )
    )
    k1.append(
        KlineBar(
            open_time_ms=epoch * 1000 + 60_000,
            open=strike - 65.0,
            high=strike - 60.0,
            low=strike - 135.0,
            close=strike - 72.0,
            volume=30.0,
            close_time_ms=epoch * 1000 + 119_999,
            taker_buy_base_vol=14.0,
            is_closed=True,
        )
    )
    b_intra = b_base.model_copy(
        update={
            "spot_price": strike - 72.0,
            "binance_index": strike - 70.0,
            "futures_mark": strike - 65.0,
            "klines_1m": k1,
            "cvd_15s": 12.0,
            "cvd_60s": 8.0,
            "spot_obi5": 0.4,
            "fut_obi5": 0.5,
        }
    )
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=strike,
        up_best_bid=0.14,
        up_best_ask=0.16,
        down_best_bid=0.82,
        down_best_ask=0.84,
        status="ACTIVE",
        feed_age_ms=80,
    )
    from app.config import TradingAgentsConfig

    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "ct_ai.db",
        trading_agents=TradingAgentsConfig(legacy_council_enabled=True),
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_intra),
        poly_feed=MockPolyFeed(p_snap),
        enable_live_feeds=False,
        now_fn=lambda: now_holder["ms"],
    )
    await runner.start()
    try:
        payload = runner.get_latest_payload()
        assert payload is not None
        assert payload.pattern_scan is not None
        assert "INTRA_B3_VWAP_WICK_tau180" in {p.id for p in payload.pattern_scan.patterns}
        assert payload.post_round_signal is not None
        assert payload.post_round_signal.rule_id == "INTRA_B3_VWAP_WICK_tau180"
        assert payload.post_round_signal.action == "ENTER_UP"
        assert payload.trading_agents is not None
        assert payload.trading_agents.direction == "UP"
        assert payload.trading_agents.intervention_action == "COUNTER_TREND"
        live_fs = payload.forward_summary["live"]
        assert live_fs["ai_lock_status"] == "LOCKED"
        lock_meta_180 = live_fs["lock_meta_180"]
        assert lock_meta_180 is not None
        assert lock_meta_180["mode"] in ("AI_CONFIRMED", "AI_COUNTER_TREND")
        assert lock_meta_180["ta_rating"] is not None
        assert lock_meta_180["ta_trader_action"] is not None
    finally:
        await runner.stop()


def _make_fv(
    *,
    ts_ms: int,
    epoch: int,
    tau_sec: float,
    spot_price: float,
    active_strike: float,
    z_dist: float,
    sigma_1m: float,
) -> FeatureVector:
    return FeatureVector(
        ts_ms=ts_ms,
        epoch=epoch,
        tau_sec=tau_sec,
        tau_min=tau_sec / 60.0,
        spot_price=spot_price,
        active_strike=active_strike,
        z_dist=z_dist,
        sigma_1m=sigma_1m,
        mtf_score=0,
        mtf_1m=0,
        mtf_5m=0,
        mtf_15m=0,
        vol_zscore=0.5,
        cvd_zscore_15s=0.1,
        cvd_zscore_60s=0.1,
        obi_blended=0.05,
        lead_lag_10s=0.0,
        lead_lag_z=0.0,
        basis_bps=0.5,
        wick_rejection_up=0.2,
        wick_rejection_down=0.2,
        spread_pct=0.001,
        is_valid=True,
    )


@pytest.mark.asyncio
async def test_live_runner_chop_veto_produces_holding_and_ai_veto_chop(tmp_path: Path) -> None:
    epoch = 1796500800
    now_ms = (epoch + 120) * 1000  # tau = 180s inside @3:00 window (165..185s, deadline 167s)
    b_base = _build_bullish_snapshot(epoch, now_ms)
    flat_bars = [
        KlineBar(
            open_time_ms=b.open_time_ms,
            open=82000.0,
            high=82002.0,
            low=81998.0,
            close=82000.5,
            volume=10.0,
            close_time_ms=b.close_time_ms,
            taker_buy_base_vol=5.0,
            is_closed=True,
        )
        for b in b_base.klines_1m
    ]
    b_chop = b_base.model_copy(
        update={
            "spot_price": 82000.5,
            "futures_mark": 82000.8,
            "binance_index": 82000.4,
            "cvd_15s": 0.1,
            "cvd_60s": 0.2,
            "spot_obi5": 0.02,
            "fut_obi5": 0.03,
            "klines_1m": flat_bars,
        }
    )
    p_chop = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=82000.0,
        up_best_bid=0.49,
        up_best_ask=0.51,
        down_best_bid=0.48,
        down_best_ask=0.50,
        status="ACTIVE",
        feed_age_ms=80,
    )
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "chop_veto.db",
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_chop),
        poly_feed=MockPolyFeed(p_chop),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    await runner.start()
    try:
        payload = runner.get_latest_payload()
        assert payload is not None
        assert payload.forward_summary["live"]["ai_lock_status"] == "HOLDING"

        fv_chop = _make_fv(
            ts_ms=now_ms,
            epoch=epoch,
            tau_sec=180.0,
            spot_price=82000.5,
            active_strike=82000.0,
            z_dist=0.10,
            sigma_1m=0.0002,
        )
        probs_chop = ProbEstimate(
            p_phys_up=0.52,
            p_cal_up=0.62,
            p_cal_down=0.38,
            confidence_band=(0.55, 0.69),
            model_version="test",
            ai_dir="UP",
            chart_dir="UP",
            counter_chart=False,
            mu_drift_z=0.01,
        )
        ta_veto_eval = TradingAgentsEvaluation(
            available=True,
            epoch=epoch,
            stage_key="@3:00",
            rating="Hold",
            trader_action="Hold",
            direction="NONE",
            intervention_action="DELAY_VETO",
            confidence_adj=-0.045,
        )
        gate_res = runner._evaluate_ai_window_lock(
            epoch=epoch,
            key="180",
            tau_sec=180.0,
            tau_hi=180.0,
            tau_lo=165.0,
            deadline_sec=167.0,
            conf_thresh=0.68,
            fv=fv_chop,
            probs=probs_chop,
            pattern_scan=None,
            trading_agents=ta_veto_eval,
        )
        assert gate_res["should_lock"] is False
        assert gate_res["mode"] == "AI_VETO_CHOP"
    finally:
        await runner.stop()


def test_ai_window_lock_intra_counter_trend_not_self_vetoed_at_small_z_dist(tmp_path: Path) -> None:
    epoch = 1796501100
    now_ms = (epoch + 120) * 1000
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "small_z.db",
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(_build_bullish_snapshot(epoch, now_ms)),
        poly_feed=MockPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}")),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    fv = _make_fv(
        ts_ms=now_ms,
        epoch=epoch,
        tau_sec=180.0,
        spot_price=81960.0,
        active_strike=82000.0,
        z_dist=-0.65,
        sigma_1m=0.0008,
    )
    probs = ProbEstimate(
        p_phys_up=0.42,
        p_cal_up=0.68,
        p_cal_down=0.32,
        confidence_band=(0.60, 0.76),
        model_version="test",
        ai_dir="UP",
        chart_dir="DOWN",
        counter_chart=True,
        mu_drift_z=0.12,
    )
    ps = PatternScanResult(
        ts_ms=now_ms,
        round_epoch=epoch,
        tau_sec=180.0,
        patterns=[
            DetectedPattern(
                id="INTRA_B3_VWAP_WICK_tau180",
                name_en="Intra-Round VWAP+Wick Counter-Trend (UP)",
                name_vi="Ngược xu thế @3:00",
                category="COUNTER_TREND",
                direction="UP",
                timeframe="1m",
                strength=0.72,
                holdout_ev_verified=True,
                r4_gated=False,
                auto_signal_eligible=True,
            )
        ],
        ai_intervention=AIIntervention(
            bias_dir="UP",
            confidence_delta=0.025,
            veto_reason_vi="Stale weak-chart veto if any",
        ),
        intra_eligible=True,
        is_valid=True,
    )
    ta_ct = TradingAgentsEvaluation(
        available=True,
        epoch=epoch,
        stage_key="@3:00|INTRA_CT",
        rating="Overweight",
        trader_action="Buy",
        direction="UP",
        bull_score=7.4,
        bear_score=3.8,
        bull_vs_bear_score=3.6,
        intervention_action="COUNTER_TREND",
        confidence_adj=0.035,
    )
    res = runner._evaluate_ai_window_lock(
        epoch=epoch,
        key="180",
        tau_sec=180.0,
        tau_hi=180.0,
        tau_lo=165.0,
        deadline_sec=167.0,
        conf_thresh=0.68,
        fv=fv,
        probs=probs,
        pattern_scan=ps,
        trading_agents=ta_ct,
    )
    assert res["should_lock"] is True
    assert res["mode"] == "AI_COUNTER_TREND"
    assert res["dir"] == "UP"


def test_pat_adj_up_negative_delta_with_down_bias_never_pushes_p_eff_up(tmp_path: Path) -> None:
    epoch = 1796501400
    now_ms = (epoch + 120) * 1000
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "pat_adj.db",
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(_build_bullish_snapshot(epoch, now_ms)),
        poly_feed=MockPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}")),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    fv = _make_fv(
        ts_ms=now_ms,
        epoch=epoch,
        tau_sec=180.0,
        spot_price=82020.0,
        active_strike=82000.0,
        z_dist=0.35,
        sigma_1m=0.0007,
    )
    p_cal_up = 0.60
    probs = ProbEstimate(
        p_phys_up=0.58,
        p_cal_up=p_cal_up,
        p_cal_down=0.40,
        confidence_band=(0.52, 0.68),
        model_version="test",
        ai_dir="UP",
        chart_dir="UP",
        counter_chart=False,
        mu_drift_z=0.05,
    )
    ps_neg = PatternScanResult(
        ts_ms=now_ms,
        round_epoch=epoch,
        tau_sec=180.0,
        ai_intervention=AIIntervention(
            bias_dir="DOWN",
            confidence_delta=-0.04,
            veto_reason_vi="Weak chart reversal warning",
        ),
        is_valid=True,
    )
    res = runner._evaluate_ai_window_lock(
        epoch=epoch,
        key="180",
        tau_sec=180.0,
        tau_hi=180.0,
        tau_lo=165.0,
        deadline_sec=167.0,
        conf_thresh=0.68,
        fv=fv,
        probs=probs,
        pattern_scan=ps_neg,
        trading_agents=None,
    )
    assert res["p_up"] <= p_cal_up


def test_intra_b3_requires_active_poly_ask_under_28c() -> None:
    epoch = 1796501700
    now_ms = (epoch + 120) * 1000
    engine = SignalEngine()
    fv = _make_fv(
        ts_ms=now_ms,
        epoch=epoch,
        tau_sec=180.0,
        spot_price=81900.0,
        active_strike=82000.0,
        z_dist=-1.2,
        sigma_1m=0.0008,
    )
    probs = ProbEstimate(
        p_phys_up=0.35,
        p_cal_up=0.45,
        p_cal_down=0.55,
        confidence_band=(0.38, 0.52),
        model_version="test",
        ai_dir="DOWN",
        chart_dir="DOWN",
        counter_chart=False,
        mu_drift_z=-0.1,
    )
    ps = PatternScanResult(
        ts_ms=now_ms,
        round_epoch=epoch,
        tau_sec=180.0,
        patterns=[
            DetectedPattern(
                id="INTRA_B3_VWAP_WICK_tau180",
                name_en="Intra-Round VWAP+Wick Counter-Trend (UP)",
                name_vi="Ngược xu thế @3:00",
                category="COUNTER_TREND",
                direction="UP",
                timeframe="1m",
                strength=0.72,
                holdout_ev_verified=True,
                r4_gated=False,
                auto_signal_eligible=True,
            )
        ],
        intra_eligible=True,
        is_valid=True,
    )
    poly_inactive = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        status="UNAVAILABLE",
        up_best_ask=None,
        down_best_ask=None,
    )
    prs = engine.build_post_round_signal(
        fv=fv,
        probs=probs,
        poly=poly_inactive,
        pattern_scan=ps,
        trading_agents=None,
        post_round_enabled=True,
        intra_counter_trend_enabled=True,
    )
    assert prs.rule_id == "INTRA_B3_VWAP_WICK_tau180"
    assert prs.action == "WAIT"
    assert any("chưa ACTIVE" in c for c in prs.counter_factors_vi)


@pytest.mark.asyncio
async def test_e2e_binance_feed_600_bars_to_live_runner_recompute_triggers_b3(tmp_path: Path) -> None:
    epoch = 1796502000
    now_ms = (epoch + 2) * 1000
    feed_cfg = FeedConfig()
    assert feed_cfg.kline_backfill_limit == 600
    feed = BinanceFeed(feed_cfg)

    start_ms = epoch * 1000
    t0 = start_ms - 600 * 60_000
    px = 82000.0
    for i in range(600):
        t_open = t0 + i * 60_000
        if i < 575:
            o = px
            c = px + 0.2
            h = max(o, c) + 6.0
            l = min(o, c) - 6.0
            vol = 10.0
            tb = 5.0
        elif i < 599:
            o = px
            c = px - 35.0
            h = o + 5.0
            l = c - 5.0
            vol = 18.0
            tb = 5.0
        else:
            o = px
            c = px + 12.0
            h = px + 18.0
            l = px - 65.0
            vol = 25.0
            tb = 16.0
        bar = KlineBar(
            open_time_ms=t_open,
            open=o,
            high=h,
            low=l,
            close=c,
            volume=vol,
            close_time_ms=t_open + 59_999,
            taker_buy_base_vol=tb,
            is_closed=True,
        )
        feed._upsert_kline(feed._klines_1m, bar, feed.config.kline_backfill_limit)
        px = c

    feed._spot_price = px
    feed._futures_mark = px + 6.0
    feed._binance_index = px + 2.0
    feed._spot_connected = True
    feed._futures_connected = True
    feed._last_spot_ms = now_ms
    feed._last_fut_ms = now_ms

    snap = feed.get_snapshot(now_ms=now_ms)
    assert len(snap.klines_1m) == 600

    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=px,
        up_best_bid=0.50,
        up_best_ask=0.52,
        down_best_bid=0.47,
        down_best_ask=0.49,
        status="ACTIVE",
        feed_age_ms=80,
    )
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "e2e_600.db",
        settlement_venue="POLYMARKET",
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=feed,
        poly_feed=MockPolyFeed(p_snap),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    await runner.start()
    try:
        payload = runner.get_latest_payload()
        assert payload is not None
        assert payload.pattern_scan is not None
        assert payload.pattern_scan.is_valid is True
        assert "B3_VWAP240_Z2.0_S2.0_REV" in {p.id for p in payload.pattern_scan.patterns}
        assert payload.post_round_signal is not None
        assert payload.post_round_signal.rule_id == "B3_VWAP240_Z2.0_S2.0_REV"
        assert payload.post_round_signal.action == "ENTER_UP"
    finally:
        await runner.stop()


# ---------------------------------------------------------------------------
# @4p–3p30s Early4m30ScanResult integration, R4 ENABLE_ONLY_ELIGIBLE & 5m entry audio alerts
# ---------------------------------------------------------------------------
from app.config import EARLY_4M30_ELIGIBLE_RULES, HoldoutGuardConfig  # noqa: E402
from app.quant.early_4m30 import Early4m30ScanResult, Early4m30Setup  # noqa: E402


def _early_scan(
    epoch: int,
    now_ms: int,
    *,
    tau_sec: float = 225.0,
    verdict: str = "CONFIRM",
    p_up: float = 0.74,
    setup_id: Optional[str] = "SNIPER_4M30_CONT_CLEAN_EDGE",
    setup_dir: str = "UP",
    family: str = "CONTINUATION",
    eligible: bool = False,
) -> Early4m30ScanResult:
    setups: list[Early4m30Setup] = []
    if setup_id is not None:
        setups.append(
            Early4m30Setup(
                setup_id=setup_id,
                name_en=f"{setup_id} ({setup_dir})",
                name_vi=f"{setup_id} ({setup_dir})",
                family=family,  # type: ignore[arg-type]
                direction=setup_dir,  # type: ignore[arg-type]
                triggered=True,
                structural_match=True,
                price_ok=True,
                model_prob=p_up if setup_dir == "UP" else 1.0 - p_up,
                p_max=0.66,
                poly_ask=0.60,
                effective_cost=0.622,
                expected_value=0.118,
                edge_vs_ask=0.118,
                holdout_ev_verified=eligible,
                r4_gated=not eligible,
                auto_signal_eligible=eligible,
                explanation_vi="fixture",
            )
        )
    should_lock = verdict == "CONFIRM"
    dir_ = "UP" if p_up >= 0.5 else "DOWN"
    return Early4m30ScanResult(
        ts_ms=now_ms,
        round_epoch=epoch,
        tau_sec=tau_sec,
        in_window=210.0 <= tau_sec <= 240.0,
        p_up_4m30=p_up,
        p_down_4m30=round(1.0 - p_up, 4),
        confidence_4m30=max(p_up, 1.0 - p_up),
        direction_4m30=dir_,  # type: ignore[arg-type]
        lock_verdict=verdict,  # type: ignore[arg-type]
        should_lock=should_lock,
        lock_direction=dir_ if should_lock else "NONE",  # type: ignore[arg-type]
        lock_reason_vi="fixture lock reason",
        veto_reasons_vi=[] if should_lock else ["Chop sát Strike (|z|=0.10σ < 0.25σ)."],
        setups=setups,
        best_setup=setups[0] if setups else None,
        p_max_4m30=0.66,
        poly_ask_4m30=0.60,
        poly_edge_4m30=0.118,
        is_valid=True,
    )


def test_holdout_guard_early_4m30_defaults_are_honestly_r4_gated() -> None:
    hg = HoldoutGuardConfig()
    assert hg.mode_a_enabled is False
    assert hg.mode_b_enabled is False
    assert hg.mode_c_enabled is False
    # Only Holdout-verified SNIPER_4M30_* rules may be auto-enabled
    assert all(r.startswith("SNIPER_4M30_") for r in hg.early_4m30_eligible_rules)
    assert list(hg.early_4m30_eligible_rules) == list(EARLY_4M30_ELIGIBLE_RULES)
    assert hg.summary["early_4m30"]["eligible_rules"] == list(EARLY_4M30_ELIGIBLE_RULES)
    if not EARLY_4M30_ELIGIBLE_RULES:
        assert hg.early_4m30_verdict != "ENABLE_ONLY_ELIGIBLE"


def test_signal_engine_early_4m30_enters_only_when_holdout_eligible() -> None:
    epoch = 1796502300
    now_ms = (epoch + 75) * 1000
    engine = SignalEngine()
    fv = _make_fv(
        ts_ms=now_ms, epoch=epoch, tau_sec=225.0, spot_price=82060.0,
        active_strike=82000.0, z_dist=0.9, sigma_1m=0.0008,
    )
    rule = "SNIPER_4M30_CONT_CLEAN_EDGE"

    gated = engine.build_early_4m30_signal(
        fv=fv, scan=_early_scan(epoch, now_ms, eligible=False), eligible_rules=[]
    )
    assert gated.action == "WAIT"
    assert gated.r4_gated is True and gated.auto_signal_eligible is False
    assert gated.setup_id == rule
    assert "R4 KHÓA" in gated.action_label_vi

    stats = {rule: {"holdout_wr": 0.71, "holdout_ci_low": 0.65, "holdout_ci_high": 0.76,
                    "holdout_ev_post_fee": 0.031, "holdout_sample_n": 240}}
    ok = engine.build_early_4m30_signal(
        fv=fv, scan=_early_scan(epoch, now_ms, eligible=True), eligible_rules=[rule], rule_stats=stats
    )
    assert ok.action == "ENTER_UP" and ok.direction == "UP"
    assert ok.r4_gated is False and ok.auto_signal_eligible is True
    assert ok.holdout_wr == 0.71 and ok.holdout_sample_n == 240
    assert "4P–3P30S" in ok.action_label_vi

    # Master switch OFF -> never enters even if rule listed
    off = engine.build_early_4m30_signal(
        fv=fv, scan=_early_scan(epoch, now_ms, eligible=True), early_enabled=False, eligible_rules=[rule]
    )
    assert off.action == "WAIT" and off.r4_gated is True

    # TradingAgents strong opposition -> VETO (WAIT)
    ta_bear = TradingAgentsEvaluation(
        available=True, epoch=epoch, stage_key="@4p-3p30", rating="Sell", trader_action="Sell",
        direction="DOWN", bull_score=2.0, bear_score=6.0, bull_vs_bear_score=-4.0,
        intervention_action="DELAY_VETO", confidence_adj=0.03,
    )
    vetoed = engine.build_early_4m30_signal(
        fv=fv, scan=_early_scan(epoch, now_ms, eligible=True), trading_agents=ta_bear, eligible_rules=[rule]
    )
    assert vetoed.action == "WAIT"
    assert "VETO" in vetoed.action_label_vi

    # Outside window -> WAIT
    out = engine.build_early_4m30_signal(
        fv=fv, scan=_early_scan(epoch, now_ms, tau_sec=170.0, eligible=True), eligible_rules=[rule]
    )
    assert out.action == "WAIT" and out.in_window is False


def test_ai_window_lock_240_fuses_early_4m30_confirm_and_delay_veto(tmp_path: Path) -> None:
    epoch = 1796502600
    now_ms = (epoch + 75) * 1000
    cfg = Settings(
        data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts", db_path=tmp_path / "data" / "e4.db"
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(_build_bullish_snapshot(epoch, now_ms)),
        poly_feed=MockPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}")),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    fv = _make_fv(
        ts_ms=now_ms, epoch=epoch, tau_sec=225.0, spot_price=82060.0,
        active_strike=82000.0, z_dist=0.9, sigma_1m=0.0008,
    )
    probs = ProbEstimate(
        p_phys_up=0.66, p_cal_up=0.70, p_cal_down=0.30, confidence_band=(0.62, 0.78),
        model_version="test", ai_dir="UP", chart_dir="UP", counter_chart=False, mu_drift_z=0.08,
    )
    ta_up = TradingAgentsEvaluation(
        available=True, epoch=epoch, stage_key="@4p-3p30", rating="Buy", trader_action="Buy",
        direction="UP", bull_score=7.0, bear_score=3.0, bull_vs_bear_score=4.0,
        intervention_action="CONFIRM", confidence_adj=0.03,
    )
    common = dict(epoch=epoch, key="240", tau_sec=225.0, tau_hi=240.0, tau_lo=210.0,
                  deadline_sec=212.5, conf_thresh=0.64, fv=fv, probs=probs, pattern_scan=None)

    res_ok = runner._evaluate_ai_window_lock(
        **common, trading_agents=ta_up, early_4m30=_early_scan(epoch, now_ms, verdict="CONFIRM", p_up=0.76)
    )
    assert res_ok["should_lock"] is True
    assert res_ok["mode"] == "AI_4M30_CONFIRMED"
    assert res_ok["dir"] == "UP"
    assert res_ok["high_conviction"] is True
    assert res_ok["early_verdict"] == "CONFIRM"

    runner._ai_window_state.clear()
    res_veto = runner._evaluate_ai_window_lock(
        **common, trading_agents=ta_up,
        early_4m30=_early_scan(epoch, now_ms, verdict="DELAY_VETO", p_up=0.72, setup_id=None),
    )
    assert res_veto["should_lock"] is False
    assert res_veto["mode"] == "AI_VETO_CHOP"
    assert "@4p–3p30s DELAY_VETO" in res_veto["hold_reason_vi"]

    # Deadline reached under DELAY_VETO -> forced lock flagged low-conviction (never greenwashed)
    runner._ai_window_state.clear()
    res_dl = runner._evaluate_ai_window_lock(
        **{**common, "tau_sec": 212.0}, trading_agents=ta_up,
        early_4m30=_early_scan(epoch, now_ms, tau_sec=212.0, verdict="DELAY_VETO", p_up=0.72, setup_id=None),
    )
    assert res_dl["should_lock"] is True
    assert res_dl["low_conviction"] is True


def test_entry_alerts_priority_4m30_dedup_and_monotonic_seq(tmp_path: Path) -> None:
    epoch = 1796502900
    now_ms = (epoch + 75) * 1000
    rule = "SNIPER_4M30_CONT_CLEAN_EDGE"
    cfg = Settings(
        data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts", db_path=tmp_path / "data" / "al.db",
        holdout_guard=HoldoutGuardConfig(early_4m30_eligible_rules=[rule], early_4m30_lock_alert_enabled=True),
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(_build_bullish_snapshot(epoch, now_ms)),
        poly_feed=MockPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}")),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    fv = _make_fv(
        ts_ms=now_ms, epoch=epoch, tau_sec=225.0, spot_price=82060.0,
        active_strike=82000.0, z_dist=0.9, sigma_1m=0.0008,
    )
    sig = runner.signal_engine.build_early_4m30_signal(
        fv=fv, scan=_early_scan(epoch, now_ms, eligible=True),
        eligible_rules=runner._effective_early_eligible_rules(),
    )
    assert sig.action == "ENTER_UP"
    st_mode = runner._build_mode_status("MODE_C_EARLY", fv, ProbEstimate(
        p_phys_up=0.6, p_cal_up=0.6, p_cal_down=0.4, confidence_band=(0.5, 0.7), model_version="t"),
        PolymarketSnapshot(epoch=epoch, slug="x"), False, mode_enabled=False)
    runner._ai_lock_meta[(epoch, "240")] = {"mode": "AI_4M30_CONFIRMED", "high_conviction": True, "conf": 0.75}
    pred = {"pred_dir_240": "UP", "p_up_240": 0.75}

    def _collect() -> list:
        cands = runner._collect_entry_alert_candidates(
            epoch=epoch, tau_sec=225.0, early_signal=sig, post_round_signal=None,
            mode_a_status=st_mode, mode_b_status=st_mode, mode_c_status=st_mode,
            trading_agents=None, current_pred=pred,
        )
        return runner._emit_alerts(epoch, now_ms, cands)

    first = _collect()
    keys = [a.alert_key for a in first]
    assert keys[0] == f"EARLY_4M30_SNIPER:{rule}"
    assert "EARLY_4M30_LOCK" in keys
    assert all(a.alert_tier == "PRIORITY_4M30" for a in first)
    assert first[0].voice_vi.startswith("Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào Tăng")
    assert [a.alert_seq for a in first] == sorted(a.alert_seq for a in first)
    assert _collect() == []  # 1Hz re-tick: deduplicated per (epoch, alert_key)

    # Lock alert is R4-gated off by default config -> never emitted
    runner2 = LiveRunner(
        settings=Settings(
            data_dir=tmp_path / "d2", artifacts_dir=tmp_path / "a2", db_path=tmp_path / "d2" / "x.db"
        ),
        binance_feed=MockBinanceFeed(_build_bullish_snapshot(epoch, now_ms)),
        poly_feed=MockPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}")),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    runner2._ai_lock_meta[(epoch, "240")] = {"mode": "AI_4M30_CONFIRMED", "high_conviction": True, "conf": 0.75}
    sig_gated = runner2.signal_engine.build_early_4m30_signal(
        fv=fv, scan=_early_scan(epoch, now_ms, eligible=False),
        eligible_rules=runner2._effective_early_eligible_rules(),
    )
    c2 = runner2._collect_entry_alert_candidates(
        epoch=epoch, tau_sec=225.0, early_signal=sig_gated, post_round_signal=None,
        mode_a_status=st_mode, mode_b_status=st_mode, mode_c_status=st_mode,
        trading_agents=None, current_pred=pred,
    )
    if not EARLY_4M30_ELIGIBLE_RULES:
        assert c2 == []


def test_forward_db_epoch_1796616000_stays_primary_incorrect() -> None:
    import sqlite3

    from app.config import BASE_DIR
    from app.storage.db import _enrich_prediction_row

    db_path = BASE_DIR / "data" / "btc_sniper.db"
    if not db_path.exists():
        pytest.skip("live forward DB not present")
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM round_predictions WHERE epoch = 1796616000").fetchone()
    finally:
        con.close()
    if row is None:
        pytest.skip("epoch 1796616000 not in forward DB")
    assert _enrich_prediction_row(dict(row))["primary_correct"] == 0


def test_ai_window_lock_240_honors_high_conf_delay_veto_and_chainlink_basis_divergence(tmp_path: Path) -> None:
    from app.quant.early_4m30 import Early4m30Diagnostics

    epoch = 1796503200
    now_ms = (epoch + 75) * 1000
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "basis_veto.db",
        settlement_venue="POLYMARKET",
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(_build_bullish_snapshot(epoch, now_ms)),
        poly_feed=MockPolyFeed(PolymarketSnapshot(epoch=epoch, slug=f"btc-updown-5m-{epoch}")),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    fv = _make_fv(
        ts_ms=now_ms,
        epoch=epoch,
        tau_sec=225.0,
        spot_price=85065.0,
        active_strike=85000.0,
        z_dist=1.8,
        sigma_1m=0.0006,
    )
    probs = ProbEstimate(
        p_phys_up=0.92,
        p_cal_up=0.90,
        p_cal_down=0.10,
        confidence_band=(0.85, 0.95),
        model_version="test",
        ai_dir="UP",
        chart_dir="UP",
        counter_chart=False,
        mu_drift_z=0.12,
    )
    common = dict(
        epoch=epoch,
        key="240",
        tau_sec=225.0,
        tau_hi=240.0,
        tau_lo=210.0,
        deadline_sec=212.5,
        conf_thresh=0.64,
        fv=fv,
        probs=probs,
        pattern_scan=None,
    )

    # 1) High-conf (0.9435 >= 0.75) MUST still honor TradingAgents DELAY_VETO (no conf_thresh+0.10 bypass)
    ta_veto = TradingAgentsEvaluation(
        available=True,
        epoch=epoch,
        stage_key="@4p-3p30",
        rating="Hold",
        trader_action="Hold",
        direction="NONE",
        intervention_action="DELAY_VETO",
        confidence_adj=-0.045,
    )
    clean_hi = _early_scan(epoch, now_ms, verdict="CONFIRM", p_up=0.9435, setup_id=None)
    r_ta = runner._evaluate_ai_window_lock(**common, trading_agents=ta_veto, early_4m30=clean_hi)
    assert r_ta["should_lock"] is False
    assert r_ta["mode"] == "AI_VETO_CHOP"
    assert r_ta["intervention_action"] == "DELAY_VETO"

    # 2) Tick 1 (trading_agents=None) with STRIKE_BASIS_GAP_HIGH ($75 > $50) & Spot < Chainlink priceToBeat
    runner._ai_window_state.clear()
    basis_scan = clean_hi.model_copy(
        update={
            "diagnostics": Early4m30Diagnostics(
                first_bar_closed=True,
                strike_gap_usd=75.0,
                failure_flags=["STRIKE_BASIS_GAP_HIGH"],
            )
        }
    )
    poly_div = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=85075.0,
        status="ACTIVE",
    )
    r_basis = runner._evaluate_ai_window_lock(
        **common, trading_agents=None, early_4m30=basis_scan, poly=poly_div
    )
    assert r_basis["should_lock"] is False
    assert r_basis["mode"] == "AI_VETO_CHOP"
    assert r_basis["early_verdict"] == "DELAY_VETO"
    assert r_basis["intervention_action"] == "DELAY_VETO"
    assert "Chainlink" in r_basis["hold_reason_vi"]

    # 3) Opposite-side Chainlink priceToBeat even with moderate gap ($20 > $15, no STRIKE_BASIS_GAP_HIGH flag)
    runner._ai_window_state.clear()
    fv_mod = _make_fv(
        ts_ms=now_ms,
        epoch=epoch,
        tau_sec=225.0,
        spot_price=85010.0,
        active_strike=85000.0,
        z_dist=0.9,
        sigma_1m=0.0006,
    )
    poly_mod = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=85020.0,
        status="ACTIVE",
    )
    r_opp = runner._evaluate_ai_window_lock(
        **{**common, "fv": fv_mod}, trading_agents=None, early_4m30=clean_hi, poly=poly_mod
    )
    assert r_opp["should_lock"] is False
    assert r_opp["mode"] == "AI_VETO_CHOP"
    assert r_opp["early_verdict"] == "DELAY_VETO"

    # 4) At deadline under basis divergence -> low_conviction=True, high_conviction=False
    runner._ai_window_state.clear()
    r_dl = runner._evaluate_ai_window_lock(
        **{**common, "tau_sec": 212.0},
        trading_agents=None,
        early_4m30=basis_scan.model_copy(update={"tau_sec": 212.0}),
        poly=poly_div,
    )
    assert r_dl["should_lock"] is True
    assert r_dl["low_conviction"] is True
    assert r_dl["high_conviction"] is False
