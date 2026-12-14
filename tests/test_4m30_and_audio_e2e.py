from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient
import pytest

from app.config import (
    BASE_DIR,
    EARLY_4M30_ELIGIBLE_RULES,
    EARLY_4M30_HOLDOUT_SUMMARY,
    HoldoutGuardConfig,
    Settings,
)
from app.engine.live_runner import LiveRunner
from app.main import create_app
from app.models import BinanceSnapshot, KlineBar, PolymarketSnapshot
from app.quant.early_4m30 import Early4m30Diagnostics, Early4m30ScanResult, Early4m30Setup
from app.storage.db import DatabaseRepository
from tests.test_api import MockBinanceFeed, MockPolyFeed
from tests.test_live_runner_ai_intervention import _build_post_round_b3_snapshot


def _build_4m30_snapshot(
    epoch: int,
    now_ms: int,
    *,
    strike: float = 85000.0,
    first_min_close: float = 85065.0,
    spot_price: float = 85068.0,
    opp_wick: float = 2.0,
) -> BinanceSnapshot:
    """Build causal 1m/5m/15m + futures/index bars with 1st minute closed inside @4p–3p30s."""
    start_ms = epoch * 1000
    bars_1m: list[KlineBar] = []
    fut_1m: list[KlineBar] = []
    idx_1m: list[KlineBar] = []

    px = strike - 120.0
    t0 = start_ms - 120 * 60_000
    for i in range(120):
        t_open = t0 + i * 60_000
        step = 1.0 if i % 2 == 0 else 0.99
        o = px
        c = o + step
        if i == 119:
            c = strike
        h = max(o, c) + 8.0
        l = min(o, c) - 8.0
        vol = 35.0
        tb = 20.0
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
        bars_1m.append(bar)
        fut_1m.append(
            bar.model_copy(
                update={
                    "open": o + 4.0,
                    "high": h + 4.0,
                    "low": l + 4.0,
                    "close": c + 4.0,
                    "taker_buy_base_vol": 21.0,
                }
            )
        )
        idx_1m.append(
            bar.model_copy(
                update={
                    "open": o + 1.0,
                    "high": h + 1.0,
                    "low": l + 1.0,
                    "close": c + 1.0,
                }
            )
        )
        px = c

    # Closed 1st minute of the 5m round: [epoch, epoch + 60s)
    c1_open = strike
    c1_close = first_min_close
    c1_high = max(c1_open, c1_close) + opp_wick
    c1_low = min(c1_open, c1_close) - 2.0
    bar_m1 = KlineBar(
        open_time_ms=start_ms,
        open=c1_open,
        high=c1_high,
        low=c1_low,
        close=c1_close,
        volume=65.0,
        close_time_ms=start_ms + 59_999,
        taker_buy_base_vol=50.0,
        is_closed=True,
    )
    bars_1m.append(bar_m1)
    fut_1m.append(
        bar_m1.model_copy(
            update={
                "open": c1_open + 4.0,
                "high": c1_high + 5.0,
                "low": c1_low + 4.0,
                "close": c1_close + 5.0,
                "taker_buy_base_vol": 52.0,
            }
        )
    )
    idx_1m.append(
        bar_m1.model_copy(
            update={
                "open": c1_open + 1.0,
                "high": c1_high + 1.0,
                "low": c1_low + 1.0,
                "close": c1_close + 1.0,
            }
        )
    )

    # Current open 2nd minute bar [epoch + 60s, epoch + 120s)
    bar_m2 = KlineBar(
        open_time_ms=start_ms + 60_000,
        open=c1_close,
        high=max(c1_close, spot_price) + 2.0,
        low=min(c1_close, spot_price) - 2.0,
        close=spot_price,
        volume=20.0,
        close_time_ms=start_ms + 119_999,
        taker_buy_base_vol=15.0,
        is_closed=False,
    )
    bars_1m.append(bar_m2)
    fut_1m.append(bar_m2.model_copy(update={"close": spot_price + 5.0}))
    idx_1m.append(bar_m2.model_copy(update={"close": spot_price + 1.0}))

    bars_5m: list[KlineBar] = []
    for j in range(0, 120, 5):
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

    bars_15m: list[KlineBar] = []
    for k in range(0, len(bars_5m), 3):
        grp = bars_5m[k : k + 3]
        if not grp:
            continue
        bars_15m.append(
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
        spot_price=spot_price,
        futures_mark=spot_price + 5.0,
        binance_index=spot_price + 1.0,
        funding_rate=0.0001,
        basis_bps=0.6,
        lead_lag_10s=0.0002,
        cvd_15s=28.0,
        cvd_60s=62.0,
        spot_obi5=0.42,
        fut_obi5=0.48,
        klines_1m=bars_1m,
        fut_klines_1m=fut_1m,
        index_klines_1m=idx_1m,
        klines_5m=bars_5m,
        klines_15m=bars_15m,
        feed_age_ms=55,
        spot_connected=True,
        futures_connected=True,
    )


def test_early_4m30_sha256_freeze_holdout_config_and_runbook_parity() -> None:
    module_path = BASE_DIR / "app" / "quant" / "early_4m30.py"
    freeze_path = BASE_DIR / "artifacts" / "early_4m30_freeze.json"
    quant_json_path = BASE_DIR / "artifacts" / "expert_verification_4m30_quant.json"
    quant_md_path = BASE_DIR / "artifacts" / "expert_verification_4m30_quant.md"
    risk_md_path = BASE_DIR / "artifacts" / "expert_verification_4m30_risk.md"
    runbook_path = BASE_DIR / "RUNBOOK.md"

    for path in (module_path, freeze_path, quant_json_path, quant_md_path, risk_md_path, runbook_path):
        assert path.exists(), f"Missing required file: {path}"

    live_sha = hashlib.sha256(module_path.read_bytes()).hexdigest()
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    quant = json.loads(quant_json_path.read_text(encoding="utf-8"))

    # Frozen module integrity across freeze json, blind holdout json, and app/config.py
    assert freeze["early_4m30_py_sha256"] == live_sha
    assert quant["integrity"]["early_4m30_sha256_actual"] == live_sha
    assert quant["integrity"]["early_4m30_sha256_frozen"] == live_sha
    assert quant["integrity"]["sha256_match"] is True
    assert quant["integrity"]["zero_holdout_leak"] is True
    assert quant["causality_probe"]["causal"] is True
    assert quant["causality_probe"]["mismatches_with_future_bars_appended"] == 0
    assert EARLY_4M30_HOLDOUT_SUMMARY["sha256"] == live_sha

    # Honest R4 guardrail parity with Expert 1 blind Holdout verdict
    r4_eligible = quant["r4"]["eligible_setup_ids"]
    assert list(EARLY_4M30_ELIGIBLE_RULES) == r4_eligible == []
    hg = HoldoutGuardConfig()
    assert hg.mode_a_enabled is False
    assert hg.mode_b_enabled is False
    assert hg.mode_c_enabled is False
    assert hg.post_round_enabled is True
    assert hg.intra_counter_trend_enabled is True
    assert hg.early_4m30_enabled is True
    assert hg.early_4m30_verdict == "R4_GATED"
    assert hg.early_4m30_eligible_rules == []
    assert hg.early_4m30_lock_alert_enabled is False

    # RUNBOOK.md documents @4p-3p30, 5m audio alerts, /api/alerts/test, ui_version 20261207f, and frozen SHAs
    runbook_txt = runbook_path.read_text(encoding="utf-8")
    for token in (
        live_sha,
        "20261207f",
        "POST /api/alerts/test",
        "GET /api/alerts/recent",
        "research\\optimize_4m_3m30.py",
        "research\\verify_4m30_holdout.py",
        "artifacts/early_4m30_freeze.json",
        "artifacts/expert_verification_4m30_quant.md",
        "artifacts/expert_verification_4m30_risk.md",
        "artifacts/expert_verification_live_e2e.md",
        "Test kèo 4p30",
    ):
        assert token in runbook_txt, f"Expected '{token}' in RUNBOOK.md"


def test_e2e_4m30_integration_and_trading_agents_intervention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in (
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TRADINGAGENTS_LLM_BACKEND_URL",
    ):
        monkeypatch.delenv(k, raising=False)

    epoch = 1796510400
    now_ms = (epoch + 75) * 1000  # tau = 225s inside @4p–3p30s (210..240s)
    b_snap = _build_4m30_snapshot(
        epoch, now_ms, strike=85000.0, first_min_close=85065.0, spot_price=85068.0
    )
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=85002.0,
        up_best_bid=0.60,
        up_best_ask=0.62,
        down_best_bid=0.36,
        down_best_ask=0.38,
        up_mid=0.61,
        down_mid=0.37,
        feed_age_ms=70,
        status="ACTIVE",
    )

    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "e2e_4m30.db",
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

        e4 = st["early_4m30"]
        assert e4 is not None
        assert e4["is_valid"] is True
        assert e4["in_window"] is True
        assert e4["model_version"] == "early-4m30-l2-v1"
        assert 0.0 < e4["p_up_4m30"] < 1.0
        assert e4["lock_verdict"] == "CONFIRM"
        assert e4["should_lock"] is True
        assert e4["lock_direction"] == "UP"

        e4_sig = st["early_4m30_signal"]
        assert e4_sig is not None
        assert e4_sig["in_window"] is True
        # Holdout verdict is R4_GATED -> never auto-enters under default config
        assert e4_sig["action"] == "WAIT"
        assert e4_sig["r4_gated"] is True
        assert e4_sig["auto_signal_eligible"] is False

        # Trigger live TradingAgents 16-node council evaluation at @4p–3p30s
        r_eval = client.post("/api/trading-agents/evaluate")
        assert r_eval.status_code == 200
        ta = r_eval.json()
        assert ta["available"] is True
        assert ta["ticker"] == "BTC-USD"
        assert ta["engine_mode"] == "QUANT_MICROSTRUCTURE"
        assert ta["stage_key"].startswith("@4p-3p30")
        assert ta["direction"] == "UP"
        assert ta["intervention_action"] == "CONFIRM"
        assert ta["council_4m30"] is not None
        assert ta["council_4m30"]["verdict_class"] == "CONTINUATION"
        assert ta["portfolio_decision_vi"]
        assert ta["explanation_vi"]

        # Re-fetch state -> trading_agents is cached and populated
        st2 = client.get("/api/state").json()
        assert st2["trading_agents"]["stage_key"] == ta["stage_key"]
        assert st2["trading_agents"]["council_4m30"]["verdict_class"] == "CONTINUATION"
        # Default R4-gated @4p-3p30 emits 0 automatic audio alerts
        assert st2["alert_events"] == []

    # Now test Chainlink vs Binance Spot priceToBeat divergence ($75 gap, Spot < priceToBeat) -> DELAY_VETO
    b_div = _build_4m30_snapshot(
        epoch, now_ms, strike=85000.0, first_min_close=85065.0, spot_price=85065.0
    )
    p_div = p_snap.model_copy(update={"gamma_price_to_beat": 85075.0})
    cfg_div = Settings(
        data_dir=tmp_path / "data_div",
        artifacts_dir=tmp_path / "artifacts_div",
        db_path=tmp_path / "data_div" / "e2e_4m30_div.db",
    )
    runner_div = LiveRunner(
        settings=cfg_div,
        binance_feed=MockBinanceFeed(b_div),
        poly_feed=MockPolyFeed(p_div),
        db=DatabaseRepository(cfg_div.db_path),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    app_div = create_app(runner=runner_div, settings=cfg_div, enable_live_feeds=False)
    with TestClient(app_div) as client:
        ta_div = client.post("/api/trading-agents/evaluate").json()
        assert ta_div["stage_key"].startswith("@4p-3p30")
        assert ta_div["intervention_action"] == "DELAY_VETO"
        assert ta_div["direction"] == "NONE"
        assert ta_div["trader_action"] == "Hold"
        assert abs(float(ta_div["bull_vs_bear_score"])) < 2.2
        st_div = client.get("/api/state").json()
        # LiveRunner lock controller must hold (AI_VETO_CHOP), never lock UP against Chainlink PTB
        live_info = st_div["forward_summary"]["live"]
        assert live_info["ai_lock_status"] == "HOLDING"
        assert live_info["captured_240"] is False


@pytest.mark.asyncio
async def test_e2e_alert_event_emission_and_deduplication_across_1hz_ticks(
    tmp_path: Path,
) -> None:
    # 1) Priority @4p–3p30s sniper setup when explicitly Holdout-eligible -> emits ONCE and deduplicates on 1Hz ticks
    epoch = 1796511000
    clock = {"ms": (epoch + 75) * 1000}
    rule_id = "SNIPER_4M30_CONT_CLEAN_EDGE"
    b_snap = _build_4m30_snapshot(
        epoch, clock["ms"], strike=85000.0, first_min_close=85065.0, spot_price=85068.0
    )
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=85002.0,
        up_best_bid=0.58,
        up_best_ask=0.60,
        down_best_bid=0.38,
        down_best_ask=0.40,
        up_mid=0.59,
        down_mid=0.39,
        feed_age_ms=60,
        status="ACTIVE",
    )

    def _eligible_scan(*_args, **_kwargs) -> Early4m30ScanResult:
        setup = Early4m30Setup(
            setup_id=rule_id,
            name_en="Clean Continuation @4p-3p30s",
            name_vi="Thuận xu thế sạch @4p–3p30s",
            family="CONTINUATION",
            direction="UP",
            structural_match=True,
            price_ok=True,
            triggered=True,
            holdout_ev_verified=True,
            auto_signal_eligible=True,
            r4_gated=False,
            model_prob=0.78,
            poly_ask=0.60,
            p_max=0.68,
            expected_value=0.15,
            edge_vs_ask=0.15,
            explanation_vi="Fixture eligible continuation setup",
        )
        return Early4m30ScanResult(
            round_epoch=epoch,
            ts_ms=clock["ms"],
            tau_sec=225.0,
            in_window=True,
            p_up_4m30=0.78,
            p_down_4m30=0.22,
            confidence_4m30=0.78,
            direction_4m30="UP",
            lock_verdict="CONFIRM",
            should_lock=True,
            lock_direction="UP",
            lock_reason_vi="Fixture CONFIRM",
            setups=[setup],
            best_setup=setup,
            recommended_action="ENTER_UP",
            recommended_direction="UP",
            p_max_4m30=0.68,
            poly_ask_4m30=0.60,
            poly_edge_4m30=0.15,
            diagnostics=Early4m30Diagnostics(first_bar_closed=True, strike_gap_usd=2.0),
            is_valid=True,
        )

    cfg = Settings(
        data_dir=tmp_path / "data1",
        artifacts_dir=tmp_path / "art1",
        db_path=tmp_path / "data1" / "alerts_4m30.db",
        holdout_guard=HoldoutGuardConfig(early_4m30_eligible_rules=[rule_id]),
    )
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_snap),
        poly_feed=MockPolyFeed(p_snap),
        db=DatabaseRepository(cfg.db_path),
        enable_live_feeds=False,
        now_fn=lambda: clock["ms"],
    )
    runner._compute_early_4m30 = _eligible_scan  # type: ignore[method-assign]
    await runner.start()
    try:
        p1 = runner.get_latest_payload()
        assert p1 is not None
        assert len(p1.alert_events) == 1
        ev1 = p1.alert_events[0]
        assert p1.alert_event is not None and p1.alert_event.id == ev1.id
        assert ev1.alert_tier == "PRIORITY_4M30"
        assert ev1.alert_key == f"EARLY_4M30_SNIPER:{rule_id}"
        assert ev1.direction == "UP"
        assert ev1.alert_seq == 1
        assert ev1.voice_vi.startswith("Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào Tăng")

        # Subsequent 1Hz ticks in the same epoch -> strictly deduplicated per (epoch, alert_key)
        clock["ms"] += 1000
        p2 = await runner.recompute_now(broadcast=False)
        clock["ms"] += 1000
        p3 = await runner.recompute_now(broadcast=False)
        assert p2.alert_events == [] and p2.alert_event is None
        assert p3.alert_events == [] and p3.alert_event is None
        assert p3.alert_seq == 1
        assert len([a for a in p3.recent_alerts if a.alert_key == ev1.alert_key]) == 1
    finally:
        await runner.stop()

    # 2) @5:00 post-round verified kèo (B3_VWAP240_Z2.0_S2.0_REV) -> emits once & deduplicates
    ep500 = 1796511300
    clk500 = {"ms": (ep500 + 2) * 1000}
    b500 = _build_post_round_b3_snapshot(ep500, clk500["ms"])
    p500 = PolymarketSnapshot(
        epoch=ep500,
        slug=f"btc-updown-5m-{ep500}",
        gamma_price_to_beat=b500.spot_price,
        up_best_bid=0.50,
        up_best_ask=0.52,
        down_best_bid=0.47,
        down_best_ask=0.49,
        status="ACTIVE",
        feed_age_ms=60,
    )
    cfg500 = Settings(
        data_dir=tmp_path / "data500",
        artifacts_dir=tmp_path / "art500",
        db_path=tmp_path / "data500" / "alerts_500.db",
        settlement_venue="POLYMARKET",
    )
    r500 = LiveRunner(
        settings=cfg500,
        binance_feed=MockBinanceFeed(b500),
        poly_feed=MockPolyFeed(p500),
        db=DatabaseRepository(cfg500.db_path),
        enable_live_feeds=False,
        now_fn=lambda: clk500["ms"],
    )
    await r500.start()
    try:
        s1 = r500.get_latest_payload()
        assert s1 is not None
        assert any(a.alert_tier == "POST_ROUND_5M00" for a in s1.alert_events)
        seq_after_first = s1.alert_seq
        clk500["ms"] += 1000
        s2 = await r500.recompute_now(broadcast=False)
        assert s2.alert_events == []
        assert s2.alert_seq == seq_after_first
    finally:
        await r500.stop()

    # 3) @3:00 verified counter-trend kèo (INTRA_B3_VWAP_WICK_tau180) -> emits COUNTER_TREND_3M00 once & deduplicates
    ep180 = 1796511600
    clk180 = {"ms": (ep180 + 120) * 1000}
    b_base = _build_post_round_b3_snapshot(ep180, clk180["ms"])
    strike180 = b_base.spot_price
    k1 = list(b_base.klines_1m)
    k1.append(
        KlineBar(
            open_time_ms=ep180 * 1000,
            open=strike180,
            high=strike180 + 2.0,
            low=strike180 - 70.0,
            close=strike180 - 65.0,
            volume=22.0,
            close_time_ms=ep180 * 1000 + 59_999,
            taker_buy_base_vol=6.0,
            is_closed=True,
        )
    )
    k1.append(
        KlineBar(
            open_time_ms=ep180 * 1000 + 60_000,
            open=strike180 - 65.0,
            high=strike180 - 60.0,
            low=strike180 - 135.0,
            close=strike180 - 72.0,
            volume=30.0,
            close_time_ms=ep180 * 1000 + 119_999,
            taker_buy_base_vol=14.0,
            is_closed=True,
        )
    )
    b180 = b_base.model_copy(
        update={
            "spot_price": strike180 - 72.0,
            "binance_index": strike180 - 70.0,
            "futures_mark": strike180 - 65.0,
            "klines_1m": k1,
            "cvd_15s": 12.0,
            "cvd_60s": 8.0,
            "spot_obi5": 0.4,
            "fut_obi5": 0.5,
        }
    )
    p180 = PolymarketSnapshot(
        epoch=ep180,
        slug=f"btc-updown-5m-{ep180}",
        gamma_price_to_beat=strike180,
        up_best_bid=0.14,
        up_best_ask=0.16,
        down_best_bid=0.82,
        down_best_ask=0.84,
        status="ACTIVE",
        feed_age_ms=60,
    )
    cfg180 = Settings(
        data_dir=tmp_path / "data180",
        artifacts_dir=tmp_path / "art180",
        db_path=tmp_path / "data180" / "alerts_180.db",
    )
    r180 = LiveRunner(
        settings=cfg180,
        binance_feed=MockBinanceFeed(b180),
        poly_feed=MockPolyFeed(p180),
        db=DatabaseRepository(cfg180.db_path),
        enable_live_feeds=False,
        now_fn=lambda: clk180["ms"],
    )
    await r180.start()
    try:
        t1 = r180.get_latest_payload()
        assert t1 is not None
        assert any(a.alert_tier == "COUNTER_TREND_3M00" for a in t1.alert_events)
        seq_180 = t1.alert_seq
        clk180["ms"] += 1000
        t2 = await r180.recompute_now(broadcast=False)
        assert t2.alert_events == []
        assert t2.alert_seq == seq_180
    finally:
        await r180.stop()


def test_e2e_alerts_test_endpoint_ws_broadcast_and_ui_audio_dom_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in (
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TRADINGAGENTS_LLM_BACKEND_URL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SNIPER_DB_PATH", str(tmp_path / "alerts_ui_e2e.db"))
    monkeypatch.setenv("SNIPER_ENABLE_LIVE_FEEDS", "0")

    app = create_app(enable_live_feeds=False)
    with TestClient(app) as client:
        # 1) HTML & static JS/CSS cache-busters (?v=20261207f) + required DOM IDs
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "styles.css?v=20261207f" in r_idx.text
        assert "app.js?v=20261207f" in r_idx.text
        for dom_id in (
            'id="btn-audio-unlock"',
            'id="btn-audio-mute"',
            'id="btn-audio-test"',
            'id="entry-alert-banner"',
            'id="early-4m30-card"',
            'id="early-4m30-action-badge"',
            'id="early-4m30-r4-badge"',
            'id="early-4m30-lock-badge"',
            'id="early-4m30-audio-chip"',
            'id="early-4m30-prob"',
            'id="early-4m30-ta"',
            'id="early-4m30-pmax"',
            'id="early-4m30-holdout"',
            'id="trading-agents-panel"',
            'id="strip-12"',
            'id="btn-toggle-today-rounds"',
            'id="today-rounds-drawer"',
        ):
            assert dom_id in r_idx.text, f"Missing DOM id {dom_id} in web/index.html"

        r_js = client.get("/static/app.js?v=20261207f")
        assert r_js.status_code == 200
        for js_tok in (
            "btc5m_audio_prefs_v1",
            "ensureAudioContext",
            "playChime",
            "speakVietnamese",
            "seenAlertKeys",
            "renderEarly4m30",
            "/api/alerts/test",
            "escapeHtml",
        ):
            assert js_tok in r_js.text, f"Missing '{js_tok}' in web/app.js"

        # 2) /api/state + POST /api/alerts/test + /ws/live broadcast + zero risk/signal side effects
        st0 = client.get("/api/state").json()
        assert st0["ui_version"] == "20261207f"
        assert "early_4m30" in st0
        assert "trading_agents" in st0
        bankroll_before = st0["risk_state"]["bankroll_usdt"]
        signals_before = client.get("/api/history").json()["session_stats"]["total_signals"]

        with client.websocket_connect("/ws/live") as ws:
            ws_init = ws.receive_json()
            assert ws_init["ui_version"] == "20261207f"

            r_up = client.post("/api/alerts/test", json={"direction": "UP"})
            assert r_up.status_code == 200
            a_up = r_up.json()
            assert a_up["alert_tier"] == "TEST"
            assert a_up["is_test"] is True
            assert a_up["direction"] == "UP"
            assert a_up["window_label"] == "@4p–3p30s"
            assert a_up["voice_vi"].startswith("Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào Tăng")

            # Verify live WebSocket receives the test alert broadcast
            ws_alert: Optional[dict] = None
            for _ in range(5):
                msg = ws.receive_json()
                ev = msg.get("alert_event")
                if ev and ev.get("alert_key") == a_up["alert_key"]:
                    ws_alert = ev
                    break
            assert ws_alert is not None
            assert ws_alert["alert_seq"] == a_up["alert_seq"]

            r_dn = client.post("/api/alerts/test", json={"direction": "DOWN"})
            assert r_dn.status_code == 200
            a_dn = r_dn.json()
            assert a_dn["alert_seq"] == a_up["alert_seq"] + 1
            assert a_dn["alert_key"] != a_up["alert_key"]
            assert a_dn["voice_vi"].startswith("Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào Giảm")

        rec = client.get("/api/alerts/recent?limit=10").json()
        assert rec["alert_seq"] == a_dn["alert_seq"]
        assert [x["alert_key"] for x in rec["alerts"][-2:]] == [a_up["alert_key"], a_dn["alert_key"]]

        # Zero DB signal or bankroll side effects
        st1 = client.get("/api/state").json()
        assert st1["risk_state"]["bankroll_usdt"] == bankroll_before
        assert client.get("/api/history").json()["session_stats"]["total_signals"] == signals_before

        # Full-day rounds drawer limit=320 endpoint works
        fwd = client.get("/api/forward/summary?limit=320").json()
        for k in ("accuracy_240", "accuracy_180", "accuracy_60", "accuracy_primary", "rounds"):
            assert k in fwd
