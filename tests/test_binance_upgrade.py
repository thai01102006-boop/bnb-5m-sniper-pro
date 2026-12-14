from __future__ import annotations

import asyncio
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.agents.macro_regime_guard import MacroRegimeGuard
from app.config import Settings
from app.engine.live_runner import LiveRunner
from app.engine.round_sync import RoundSynchronizer
from app.main import create_app
from app.models import BinanceSnapshot, KlineBar, PolymarketSnapshot
from app.quant.binance_patterns import (
    BINANCE_HOLDOUT_A_AUDIT_STATS,
    R4_BINANCE_ELIGIBLE_RULE_STATS,
    detect_binance_post_round_and_counter_patterns,
    evaluate_pre_open_5m_preview,
)
from app.quant.early_4m30 import empirical_bayes_conservative_prob
from app.quant.features import FeatureExtractor, classify_market_regime
from app.quant.risk import RiskManager
from app.quant.signals import (
    implied_prob_to_net_payout_ratio,
    implied_prob_to_payout_multiplier,
    net_payout_ratio_to_implied_prob,
)
from app.storage.db import DatabaseRepository


def _make_klines(n: int = 280, start_ms: int = 1_700_000_100_000, drift: float = 1.5) -> list[KlineBar]:
    bars: list[KlineBar] = []
    px = 90000.0
    for i in range(n):
        t0 = start_ms + i * 60_000
        o = px
        c = px + drift + (0.6 if i % 2 == 0 else -0.4)
        bars.append(
            KlineBar(
                open_time_ms=t0,
                close_time_ms=t0 + 59_999,
                open=o,
                high=max(o, c) + 8.0,
                low=min(o, c) - 8.0,
                close=c,
                volume=12.0 + (i % 5),
                taker_buy_base_vol=7.5,
                is_closed=True,
            )
        )
        px = c
    return bars


class _StubBinanceFeed:
    def __init__(self, snap: BinanceSnapshot) -> None:
        self._snap = snap

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(self, now_ms: int | None = None) -> BinanceSnapshot:
        return self._snap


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
        return self._snap.model_copy(update={"epoch": epoch, "slug": f"btc-updown-5m-{epoch}"})


def test_binance_first_strike_and_dual_venue_settlement() -> None:
    epoch = 1_700_000_100
    epoch_ms = epoch * 1000

    # BINANCE_OPEN prioritized over LIVE_SPOT and POLYMARKET; MANUAL highest
    rs = RoundSynchronizer(settlement_venue="BINANCE_SPOT")
    st0 = rs._get_or_init_round(epoch).model_copy(
        update={
            "binance_open_strike": 90100.0,
            "polymarket_strike": 90080.0,
        }
    )
    st1 = rs._recompute_active_strike(st0, live_price=90105.0)
    assert st1.strike_source == "BINANCE_OPEN"
    assert st1.active_strike == pytest.approx(90100.0)
    assert st1.polymarket_strike == pytest.approx(90080.0)
    rs._rounds[epoch] = st1

    st_manual = asyncio.run(rs.set_manual_strike(epoch=epoch, price=90120.0, now_ms=epoch_ms + 30_000))
    assert st_manual.strike_source == "MANUAL"
    assert st_manual.active_strike == pytest.approx(90120.0)

    bar_open_spot = KlineBar(
        open_time_ms=epoch_ms,
        close_time_ms=epoch_ms + 59_999,
        open=90100.0,
        high=90110.0,
        low=90090.0,
        close=90105.0,
        volume=5.0,
        taker_buy_base_vol=2.5,
        is_closed=True,
    )
    bar_next_spot = KlineBar(
        open_time_ms=(epoch + 300) * 1000,
        close_time_ms=(epoch + 300) * 1000 + 59_999,
        open=90110.0,
        high=90120.0,
        low=90090.0,
        close=90115.0,
        volume=5.0,
        taker_buy_base_vol=2.5,
        is_closed=True,
    )
    bar_end_idx = KlineBar(
        open_time_ms=(epoch + 240) * 1000,
        close_time_ms=(epoch + 299) * 1000 + 999,
        open=90112.0,
        high=90115.0,
        low=90050.0,
        close=90070.0,
        volume=1.0,
        taker_buy_base_vol=0.5,
        is_closed=True,
    )
    snap = BinanceSnapshot(
        ts_ms=(epoch + 301) * 1000,
        spot_price=90110.0,
        futures_mark=90112.0,
        binance_index=90070.0,
        klines_1m=[bar_open_spot, bar_next_spot],
        index_klines_1m=[bar_end_idx],
        last_update_ms=(epoch + 301) * 1000,
    )

    rs_spot = RoundSynchronizer(settlement_venue="BINANCE_SPOT")
    rs_spot._rounds[epoch] = rs_spot._get_or_init_round(epoch).model_copy(update={"binance_open_strike": 90100.0})
    settled_spot = asyncio.run(rs_spot.settle_epoch(epoch, snap, now_ms=(epoch + 301) * 1000))
    assert settled_spot.outcome == "UP"
    assert settled_spot.current_price == pytest.approx(90110.0)

    rs_idx = RoundSynchronizer(settlement_venue="BINANCE_INDEX")
    rs_idx._rounds[epoch] = rs_idx._get_or_init_round(epoch).model_copy(update={"binance_open_strike": 90100.0})
    settled_idx = asyncio.run(rs_idx.settle_epoch(epoch, snap, now_ms=(epoch + 301) * 1000))
    assert settled_idx.outcome == "DOWN"
    assert settled_idx.current_price == pytest.approx(90070.0)


def test_payout_conversions_and_empirical_bayes_no_hardcode() -> None:
    p = net_payout_ratio_to_implied_prob(1.0)
    assert p == pytest.approx(0.5, abs=1e-4)
    assert implied_prob_to_net_payout_ratio(0.52) == pytest.approx(0.9231, abs=1e-3)
    assert implied_prob_to_payout_multiplier(0.25) == pytest.approx(4.0, abs=1e-2)

    eb = empirical_bayes_conservative_prob(wins=11, n=50, prior_mean=0.18, prior_strength=50.0, z_lower=1.0)
    assert 0.14 < eb < 0.23
    early_src = (Path(__file__).resolve().parent.parent / "app" / "quant" / "early_4m30.py").read_text(encoding="utf-8")
    assert re.search(r"model_prob\s*=\s*0\.3333", early_src) is None


def test_per_mode_kill_switch_isolation_and_hard_dd() -> None:
    settings = Settings()
    assert settings.risk.min_stake_usdt == pytest.approx(1.0)
    rm = RiskManager(settings.risk)
    rm.set_bankroll(100.0)
    now_ms = 1_700_000_500_000

    # 4 consecutive small losses on MODE_B_REVERSAL should NOT trip global kill switch or MODE_A_SNIPER
    for _ in range(4):
        rm.record_trade_result("LOSS", pnl_usdt=-1.0, now_ms=now_ms, mode="MODE_B_REVERSAL")
    assert not rm.state.kill_switch_active
    assert rm.state.mode_consecutive_losses.get("MODE_B_REVERSAL") == 4

    from app.models import SignalDecision

    dec_a = SignalDecision(
        epoch=1_700_000_400,
        ts_ms=now_ms,
        profile="STANDARD",
        action="BUY_UP",
        mode="MODE_A_SNIPER",
        grade="A",
        direction="UP",
        candidate_direction="UP",
        model_prob=0.63,
        target_share_ask=0.52,
        max_share_price=0.56,
        fee_per_share=0.01,
        slippage_buffer=0.01,
        effective_cost=0.54,
        expected_value=0.09,
        break_even_prob=0.54,
        potential_multiplier=1.85,
        summary_vi="test",
        summary_en="test",
    )
    sized_a = rm.size_trade(dec_a, bankroll_usdt=96.0, feed_age_ms=100, now_ms=now_ms)
    assert sized_a.approved

    # Hard daily drawdown >= 10% DOES trip global kill switch
    rm.record_trade_result("LOSS", pnl_usdt=-12.0, now_ms=now_ms, mode="MODE_A_SNIPER")
    assert rm.state.kill_switch_active
    assert "Daily drawdown" in (rm.state.kill_switch_reason or "") or "Peak drawdown" in (rm.state.kill_switch_reason or "")


def test_regime_classifier_and_feature_causality() -> None:
    assert (
        classify_market_regime(
            sigma_1m_bps=3.2,
            vol_ratio=0.9,
            fast_vol_ratio=0.9,
            er_15m=0.15,
            range_15m_bps=18.0,
            atr15_bps=4.8,
            ret_1m_z=0.3,
            bar_range_sigma_ratio=0.8,
        )
        == "low_vol_chop"
    )
    assert (
        classify_market_regime(
            sigma_1m_bps=12.0,
            vol_ratio=2.4,
            fast_vol_ratio=2.2,
            er_15m=0.72,
            range_15m_bps=80.0,
            atr15_bps=14.0,
            ret_1m_z=3.1,
            bar_range_sigma_ratio=3.0,
        )
        == "cascade"
    )
    assert (
        classify_market_regime(
            sigma_1m_bps=8.0,
            vol_ratio=1.1,
            fast_vol_ratio=1.05,
            er_15m=0.35,
            range_15m_bps=34.0,
            atr15_bps=8.5,
            ret_1m_z=0.7,
            bar_range_sigma_ratio=1.1,
        )
        == "normal"
    )

    bars = _make_klines(280, start_ms=1_700_000_100_000, drift=1.2)
    fut_bars = _make_klines(280, start_ms=1_700_000_100_000, drift=1.3)
    now_ms = bars[259].close_time_ms + 1
    epoch = ((now_ms // 1000) // 300) * 300

    ext = FeatureExtractor()
    snap_clean = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars[259].close,
        futures_mark=fut_bars[259].close,
        binance_index=bars[259].close,
        klines_1m=bars[:260],
        fut_klines_1m=fut_bars[:260],
        last_update_ms=now_ms,
    )
    bars_mutated = list(bars)
    bars_mutated[265] = bars_mutated[265].model_copy(update={"close": 120000.0, "high": 125000.0})
    snap_future = snap_clean.model_copy(update={"klines_1m": bars_mutated})

    f1 = ext.compute(binance=snap_clean, strike=bars[255].open, now_sec=now_ms / 1000.0)
    f2 = ext.compute(binance=snap_future, strike=bars[255].open, now_sec=now_ms / 1000.0)
    assert f1.market_regime in ("low_vol_chop", "normal", "cascade")
    assert f1.model_dump() == f2.model_dump()


def test_r4_strict_binance_gate_and_pre_open_preview() -> None:
    # Strict production rule: R4_BINANCE_ELIGIBLE_RULE_STATS stays empty until dual-venue verified
    assert R4_BINANCE_ELIGIBLE_RULE_STATS == {}
    assert "D4_LOGIT_CONF_58" in BINANCE_HOLDOUT_A_AUDIT_STATS

    bars = _make_klines(280, start_ms=1_700_000_100_000, drift=3.0)
    last_bar = bars[-1]
    round_end_ms = ((last_bar.open_time_ms // 300_000) + 1) * 300_000
    now_ms = round_end_ms - 8_000
    bars_live = list(bars)
    bars_live[-1] = last_bar.model_copy(update={"is_closed": False})

    # Under strict R4 empty dict, pre-open preview must remain inactive (no R4 bypass)
    pre_locked = evaluate_pre_open_5m_preview(bars_live, now_ms=now_ms, tau_sec=8.0, settlement_venue="BINANCE_SPOT")
    assert not pre_locked.active

    res = detect_binance_post_round_and_counter_patterns(
        bars_1m=bars_live[:-1],
        now_ms=now_ms,
        tau_sec=8.0,
        active_strike=bars_live[-2].close,
        spot_price=bars_live[-1].close,
        settlement_venue="BINANCE_SPOT",
    )
    assert res.is_valid
    assert res.post_round_rec.r4_gated is True

    guard = MacroRegimeGuard()
    intel = {"status": "OK", "headline_vi": "FOMC rate decision today", "sentiment": "NEUTRAL", "risk_flags": []}
    macro = guard.evaluate_from_intel(intel=intel, regime="normal", now_ms=now_ms)
    assert macro.status in ("CAUTION", "PAUSE", "NORMAL")
    ta_compat = guard.to_lightweight_evaluation(
        epoch=last_bar.open_time_ms // 1000,
        stage_key="@3:00",
        macro_state=macro,
        regime="normal",
    )
    assert ta_compat.engine_mode == "QUANT_MICROSTRUCTURE"


def test_api_binance_settings_discipline_summary_and_bundle(tmp_path: Path) -> None:
    epoch = 1_764_600_000
    now_ms = (epoch + 150) * 1000
    bars = _make_klines(280, start_ms=(epoch - 275 * 60) * 1000, drift=2.0)
    snap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 5.0,
        binance_index=bars[-1].close,
        klines_1m=bars,
        last_update_ms=now_ms,
    )
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        status="ACTIVE",
        feed_age_ms=100,
    )
    cfg = Settings(db_path=tmp_path / "test_binance_upgrade.db")
    db = DatabaseRepository(cfg.db_path)
    runner = LiveRunner(
        settings=cfg,
        binance_feed=_StubBinanceFeed(snap),
        poly_feed=_StubPolyFeed(p_snap),
        db=db,
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    app = create_app(runner=runner, settings=cfg, enable_live_feeds=False)
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["settlement_venue"] == "BINANCE_SPOT"
        assert h["legacy_council_enabled"] is False
        assert h["macro_regime_guard_enabled"] is True

        upd = client.post("/api/settings", json={"settlement_venue": "BINANCE_INDEX", "macro_regime_guard_enabled": True})
        assert upd.status_code == 200
        assert upd.json()["settlement_venue"] == "BINANCE_INDEX"
        assert client.get("/api/health").json()["settlement_venue"] == "BINANCE_INDEX"

        state_obj = client.get("/api/state").json()
        cur_ep = int(state_obj["epoch"])
        r1 = client.post(
            "/api/forward/trades",
            json={"mode": "P5", "direction": "UP", "payout_ratio": 1.0, "stake_usdt": 2.0, "epoch": cur_ep},
        )
        assert r1.status_code == 200
        d1 = r1.json()["trade"]
        assert d1["entry_implied_prob"] == pytest.approx(0.5, abs=1e-3)
        assert d1["payout_ratio"] == pytest.approx(1.0, abs=1e-3)

        summary = client.get("/api/forward/summary").json()
        assert "discipline_summary" in summary
        assert "compliant" in summary["discipline_summary"]
        assert "violated_above_pmax" in summary["discipline_summary"]

    root = Path(__file__).resolve().parent.parent
    bundle = (root / "web" / "app.js").read_text(encoding="utf-8")
    html = (root / "web" / "index.html").read_text(encoding="utf-8")
    for mod in ("state.js", "audio_alerts.js", "charts.js", "strike_panel.js", "position_guard.js", "signal_card.js", "forward_log.js", "ws_client.js", "main.js"):
        assert (root / "web" / "js" / mod).exists()
    for marker in ("renderPreOpenBanner", "discipline-summary-bar", "in-trade-price-mode"):
        assert marker in bundle or marker in html
