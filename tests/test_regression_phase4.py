from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import HoldoutGuardConfig, RiskConfig, Settings, get_settings
from app.engine.live_runner import LiveRunner
from app.main import create_app
from app.models import BinanceSnapshot, PolymarketSnapshot, ProbEstimate, SignalDecision
from app.quant.risk import RiskManager
from app.storage.db import DatabaseRepository
from tests.test_api import MockBinanceFeed, MockPolyFeed, _build_bullish_snapshot


def test_env_sniper_db_path_port_and_dynamic_request_port(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom_db = tmp_path / "isolated" / "phase4.db"
    monkeypatch.setenv("SNIPER_DB_PATH", str(custom_db))
    monkeypatch.setenv("SNIPER_PORT", "8775")
    cfg = get_settings()
    assert cfg.db_path == custom_db
    assert cfg.port == 8775

    epoch = 1764600000
    now_ms = (epoch + 150) * 1000
    b_snap = _build_bullish_snapshot(epoch, now_ms, spot_price=60902.0)
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        status="ACTIVE",
        up_best_bid=0.50,
        up_best_ask=0.52,
        down_best_bid=0.47,
        down_best_ask=0.49,
        feed_age_ms=100,
    )
    app = create_app(
        runner=LiveRunner(
            settings=cfg,
            binance_feed=MockBinanceFeed(b_snap),
            poly_feed=MockPolyFeed(p_snap),
            enable_live_feeds=False,
            now_fn=lambda: now_ms,
        ),
        settings=cfg,
        enable_live_feeds=False,
    )
    with TestClient(app) as client:
        assert custom_db.exists()
        h = client.get("/api/health").json()
        assert ":8775" in h["primary_lan_url"]
        assert all(":8775" in u for u in h["lan_urls"])

        # Dynamic port override via Host header (e.g. direct uvicorn --port 8899)
        h_dyn = client.get("/api/health", headers={"Host": "127.0.0.1:8899"}).json()
        assert ":8899" in h_dyn["primary_lan_url"]
        st_dyn = client.get("/api/state", headers={"Host": "127.0.0.1:8899"}).json()
        assert ":8899" in st_dyn["primary_lan_url"]
        qr_dyn = client.get("/api/qr.svg", headers={"Host": "127.0.0.1:8899"})
        assert qr_dyn.status_code == 200
        assert "image/svg+xml" in qr_dyn.headers["content-type"]


@pytest.mark.asyncio
async def test_live_runner_persists_risk_state_and_signals_this_round_across_restart(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "restart.db"
    epoch = 1764600000
    now_ms = (epoch + 150) * 1000
    b_snap = _build_bullish_snapshot(epoch, now_ms, spot_price=61020.0)
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=60904.5,
        up_token_id="up",
        down_token_id="dn",
        up_best_bid=0.58,
        up_best_ask=0.60,
        down_best_bid=0.39,
        down_best_ask=0.41,
        feed_age_ms=100,
        status="ACTIVE",
    )

    cfg = Settings(
        db_path=db_path,
        holdout_guard=HoldoutGuardConfig(mode_a_enabled=True, mode_b_enabled=False),
    )
    runner1 = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_snap),
        poly_feed=MockPolyFeed(p_snap),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    await runner1.start()
    try:
        p1 = runner1.get_latest_payload()
        assert p1 is not None
        assert p1.decision.action == "BUY_UP"
        assert p1.sized_order.approved is True
        assert p1.sized_order.stake_usdt > 0.0
        assert p1.alert_event is not None
        assert p1.alert_event.boot_id == runner1.boot_id
        emitted_stake = p1.sized_order.stake_usdt

        # Next 1Hz tick in same epoch must preserve emitted sized_order (not overwrite to $0.00!)
        p2 = await runner1.recompute_now(broadcast=False)
        assert p2.sized_order.approved is True
        assert p2.sized_order.stake_usdt == pytest.approx(emitted_stake)
        assert runner1.risk_manager.state.signals_this_round == 1

        # Simulate bankroll & consecutive loss update and persist
        runner1.risk_manager.record_trade_result("LOSS", -4.0, now_ms=now_ms + 1000)
        await runner1.db.save_risk_state(runner1.risk_manager.state, updated_at_ms=now_ms + 1000)
    finally:
        await runner1.stop()

    # Restart runner against same SQLite DB mid-round
    runner2 = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_snap),
        poly_feed=MockPolyFeed(p_snap),
        enable_live_feeds=False,
        now_fn=lambda: now_ms + 5000,
    )
    await runner2.start()
    try:
        assert runner2.risk_manager.state.bankroll_usdt == pytest.approx(96.0)
        assert runner2.risk_manager.state.consecutive_losses == 1
        assert runner2.risk_manager.state.signals_this_round == 1
        p_restart = runner2.get_latest_payload()
        assert p_restart is not None
        # No duplicate alert and 1-signal-per-round cap remains enforced
        assert p_restart.alert_event is None
        assert p_restart.sized_order.stake_usdt == pytest.approx(emitted_stake)
        sigs = await runner2.db.get_signals_for_epoch(epoch)
        assert len(sigs) == 1
    finally:
        await runner2.stop()


@pytest.mark.asyncio
async def test_live_runner_blocks_stale_polymarket_and_surfaces_degraded_health(
    tmp_path: Path,
) -> None:
    epoch = 1764600000
    now_ms = (epoch + 150) * 1000
    b_snap = _build_bullish_snapshot(epoch, now_ms, spot_price=61020.0).model_copy(
        update={"feed_age_ms": 4200}
    )
    p_stale = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        up_best_bid=0.58,
        up_best_ask=0.60,
        down_best_bid=0.39,
        down_best_ask=0.41,
        feed_age_ms=25_000,
        status="DEGRADED",
    )
    cfg = Settings(db_path=tmp_path / "stale.db")
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_snap),
        poly_feed=MockPolyFeed(p_stale),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    await runner.start()
    try:
        p = runner.get_latest_payload()
        assert p is not None
        assert p.decision.action == "WAIT"
        assert p.sized_order.approved is False
        assert p.feed_health.binance_degraded is True
        assert p.feed_health.feed_warning is not None
    finally:
        await runner.stop()


def test_risk_manager_min_stake_enforcement() -> None:
    rm = RiskManager(RiskConfig(initial_bankroll_usdt=100.0, min_stake_usdt=5.0))
    dec = SignalDecision(
        epoch=1764600000,
        ts_ms=1764600150000,
        profile="ULTRA_STRICT",
        action="BUY_UP",
        mode="MODE_A_SNIPER",
        grade="A+",
        direction="UP",
        model_prob=0.85,
        target_share_ask=0.70,
        max_share_price=0.78,
        effective_cost=0.7205,
        expected_value=0.1295,
        summary_vi="test",
        summary_en="test",
    )
    # 3% cap on $100 is $3.00 < $5.00 min_stake_usdt -> must block!
    order = rm.size_trade(dec, feed_age_ms=100)
    assert order.approved is False
    assert "$5.00" in (order.block_reason or "")
