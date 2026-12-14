from __future__ import annotations

from pathlib import Path

import pytest

from app.engine.round_sync import RoundSynchronizer
from app.models import (
    BinanceSnapshot,
    KlineBar,
    PolymarketSnapshot,
    ProbEstimate,
    SignalDecision,
    SizedOrder,
)
from app.storage.db import DatabaseRepository


@pytest.mark.asyncio
async def test_round_sync_override_and_auto_grading(tmp_path: Path) -> None:
    db = DatabaseRepository(tmp_path / "test_sniper.db")
    await db.initialize()
    try:
        settled_events: list[tuple[int, str, list[dict]]] = []

        def on_settled(ep: int, out: str, graded: list[dict]) -> None:
            settled_events.append((ep, out, graded))

        sync = RoundSynchronizer(db=db, on_settled=on_settled)
        epoch = 1764600000
        start_ms = epoch * 1000

        bar_open = KlineBar(
            open_time_ms=start_ms,
            open=60895.81,
            high=60930.0,
            low=60890.0,
            close=60925.0,
            volume=50.0,
            close_time_ms=start_ms + 59_999,
            taker_buy_base_vol=30.0,
            is_closed=True,
        )
        binance_open = BinanceSnapshot(
            ts_ms=start_ms + 65_000,
            spot_price=60925.0,
            futures_mark=60930.0,
            binance_index=60925.0,
            klines_1m=[bar_open],
        )
        poly = PolymarketSnapshot(
            epoch=epoch,
            slug=f"btc-updown-5m-{epoch}",
            gamma_price_to_beat=60898.10,
            status="ACTIVE",
        )

        st = await sync.tick(binance_open, poly, now_ms=start_ms + 65_000)
        assert st.binance_open_strike == pytest.approx(60895.81)
        assert st.polymarket_strike == pytest.approx(60898.10)
        assert st.active_strike == pytest.approx(60895.81)
        assert st.strike_gap_usd == pytest.approx(-2.29)

        # 1-tap manual strike override
        st_ov = await sync.set_manual_strike(epoch, 60900.00, now_ms=start_ms + 70_000)
        assert st_ov.active_strike == pytest.approx(60900.00)
        assert st_ov.strike_source == "MANUAL"
        saved_manual = await db.get_latest_manual_strike(epoch)
        assert saved_manual == pytest.approx(60900.00)

        # Record a BUY_UP signal during the round
        decision = SignalDecision(
            epoch=epoch,
            ts_ms=start_ms + 120_000,
            profile="ULTRA_STRICT",
            action="BUY_UP",
            mode="MODE_A_SNIPER",
            grade="A+",
            direction="UP",
            model_prob=0.80,
            target_share_ask=0.65,
            max_share_price=0.74,
            effective_cost=0.6714,
            expected_value=0.1286,
            summary_vi="Test BUY_UP",
            summary_en="Test BUY_UP",
        )
        prob = ProbEstimate(
            p_phys_up=0.78,
            p_cal_up=0.80,
            p_cal_down=0.20,
            confidence_band=(0.75, 0.85),
            model_version="test",
        )
        order = SizedOrder(
            approved=True,
            stake_usdt=4.0,
            shares=5.9577,
            kelly_full=0.39,
            kelly_applied=0.04,
            potential_payout_usdt=5.96,
            potential_profit_usdt=1.96,
        )
        await db.record_signal(epoch, decision, prob, order)

        # Roll over to next epoch (t = epoch + 305s) with final bar closing at $60,980.00 (> 60900 -> UP -> WIN!)
        bar_close = KlineBar(
            open_time_ms=start_ms + 240_000,
            open=60940.0,
            high=60990.0,
            low=60935.0,
            close=60980.00,
            volume=60.0,
            close_time_ms=start_ms + 299_999,
            taker_buy_base_vol=40.0,
            is_closed=True,
        )
        binance_next = BinanceSnapshot(
            ts_ms=start_ms + 305_000,
            spot_price=60980.0,
            futures_mark=60982.0,
            binance_index=60980.0,
            klines_1m=[bar_open, bar_close],
        )
        await sync.tick(binance_next, None, now_ms=start_ms + 305_000)

        assert len(settled_events) == 1
        assert settled_events[0][0] == epoch
        assert settled_events[0][1] == "UP"

        stats = await db.get_session_stats()
        assert stats.total_rounds == 1
        assert stats.wins == 1
        assert stats.losses == 0
        assert stats.win_rate == pytest.approx(1.0)
        assert stats.total_pnl_usdt > 0.0
        assert stats.avg_brier is not None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_round_sync_index_settlement_and_atomic_nudge(tmp_path: Path) -> None:
    import asyncio

    db = DatabaseRepository(tmp_path / "test_nudge.db")
    await db.initialize()
    try:
        sync = RoundSynchronizer(db=db, settlement_venue="BINANCE_INDEX")
        epoch = 1764600000
        start_ms = epoch * 1000
        bar_open = KlineBar(
            open_time_ms=start_ms,
            open=60900.0,
            high=60920.0,
            low=60880.0,
            close=60899.0,
            volume=40.0,
            close_time_ms=start_ms + 59_999,
            is_closed=True,
        )
        b_snap = BinanceSnapshot(
            ts_ms=start_ms + 30_000,
            spot_price=60900.0,
            futures_mark=60902.0,
            binance_index=60900.0,
            klines_1m=[bar_open],
        )
        await sync.tick(b_snap, None, now_ms=start_ms + 30_000)

        # Rapid concurrent nudges (-10, +5, +1, +10) must accumulate atomically -> +6.0 => 60906.0
        await asyncio.gather(
            sync.nudge_manual_strike(epoch, -10.0, now_ms=start_ms + 31_000),
            sync.nudge_manual_strike(epoch, 5.0, now_ms=start_ms + 31_010),
            sync.nudge_manual_strike(epoch, 1.0, now_ms=start_ms + 31_020),
            sync.nudge_manual_strike(epoch, 10.0, now_ms=start_ms + 31_030),
        )
        st = sync.get_state(epoch)
        assert st is not None
        assert st.active_strike == pytest.approx(60906.0)
        assert st.strike_source == "MANUAL"

        # Spot 5m close is 60904.0 (< 60906.0 -> DOWN), but Binance Index is 60908.0 (>= 60906.0 -> UP).
        # MANUAL strike must grade against binance_index -> UP!
        bar_close = KlineBar(
            open_time_ms=start_ms + 240_000,
            open=60902.0,
            high=60910.0,
            low=60900.0,
            close=60904.0,
            volume=30.0,
            close_time_ms=start_ms + 299_999,
            is_closed=True,
        )
        b_settle = BinanceSnapshot(
            ts_ms=start_ms + 305_000,
            spot_price=60904.0,
            futures_mark=60909.0,
            binance_index=60908.0,
            klines_1m=[bar_open, bar_close],
        )
        settled = await sync.settle_epoch(epoch, b_settle, now_ms=start_ms + 305_000)
        assert settled.outcome == "UP"
        assert settled.current_price == pytest.approx(60908.0)
    finally:
        await db.close()
