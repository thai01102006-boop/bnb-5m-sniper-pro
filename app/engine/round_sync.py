from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Literal, Optional

from app.models import BinanceSnapshot, PolymarketSnapshot, SettlementVenue, StrikeState
from app.storage.db import DatabaseRepository


def current_epoch_from_ts(now_sec: float) -> int:
    return (int(now_sec) // 300) * 300


class RoundSynchronizer:
    """5-minute UTC round synchronizer with Binance-first strike priority & venue-aware settlement."""

    def __init__(
        self,
        db: Optional[DatabaseRepository] = None,
        on_settled: Optional[
            Callable[[int, Literal["UP", "DOWN"], list[dict[str, Any]]], Awaitable[None] | None]
        ] = None,
        fee_rate: float = 0.05,
        settlement_venue: SettlementVenue = "BINANCE_SPOT",
    ) -> None:
        self.db = db
        self.on_settled = on_settled
        self.fee_rate = fee_rate
        self.settlement_venue: SettlementVenue = settlement_venue
        self._rounds: dict[int, StrikeState] = {}
        self._last_active_epoch: Optional[int] = None
        self._nudge_lock = asyncio.Lock()

    def set_settlement_venue(self, venue: SettlementVenue) -> None:
        self.settlement_venue = venue

    def _get_or_init_round(self, epoch: int) -> StrikeState:
        if epoch not in self._rounds:
            start_ms = epoch * 1000
            end_ms = (epoch + 300) * 1000
            self._rounds[epoch] = StrikeState(
                epoch=epoch,
                round_start_ms=start_ms,
                round_end_ms=end_ms,
                tau_sec=300.0,
            )
        return self._rounds[epoch]

    @staticmethod
    def _find_5m_open(binance: BinanceSnapshot, epoch: int) -> Optional[float]:
        target_ms = epoch * 1000
        for bar in reversed(binance.klines_5m):
            if bar.open_time_ms == target_ms and bar.open > 0:
                return bar.open
        for bar in reversed(binance.klines_1m):
            if bar.open_time_ms == target_ms and bar.open > 0:
                return bar.open
        return None

    @staticmethod
    def _find_5m_close(binance: BinanceSnapshot, epoch: int) -> Optional[float]:
        target_open_ms = epoch * 1000
        for bar in reversed(binance.klines_5m):
            if bar.open_time_ms == target_open_ms and bar.is_closed and bar.close > 0:
                return bar.close
        # Or look for the 5th 1m bar (open at epoch + 240s)
        last_1m_open = target_open_ms + 240_000
        for bar in reversed(binance.klines_1m):
            if bar.open_time_ms == last_1m_open and bar.is_closed and bar.close > 0:
                return bar.close
        return None

    @staticmethod
    def _find_5m_index_close(binance: BinanceSnapshot, epoch: int) -> Optional[float]:
        last_1m_open = epoch * 1000 + 240_000
        for bar in reversed(binance.index_klines_1m):
            if bar.open_time_ms == last_1m_open and bar.is_closed and bar.close > 0:
                return bar.close
        return None

    def _recompute_active_strike(self, state: StrikeState, live_price: float) -> StrikeState:
        if state.manual_strike is not None and state.manual_strike > 0:
            active = state.manual_strike
            source: Literal["MANUAL", "BINANCE_OPEN", "POLYMARKET", "LIVE_SPOT", "NONE"] = "MANUAL"
        elif state.binance_open_strike is not None and state.binance_open_strike > 0:
            active = state.binance_open_strike
            source = "BINANCE_OPEN"
        elif live_price > 0:
            active = live_price
            source = "LIVE_SPOT"
        elif state.polymarket_strike is not None and state.polymarket_strike > 0:
            active = state.polymarket_strike
            source = "POLYMARKET"
        else:
            active = None
            source = "NONE"

        gap = None
        if state.binance_open_strike is not None and state.polymarket_strike is not None:
            gap = round(state.binance_open_strike - state.polymarket_strike, 2)

        return state.model_copy(
            update={
                "active_strike": active,
                "strike_source": source,
                "strike_gap_usd": gap,
            }
        )

    async def set_manual_strike(
        self, epoch: int, price: float, now_ms: Optional[int] = None
    ) -> StrikeState:
        if price <= 0:
            raise ValueError("Manual strike price must be positive")
        state = self._get_or_init_round(epoch)
        prev = state.active_strike
        updated = state.model_copy(update={"manual_strike": float(price)})
        updated = self._recompute_active_strike(updated, updated.current_price)
        self._rounds[epoch] = updated

        if self.db is not None:
            await self.db.upsert_round(updated, updated_at_ms=now_ms)
            await self.db.record_strike_override(epoch, float(price), prev, ts_ms=now_ms)
        return updated

    async def clear_manual_strike(
        self, epoch: int, now_ms: Optional[int] = None
    ) -> StrikeState:
        state = self._get_or_init_round(epoch)
        updated = state.model_copy(update={"manual_strike": None})
        updated = self._recompute_active_strike(updated, updated.current_price)
        self._rounds[epoch] = updated

        if self.db is not None:
            await self.db.clear_strike_override(epoch, ts_ms=now_ms)
            await self.db.upsert_round(updated, updated_at_ms=now_ms)
        return updated

    async def nudge_manual_strike(
        self,
        epoch: int,
        delta: float,
        now_ms: Optional[int] = None,
        fallback_price: float = 0.0,
    ) -> StrikeState:
        async with self._nudge_lock:
            state = self._get_or_init_round(epoch)
            base_px = (
                state.manual_strike
                or state.active_strike
                or state.binance_open_strike
                or state.polymarket_strike
                or state.current_price
                or fallback_price
            )
            if not base_px or base_px <= 0:
                raise ValueError("Cannot nudge strike without an active reference price")
            new_price = round(float(base_px) + float(delta), 2)
            if new_price <= 0:
                raise ValueError("Resulting manual strike price must be positive")
            return await self.set_manual_strike(epoch, new_price, now_ms=now_ms)

    async def settle_epoch(
        self,
        epoch: int,
        binance: BinanceSnapshot,
        now_ms: Optional[int] = None,
    ) -> StrikeState:
        state = self._get_or_init_round(epoch)
        if state.status == "SETTLED":
            return state

        live_ref = (
            binance.spot_price or binance.binance_index or state.current_price
            if self.settlement_venue == "BINANCE_SPOT"
            else (binance.binance_index or binance.spot_price or state.current_price)
        )
        state = self._recompute_active_strike(state, live_ref)

        if self.settlement_venue == "BINANCE_SPOT":
            final_px = self._find_5m_close(binance, epoch)
            if final_px is None or final_px <= 0:
                final_px = binance.spot_price or binance.binance_index or state.current_price
        elif self.settlement_venue == "BINANCE_INDEX":
            final_px = self._find_5m_index_close(binance, epoch)
            if final_px is None or final_px <= 0:
                final_px = binance.binance_index or self._find_5m_close(binance, epoch) or binance.spot_price or state.current_price
        else:
            if state.strike_source in ("MANUAL", "POLYMARKET") and binance.binance_index > 0:
                final_px = binance.binance_index
            else:
                final_px = self._find_5m_close(binance, epoch)
                if final_px is None or final_px <= 0:
                    final_px = binance.binance_index or binance.spot_price or state.current_price

        strike = state.active_strike or final_px
        outcome: Literal["UP", "DOWN"] = "UP" if final_px >= strike else "DOWN"

        settled = state.model_copy(
            update={
                "tau_sec": 0.0,
                "current_price": final_px,
                "status": "SETTLED",
                "outcome": outcome,
            }
        )
        self._rounds[epoch] = settled

        graded: list[dict[str, Any]] = []
        if self.db is not None:
            await self.db.upsert_round(settled, updated_at_ms=now_ms)
            graded = await self.db.grade_round_signals(epoch, outcome)
            await self.db.mark_no_signal_if_empty(epoch)
            await self.db.settle_forward_round(
                epoch=epoch,
                final_price=final_px,
                outcome=outcome,
                settled_ts=now_ms,
                fee_rate=self.fee_rate,
            )

        if self.on_settled is not None:
            res = self.on_settled(epoch, outcome, graded)
            if hasattr(res, "__await__"):
                await res

        return settled

    async def tick(
        self,
        binance: BinanceSnapshot,
        poly: Optional[PolymarketSnapshot] = None,
        now_ms: Optional[int] = None,
    ) -> StrikeState:
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        now_sec = ts_ms / 1000.0
        epoch = current_epoch_from_ts(now_sec)

        # Settle any prior open epochs whose end_ms <= ts_ms
        for prev_epoch in sorted(list(self._rounds.keys())):
            if prev_epoch < epoch and self._rounds[prev_epoch].status != "SETTLED":
                await self.settle_epoch(prev_epoch, binance, now_ms=ts_ms)

        self._last_active_epoch = epoch
        state = self._get_or_init_round(epoch)

        # Restore persisted manual override if this epoch just loaded and DB exists
        if state.manual_strike is None and self.db is not None:
            saved_manual = await self.db.get_latest_manual_strike(epoch)
            if saved_manual is not None:
                state = state.model_copy(update={"manual_strike": saved_manual})

        if self.settlement_venue == "BINANCE_SPOT":
            live_px = binance.spot_price if binance.spot_price > 0 else binance.binance_index
        else:
            live_px = binance.binance_index if binance.binance_index > 0 else binance.spot_price
        if live_px <= 0:
            live_px = binance.spot_price or binance.binance_index

        # Capture Binance 5m open strike automatically
        exact_open = self._find_5m_open(binance, epoch)
        b_open = state.binance_open_strike
        if exact_open is not None and exact_open > 0:
            b_open = exact_open
        elif b_open is None and live_px > 0:
            b_open = live_px

        p_strike = state.polymarket_strike
        if poly is not None and poly.epoch == epoch and poly.gamma_price_to_beat is not None:
            p_strike = poly.gamma_price_to_beat

        tau_sec = max(0.0, float((epoch + 300) - now_sec))
        updated = state.model_copy(
            update={
                "tau_sec": round(tau_sec, 2),
                "binance_open_strike": b_open,
                "polymarket_strike": p_strike,
                "current_price": live_px,
                "status": "OPEN",
            }
        )
        updated = self._recompute_active_strike(updated, live_px)
        self._rounds[epoch] = updated

        if self.db is not None:
            await self.db.upsert_round(updated, updated_at_ms=ts_ms)

        return updated

    def get_state(self, epoch: Optional[int] = None) -> Optional[StrikeState]:
        ep = epoch if epoch is not None else self._last_active_epoch
        if ep is None:
            return None
        return self._rounds.get(ep)
