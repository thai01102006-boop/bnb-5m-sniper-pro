from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from app.feeds.binance_ws import BinanceFeed, compute_obi5
from app.feeds.polymarket_feed import (
    PolymarketFeed,
    compute_taker_fee,
    parse_clob_book,
    parse_gamma_event,
)


def test_clob_reverse_sorted_book_fix() -> None:
    # Real Polymarket /book returns bids ASCENDING ($0.001 first) and asks DESCENDING ($0.999 first)
    reverse_book = {
        "bids": [
            {"price": "0.001", "size": "5000"},
            {"price": "0.35", "size": "200"},
            {"price": "0.62", "size": "150"},
            {"price": "0.64", "size": "100"},
        ],
        "asks": [
            {"price": "0.999", "size": "5000"},
            {"price": "0.80", "size": "300"},
            {"price": "0.68", "size": "120"},
            {"price": "0.66", "size": "90"},
        ],
        "tick_size": "0.01",
    }
    parsed = parse_clob_book(reverse_book)
    assert parsed["best_bid"] == pytest.approx(0.64)
    assert parsed["best_ask"] == pytest.approx(0.66)
    assert parsed["mid"] == pytest.approx(0.65)
    assert parsed["depth_usdc"] > 0.0
    assert parsed["tick_size"] == pytest.approx(0.01)


def test_gamma_json_string_parsing() -> None:
    epoch = 1764600000
    payload = [
        {
            "slug": f"btc-updown-5m-{epoch}",
            "eventMetadata": {"priceToBeat": "60895.81"},
            "markets": [
                {
                    "clobTokenIds": json.dumps(["111111", "222222"]),
                    "outcomes": json.dumps(["Up", "Down"]),
                }
            ],
        }
    ]
    parsed = parse_gamma_event(payload, epoch)
    assert parsed["gamma_price_to_beat"] == pytest.approx(60895.81)
    assert parsed["up_token_id"] == "111111"
    assert parsed["down_token_id"] == "222222"


def test_polymarket_taker_fee_curve() -> None:
    assert compute_taker_fee(0.50, 0.05) == pytest.approx(0.0125)
    assert compute_taker_fee(0.10, 0.05) == pytest.approx(0.0045)
    assert compute_taker_fee(0.90, 0.05) == pytest.approx(0.0045)


@pytest.mark.asyncio
async def test_polymarket_404_and_unavailable_fallback() -> None:
    epoch = 1764600300

    def handler(request: httpx.Request) -> httpx.Response:
        if "events" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "slug": f"btc-updown-5m-{epoch}",
                        "eventMetadata": {"priceToBeat": None},
                        "markets": [
                            {
                                "clobTokenIds": json.dumps(["up_tok", "dn_tok"]),
                                "outcomes": json.dumps(["Up", "Down"]),
                            }
                        ],
                    }
                ],
            )
        if "/book" in str(request.url):
            return httpx.Response(404, json={"error": "No orderbook exists for the requested token id"})
        return httpx.Response(404)

    feed = PolymarketFeed()
    feed._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        snap = await feed.refresh_epoch(epoch)
        assert snap.status == "EXPIRED"
        assert "404" in (snap.error_detail or "")
        snap_with_fair = feed.get_snapshot(epoch, synthetic_fair_up=0.73)
        assert snap_with_fair.synthetic_fair_up == pytest.approx(0.73)
        assert snap_with_fair.synthetic_fair_down == pytest.approx(0.27)
    finally:
        await feed._client.aclose()
        feed._client = None


def test_binance_ws_parsing_cvd_obi_and_lead_lag() -> None:
    feed = BinanceFeed()
    now_ms = int(time.time() * 1000)

    # Simulate spot prices 10s ago and now, plus futures prices leading upward
    feed._spot_price_hist.append((now_ms - 10_000, 60000.0))
    feed._fut_price_hist.append((now_ms - 10_000, 60000.0))

    feed._handle_spot_message(
        json.dumps(
            {
                "stream": "btcusdt@aggTrade",
                "data": {"e": "aggTrade", "p": "60010.0", "q": "1.5", "T": now_ms - 2000, "m": False},
            }
        )
    )
    feed._handle_spot_message(
        json.dumps(
            {
                "stream": "btcusdt@aggTrade",
                "data": {"e": "aggTrade", "p": "60012.0", "q": "0.5", "T": now_ms - 1000, "m": True},
            }
        )
    )
    feed._handle_futures_message(
        json.dumps(
            {
                "stream": "btcusdt@aggTrade",
                "data": {"e": "aggTrade", "p": "60040.0", "q": "2.0", "T": now_ms},
            }
        )
    )
    feed._handle_futures_message(
        json.dumps(
            {
                "stream": "btcusdt@markPrice@1s",
                "data": {"e": "markPriceUpdate", "p": "60040.0", "i": "60010.0", "r": "0.0001"},
            }
        )
    )
    feed._handle_spot_message(
        json.dumps(
            {
                "stream": "btcusdt@depth20@100ms",
                "data": {"bids": [["60010", "5.0"], ["60009", "3.0"]], "asks": [["60011", "1.0"], ["60012", "1.0"]]},
            }
        )
    )

    snap = feed.get_snapshot(now_ms=now_ms)
    assert snap.spot_price == pytest.approx(60012.0)
    # Spot (+1.5 - 0.5 = +1.0) + 0.25 * Futures (+2.0) = 1.5
    assert snap.cvd_15s == pytest.approx(1.5)
    assert snap.cvd_60s == pytest.approx(1.5)
    assert snap.cvd_300s == pytest.approx(1.5)
    assert snap.spot_obi5 == pytest.approx(compute_obi5([["60010", "5.0"], ["60009", "3.0"]], [["60011", "1.0"], ["60012", "1.0"]]))
    assert snap.lead_lag_10s > 0.0
    assert snap.basis_bps > 0.0


def test_distance_decayed_obi5_and_2s_ema() -> None:
    # Level 0 has weight 1.0, Level 1 weight 0.5 -> bid_vol = 5 + 3/2 = 6.5; ask_vol = 1 + 5/2 = 3.5
    obi = compute_obi5(
        [["60010", "5.0"], ["60009", "3.0"]],
        [["60011", "1.0"], ["60012", "5.0"]],
    )
    assert obi == pytest.approx((6.5 - 3.5) / (6.5 + 3.5))

    feed = BinanceFeed()
    # First depth update initializes EMA directly
    feed._handle_spot_message(
        json.dumps({"stream": "btcusdt@depth20@100ms", "data": {"bids": [["60010", "10.0"]], "asks": [["60011", "2.0"]]}})
    )
    first = feed._spot_obi5
    assert first == pytest.approx((10.0 - 2.0) / 12.0)
    # Immediate opposite spoof spike smoothed by EMA (does not flip instantly to -0.67)
    feed._handle_spot_message(
        json.dumps({"stream": "btcusdt@depth20@100ms", "data": {"bids": [["60010", "2.0"]], "asks": [["60011", "10.0"]]}})
    )
    assert -0.66 < feed._spot_obi5 < first


def test_binance_clock_skew_cvd_and_fut_agg() -> None:
    feed = BinanceFeed()
    now_ms = int(time.time() * 1000)
    # Simulate PC clock +30s ahead of exchange T across multiple trades
    for i in range(4):
        feed._handle_spot_message(
            json.dumps(
                {
                    "stream": "btcusdt@aggTrade",
                    "data": {"e": "aggTrade", "p": "60100.0", "q": "1.0", "T": now_ms - 30_000 + i * 100, "m": False},
                }
            )
        )
    feed._handle_futures_message(
        json.dumps(
            {
                "stream": "btcusdt@aggTrade",
                "data": {"e": "aggTrade", "p": "60105.0", "q": "4.0", "T": now_ms - 30_000, "m": True},
            }
        )
    )
    snap = feed.get_snapshot(now_ms=now_ms)
    # Spot = +4.0, Futures = -4.0 * 0.25 = -1.0 -> Net = +3.0 despite 30s clock skew
    assert snap.cvd_15s == pytest.approx(3.0)
    assert snap.cvd_60s == pytest.approx(3.0)
    assert snap.cvd_300s == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_polymarket_transient_404_not_blacklisted() -> None:
    cur_epoch = (int(time.time()) // 300) * 300
    calls = {"book": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "events" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "slug": f"btc-updown-5m-{cur_epoch}",
                        "eventMetadata": {"priceToBeat": "61000.0"},
                        "markets": [
                            {
                                "clobTokenIds": json.dumps(["up_live", "dn_live"]),
                                "outcomes": json.dumps(["Up", "Down"]),
                            }
                        ],
                    }
                ],
            )
        if "/book" in str(request.url):
            calls["book"] += 1
            if calls["book"] <= 2:
                return httpx.Response(404, json={"error": "Transient"})
            return httpx.Response(
                200,
                json={"bids": [{"price": "0.50", "size": "100"}], "asks": [{"price": "0.52", "size": "100"}]},
            )
        return httpx.Response(404)

    feed = PolymarketFeed()
    feed._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        # 1st refresh gets 404 -> must NOT permanently expire active epoch
        snap1 = await feed.refresh_epoch(cur_epoch)
        assert snap1.status != "EXPIRED"
        # 2nd refresh gets 200 -> recovers to ACTIVE
        snap2 = await feed.refresh_epoch(cur_epoch)
        assert snap2.status == "ACTIVE"
        assert snap2.up_best_ask == pytest.approx(0.52)
    finally:
        await feed._client.aclose()
        feed._client = None


@pytest.mark.asyncio
async def test_bounded_feed_stop_completes_quickly() -> None:
    bf = BinanceFeed()
    pf = PolymarketFeed()

    async def stubborn_task() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            # Simulate non-cooperative task ignoring quick exit? Wait: catch only if needed,
            # here test normal cancellation + timeout safety
            await asyncio.sleep(0.01)

    bf._tasks = [asyncio.create_task(stubborn_task())]
    pf._tasks = [asyncio.create_task(stubborn_task())]
    t0 = time.monotonic()
    await bf.stop()
    await pf.stop()
    assert (time.monotonic() - t0) < 2.0


def test_500ms_clock_skew_and_cvd_blend_scale_parity() -> None:
    from app.models import KlineBar
    from app.quant.features import FeatureExtractor

    feed = BinanceFeed()
    now_ms = int(time.time() * 1000)
    # 1200ms clock skew (>500ms threshold, <5000ms legacy threshold) must now adjust offset
    for i in range(4):
        feed._handle_spot_message(
            json.dumps(
                {
                    "stream": "btcusdt@aggTrade",
                    "data": {"e": "aggTrade", "p": "60100.0", "q": "2.0", "T": now_ms - 1200 + i * 50, "m": False},
                }
            )
        )
    assert feed._exchange_offset_ms > 500

    # Futures gross flow = 8.0 vs Spot gross flow = 8.0 -> blend_scale = (8 + 0.25*8)/8 = 1.25
    feed._handle_futures_message(
        json.dumps(
            {
                "stream": "btcusdt@aggTrade",
                "data": {"e": "aggTrade", "p": "60102.0", "q": "8.0", "T": now_ms - 1200, "m": False},
            }
        )
    )
    snap = feed.get_snapshot(now_ms=now_ms)
    assert snap.cvd_blend_scale == pytest.approx(1.25, abs=1e-3)

    # Verify FeatureExtractor scales live blended CVD by cvd_blend_scale vs Spot-only MAD
    epoch = (now_ms // 1000 // 300) * 300
    k1 = [
        KlineBar(
            open_time_ms=epoch * 1000 - (25 - j) * 60_000,
            open=60000.0 + j,
            high=60020.0 + j,
            low=59990.0 + j,
            close=60010.0 + j,
            volume=50.0,
            close_time_ms=epoch * 1000 - (25 - j) * 60_000 + 59_999,
            taker_buy_base_vol=30.0,
            is_closed=True,
        )
        for j in range(25)
    ]
    snap_spot = snap.model_copy(update={"klines_1m": k1, "cvd_60s": 10.0, "cvd_blend_scale": 1.0, "futures_connected": False})
    snap_blended = snap.model_copy(update={"klines_1m": k1, "cvd_60s": 20.0, "cvd_blend_scale": 2.0, "futures_connected": True})
    ext = FeatureExtractor()
    fv_spot = ext.compute(snap_spot, strike=60000.0, now_sec=now_ms / 1000.0)
    fv_blended = ext.compute(snap_blended, strike=60000.0, now_sec=now_ms / 1000.0)
    assert fv_spot.cvd_zscore_60s == pytest.approx(fv_blended.cvd_zscore_60s, abs=1e-4)
