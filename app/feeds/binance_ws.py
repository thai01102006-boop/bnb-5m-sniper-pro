from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import deque
from typing import Any, Deque, Optional

import httpx
import websockets

from app.config import FeedConfig
from app.models import BinanceSnapshot, KlineBar

logger = logging.getLogger(__name__)


def parse_rest_kline(raw: list[Any], is_closed: bool = True) -> KlineBar:
    """Parse a Binance REST kline array into a KlineBar."""
    return KlineBar(
        open_time_ms=int(raw[0]),
        open=float(raw[1]),
        high=float(raw[2]),
        low=float(raw[3]),
        close=float(raw[4]),
        volume=float(raw[5]),
        close_time_ms=int(raw[6]),
        taker_buy_base_vol=float(raw[9]) if len(raw) > 9 else 0.0,
        is_closed=is_closed,
    )


def parse_gateio_klines(raw_rows: list[Any], now_ms: int) -> list[KlineBar]:
    """Parse Gate.io 1m candlesticks ([ts_sec, quote_vol, close, high, low, open, base_vol, ...])."""
    by_ot: dict[int, KlineBar] = {}
    for row in raw_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 7:
            continue
        ot = int(float(row[0])) * 1000
        ct = ot + 59_999
        bv = max(0.0, float(row[6]))
        by_ot[ot] = KlineBar(
            open_time_ms=ot,
            open=float(row[5]),
            high=float(row[3]),
            low=float(row[4]),
            close=float(row[2]),
            volume=bv,
            close_time_ms=ct,
            taker_buy_base_vol=0.5 * bv,
            is_closed=(ct <= now_ms),
        )
    return [by_ot[k] for k in sorted(by_ot.keys())]


def parse_okx_klines(raw_rows: list[Any], now_ms: int) -> list[KlineBar]:
    """Parse OKX 1m candles ([ts_ms, open, high, low, close, vol, ...], newest-first)."""
    by_ot: dict[int, KlineBar] = {}
    for row in raw_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 6:
            continue
        ot = int(row[0])
        ct = ot + 59_999
        bv = max(0.0, float(row[5]))
        by_ot[ot] = KlineBar(
            open_time_ms=ot,
            open=float(row[1]),
            high=float(row[2]),
            low=float(row[3]),
            close=float(row[4]),
            volume=bv,
            close_time_ms=ct,
            taker_buy_base_vol=0.5 * bv,
            is_closed=(ct <= now_ms),
        )
    return [by_ot[k] for k in sorted(by_ot.keys())]


def parse_mexc_klines(raw_rows: list[Any], now_ms: int) -> list[KlineBar]:
    """Parse MEXC 1m klines ([open_ms, open, high, low, close, vol, close_ms, quote_vol])."""
    by_ot: dict[int, KlineBar] = {}
    for row in raw_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 7:
            continue
        ot = int(row[0])
        ct = int(row[6]) if int(row[6]) > ot else (ot + 59_999)
        bv = max(0.0, float(row[5]))
        by_ot[ot] = KlineBar(
            open_time_ms=ot,
            open=float(row[1]),
            high=float(row[2]),
            low=float(row[3]),
            close=float(row[4]),
            volume=bv,
            close_time_ms=ct,
            taker_buy_base_vol=0.5 * bv,
            is_closed=(ct <= now_ms),
        )
    return [by_ot[k] for k in sorted(by_ot.keys())]


def synthesize_htf_bars(bars_1m: list[KlineBar], step_min: int, maxlen: int = 60) -> list[KlineBar]:
    """Aggregate 1m KlineBars into 5m/15m KlineBars when direct HTF REST endpoints are unavailable."""
    tf_ms = step_min * 60_000
    buckets: dict[int, list[KlineBar]] = {}
    for b in bars_1m:
        key = (b.open_time_ms // tf_ms) * tf_ms
        buckets.setdefault(key, []).append(b)
    out: list[KlineBar] = []
    for key in sorted(buckets.keys())[-maxlen:]:
        grp = buckets[key]
        out.append(
            KlineBar(
                open_time_ms=key,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
                close_time_ms=key + tf_ms - 1,
                taker_buy_base_vol=sum(x.taker_buy_base_vol for x in grp),
                is_closed=all(x.is_closed for x in grp) and len(grp) == step_min,
            )
        )
    return out


def compute_obi(bids: list[list[Any]], asks: list[list[Any]], depth: int = 20) -> float:
    """Compute distance-decayed top-N orderbook imbalance in [-1, 1] (w_i = 1/(i+1))."""
    n = max(1, int(depth))
    bid_vol = sum(float(level[1]) / (i + 1) for i, level in enumerate(bids[:n])) if bids else 0.0
    ask_vol = sum(float(level[1]) / (i + 1) for i, level in enumerate(asks[:n])) if asks else 0.0
    denom = bid_vol + ask_vol
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, (bid_vol - ask_vol) / denom))


def compute_obi5(bids: list[list[Any]], asks: list[list[Any]]) -> float:
    """Compute distance-decayed top-5 orderbook imbalance in [-1, 1] (w_i = 1/(i+1))."""
    return compute_obi(bids, asks, depth=5)


def _price_at_or_before(history: Deque[tuple[int, float]], target_ms: int) -> Optional[float]:
    if not history:
        return None
    candidate: Optional[float] = None
    for ts, price in history:
        if ts <= target_ms:
            candidate = price
        else:
            break
    if candidate is None:
        candidate = history[0][1]
    return candidate


def compute_lead_lag(
    spot_history: Deque[tuple[int, float]],
    fut_history: Deque[tuple[int, float]],
    now_ms: int,
    window_ms: int = 10_000,
) -> float:
    """Futures 10s log-return minus Spot 10s log-return."""
    if not spot_history or not fut_history:
        return 0.0
    s_now = spot_history[-1][1]
    f_now = fut_history[-1][1]
    s_prev = _price_at_or_before(spot_history, now_ms - window_ms)
    f_prev = _price_at_or_before(fut_history, now_ms - window_ms)
    if not s_prev or not f_prev or s_now <= 0 or f_now <= 0 or s_prev <= 0 or f_prev <= 0:
        return 0.0
    return math.log(f_now / f_prev) - math.log(s_now / s_prev)


class BinanceFeed:
    """Async dual Spot + USDT-M Futures Binance feed with REST backfill & fallback."""

    def __init__(self, config: Optional[FeedConfig] = None) -> None:
        self.config = config or FeedConfig()
        self._running = False
        self._tasks: list[asyncio.Task[Any]] = []
        self._client: Optional[httpx.AsyncClient] = None

        self._spot_price: float = 0.0
        self._futures_price: float = 0.0
        self._futures_mark: float = 0.0
        self._binance_index: float = 0.0
        self._funding_rate: float = 0.0
        self._spot_obi5: float = 0.0
        self._fut_obi5: float = 0.0
        self._spot_obi20: float = 0.0
        self._fut_obi20: float = 0.0

        self._spot_connected: bool = False
        self._futures_connected: bool = False
        self._last_spot_ms: int = 0
        self._last_fut_ms: int = 0
        self._last_mark_ms: int = 0
        self._last_htf_refresh_ms: int = 0
        self._last_backfill_attempt_ms: int = 0
        self._last_spot_depth_ms: int = 0
        self._last_fut_depth_ms: int = 0
        self._last_fut_agg_ms: int = 0

        self._offset_samples: Deque[int] = deque(maxlen=20)
        self._exchange_offset_ms: int = 0

        self._spot_trades: Deque[tuple[int, float]] = deque(maxlen=120_000)
        self._fut_trades: Deque[tuple[int, float]] = deque(maxlen=120_000)
        self._spot_price_hist: Deque[tuple[int, float]] = deque(maxlen=5_000)
        self._fut_price_hist: Deque[tuple[int, float]] = deque(maxlen=5_000)
        self._basis_hist: Deque[tuple[int, float]] = deque(maxlen=2_000)

        self._klines_1m: list[KlineBar] = []
        self._klines_5m: list[KlineBar] = []
        self._klines_15m: list[KlineBar] = []
        self._fut_klines_1m: list[KlineBar] = []
        self._index_klines_1m: list[KlineBar] = []
        primary_spot = self.config.binance_spot_rest.rstrip("/")
        mirrors = [
            primary_spot,
            "https://data-api.binance.vision",
            "https://api1.binance.com",
            "https://api4.binance.com",
        ]
        self._spot_rest_mirrors: list[str] = list(dict.fromkeys(mirrors))
        self._active_spot_rest: str = primary_spot
        self._backfill_status: dict[str, Any] = {
            "source": "none",
            "k1": 0,
            "k5": 0,
            "k15": 0,
            "fut": 0,
            "idx": 0,
            "errors": [],
        }

    def get_backfill_status(self) -> dict[str, Any]:
        return {
            "source": self._backfill_status.get("source", "none"),
            "k1": len(self._klines_1m),
            "k5": len(self._klines_5m),
            "k15": len(self._klines_15m),
            "fut": len(self._fut_klines_1m),
            "idx": len(self._index_klines_1m),
            "errors": list(self._backfill_status.get("errors", [])),
        }

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._client = httpx.AsyncClient(timeout=self.config.http_timeout_sec)
        try:
            await self.backfill()
        except Exception as exc:
            logger.warning("Initial Binance backfill failed (will retry in fallback loop): %s", exc)
        self._tasks = [
            asyncio.create_task(self._spot_ws_loop(), name="binance-spot-ws"),
            asyncio.create_task(self._futures_ws_loop(), name="binance-fut-ws"),
            asyncio.create_task(self._rest_fallback_loop(), name="binance-rest-fallback"),
        ]

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._tasks, return_exceptions=True),
                    timeout=2.5,
                )
            except (asyncio.TimeoutError, TimeoutError):
                logger.warning("BinanceFeed tasks did not finish within 2.5s; continuing shutdown")
            self._tasks.clear()
        if self._client is not None:
            try:
                await asyncio.wait_for(self._client.aclose(), timeout=1.5)
            except (asyncio.TimeoutError, TimeoutError):
                pass
            self._client = None

    async def _get_spot_ok(
        self,
        client: httpx.AsyncClient,
        path: str,
        params: dict[str, Any],
        errors_out: Optional[list[str]] = None,
    ) -> Optional[httpx.Response]:
        """GET Binance Spot REST endpoint with automatic fallback to public market-data mirrors (e.g. HTTP 451)."""
        candidates = [self._active_spot_rest] + [
            m for m in self._spot_rest_mirrors if m != self._active_spot_rest
        ]
        for base in candidates:
            try:
                resp = await client.get(f"{base}{path}", params=params)
                if resp.status_code == 200:
                    if base != self._active_spot_rest:
                        logger.warning("Switched Binance Spot REST mirror to %s (fallback OK)", base)
                        self._active_spot_rest = base
                    return resp
                if errors_out is not None:
                    errors_out.append(f"{base}:{resp.status_code}")
            except Exception as exc:
                if errors_out is not None:
                    errors_out.append(f"{base}:{type(exc).__name__}")
                continue
        return None

    def _merge_historical_bars(self, attr: str, hist_bars: list[KlineBar], maxlen: int) -> None:
        if not hist_bars:
            return
        existing = list(getattr(self, attr))
        merged = list(hist_bars[-maxlen:])
        setattr(self, attr, merged)
        for cur in existing:
            self._upsert_kline(getattr(self, attr), cur, maxlen)

    async def _backfill_via_binance_ws_api(
        self, limit: int, now_ms: int, errors_out: list[str]
    ) -> bool:
        """Tier 2 backfill via Binance WebSocket API v3 (exact Spot OHLCV + taker_buy_base_vol)."""
        ws_url = "wss://ws-api.binance.com:443/ws-api/v3"
        try:
            async with websockets.connect(
                ws_url, open_timeout=5.0, close_timeout=1.5
            ) as ws:
                reqs = [
                    ("k1", "1m", min(limit, 600), "_klines_1m", limit),
                    ("k5", "5m", min(limit, 60), "_klines_5m", 60),
                    ("k15", "15m", min(limit, 60), "_klines_15m", 60),
                ]
                for rid, iv, lim, attr, maxlen in reqs:
                    payload = {
                        "id": rid,
                        "method": "klines",
                        "params": {"symbol": "BNBUSDT", "interval": iv, "limit": lim},
                    }
                    await ws.send(json.dumps(payload))
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    msg = json.loads(raw)
                    if msg.get("status") == 200 and isinstance(msg.get("result"), list):
                        bars = [
                            parse_rest_kline(r, is_closed=(int(r[6]) <= now_ms))
                            for r in msg["result"]
                        ]
                        self._merge_historical_bars(attr, bars, maxlen)
                    else:
                        errors_out.append(f"ws-api:{rid}:{msg.get('status')}")
            return len(self._klines_1m) >= 60
        except Exception as exc:
            errors_out.append(f"ws-api:{type(exc).__name__}")
            return False

    async def _backfill_via_alt_spot_rest(
        self, client: httpx.AsyncClient, limit: int, now_ms: int, errors_out: list[str]
    ) -> Optional[str]:
        """Tier 3 backfill from global public CEX Spot REST APIs (Gate.io -> OKX -> MEXC)."""
        attempts = [
            (
                "gateio",
                "https://api.gateio.ws/api/v4/spot/candlesticks",
                {"currency_pair": "BNB_USDT", "interval": "1m", "limit": min(limit, 600)},
                lambda payload: parse_gateio_klines(payload if isinstance(payload, list) else [], now_ms),
            ),
            (
                "okx",
                "https://www.okx.com/api/v5/market/candles",
                {"instId": "BNB-USDT", "bar": "1m", "limit": 300},
                lambda payload: parse_okx_klines(payload.get("data", []) if isinstance(payload, dict) else [], now_ms),
            ),
            (
                "mexc",
                "https://api.mexc.com/api/v3/klines",
                {"symbol": "BNBUSDT", "interval": "1m", "limit": min(limit, 500)},
                lambda payload: parse_mexc_klines(payload if isinstance(payload, list) else [], now_ms),
            ),
        ]
        for venue, url, params, parser in attempts:
            try:
                resp = await client.get(url, params=params)
                if resp.status_code != 200:
                    errors_out.append(f"{venue}:{resp.status_code}")
                    continue
                bars = parser(resp.json())
                if len(bars) >= 60:
                    self._merge_historical_bars("_klines_1m", bars, limit)
                    self._merge_historical_bars("_klines_5m", synthesize_htf_bars(self._klines_1m, 5, 60), 60)
                    self._merge_historical_bars("_klines_15m", synthesize_htf_bars(self._klines_1m, 15, 60), 60)
                    return venue
                errors_out.append(f"{venue}:short({len(bars)})")
            except Exception as exc:
                errors_out.append(f"{venue}:{type(exc).__name__}")
        return None

    async def backfill(self) -> None:
        """Fetch trailing 1m/5m/15m klines with Binance WS-API & CEX fallbacks + Futures/Index."""
        client = self._client or httpx.AsyncClient(timeout=self.config.http_timeout_sec)
        own_client = self._client is None
        errors: list[str] = []
        source = "none"
        try:
            self._last_backfill_attempt_ms = int(time.time() * 1000)
            limit = self.config.kline_backfill_limit
            fut_base = self.config.binance_futures_rest.rstrip("/")

            k1_req = self._get_spot_ok(
                client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "1m", "limit": limit}, errors_out=errors
            )
            k5_req = self._get_spot_ok(
                client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "5m", "limit": min(limit, 60)}
            )
            k15_req = self._get_spot_ok(
                client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "15m", "limit": min(limit, 60)}
            )
            prem_req = client.get(
                f"{fut_base}/fapi/v1/premiumIndex",
                params={"symbol": "BNBUSDT"},
            )
            sdepth_req = self._get_spot_ok(
                client, "/api/v3/depth", {"symbol": "BNBUSDT", "limit": 20}
            )
            fdepth_req = client.get(
                f"{fut_base}/fapi/v1/depth",
                params={"symbol": "BNBUSDT", "limit": 20},
            )
            fut_k1_req = client.get(
                f"{fut_base}/fapi/v1/klines",
                params={"symbol": "BNBUSDT", "interval": "1m", "limit": limit},
            )
            idx_k1_req = client.get(
                f"{fut_base}/fapi/v1/indexPriceKlines",
                params={"pair": "BNBUSDT", "interval": "1m", "limit": limit},
            )

            resps = await asyncio.gather(
                k1_req,
                k5_req,
                k15_req,
                prem_req,
                sdepth_req,
                fdepth_req,
                fut_k1_req,
                idx_k1_req,
                return_exceptions=True,
            )
            now_ms = int(time.time() * 1000)

            for idx, target_attr, maxlen in [
                (0, "_klines_1m", limit),
                (1, "_klines_5m", 60),
                (2, "_klines_15m", 60),
            ]:
                r = resps[idx]
                if isinstance(r, httpx.Response) and r.status_code == 200:
                    raw_bars = r.json()
                    bars = [
                        parse_rest_kline(row, is_closed=(int(row[6]) <= now_ms))
                        for row in raw_bars
                    ]
                    self._merge_historical_bars(target_attr, bars, maxlen)
            if len(self._klines_1m) >= 60:
                source = self._active_spot_rest
            else:
                if await self._backfill_via_binance_ws_api(limit, now_ms, errors):
                    source = "binance_ws_api"
                else:
                    alt_venue = await self._backfill_via_alt_spot_rest(client, limit, now_ms, errors)
                    if alt_venue:
                        source = alt_venue

            fut_k1_resp = resps[6]
            if isinstance(fut_k1_resp, httpx.Response) and fut_k1_resp.status_code == 200:
                fbars = [
                    parse_rest_kline(row, is_closed=(int(row[6]) <= now_ms))
                    for row in fut_k1_resp.json()
                ]
                self._merge_historical_bars("_fut_klines_1m", fbars, limit)
            elif isinstance(fut_k1_resp, httpx.Response):
                errors.append(f"fapi:{fut_k1_resp.status_code}")
            elif isinstance(fut_k1_resp, Exception):
                errors.append(f"fapi:{type(fut_k1_resp).__name__}")

            idx_k1_resp = resps[7]
            if isinstance(idx_k1_resp, httpx.Response) and idx_k1_resp.status_code == 200:
                ibars = [
                    parse_rest_kline(row, is_closed=(int(row[6]) <= now_ms))
                    for row in idx_k1_resp.json()
                ]
                self._merge_historical_bars("_index_klines_1m", ibars, limit)

            self._backfill_status = {
                "source": source,
                "k1": len(self._klines_1m),
                "k5": len(self._klines_5m),
                "k15": len(self._klines_15m),
                "fut": len(self._fut_klines_1m),
                "idx": len(self._index_klines_1m),
                "errors": errors[:12],
            }
            if source != self.config.binance_spot_rest.rstrip("/") or len(self._klines_1m) < 60:
                logger.warning("Binance backfill status: %s", self._backfill_status)

            if self._klines_1m and self._spot_price <= 0:
                self._spot_price = self._klines_1m[-1].close
                self._spot_price_hist.append((now_ms, self._spot_price))
                self._last_spot_ms = now_ms

            prem = resps[3]
            if isinstance(prem, httpx.Response) and prem.status_code == 200:
                pdata = prem.json()
                self._futures_mark = float(pdata.get("markPrice", 0.0))
                self._binance_index = float(pdata.get("indexPrice", 0.0))
                self._funding_rate = float(pdata.get("lastFundingRate", 0.0))
                if self._futures_price <= 0:
                    self._futures_price = self._futures_mark
                if self._futures_price > 0:
                    self._fut_price_hist.append((now_ms, self._futures_price))
                self._last_mark_ms = now_ms
                self._last_fut_ms = now_ms

            sdepth = resps[4]
            if isinstance(sdepth, httpx.Response) and sdepth.status_code == 200:
                sd = sdepth.json()
                self._spot_obi5 = compute_obi5(sd.get("bids", []), sd.get("asks", []))
                self._last_spot_depth_ms = now_ms

            fdepth = resps[5]
            if isinstance(fdepth, httpx.Response) and fdepth.status_code == 200:
                fd = fdepth.json()
                self._fut_obi5 = compute_obi5(fd.get("bids", []), fd.get("asks", []))
                self._last_fut_depth_ms = now_ms
        finally:
            if own_client:
                await client.aclose()

    async def _rest_poll_once(self) -> None:
        if self._client is None:
            return
        fut_base = self.config.binance_futures_rest.rstrip("/")
        now_ms = int(time.time() * 1000)

        ticker_req = self._get_spot_ok(
            self._client, "/api/v3/ticker/price", {"symbol": "BNBUSDT"}
        )
        prem_req = self._client.get(
            f"{fut_base}/fapi/v1/premiumIndex", params={"symbol": "BNBUSDT"}
        )
        k1_req = self._get_spot_ok(
            self._client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "1m", "limit": 5}
        )
        k5_req = self._get_spot_ok(
            self._client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "5m", "limit": 3}
        )
        k15_req = self._get_spot_ok(
            self._client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "15m", "limit": 3}
        )
        fut_k1_req = self._client.get(
            f"{fut_base}/fapi/v1/klines",
            params={"symbol": "BNBUSDT", "interval": "1m", "limit": 5},
        )
        idx_k1_req = self._client.get(
            f"{fut_base}/fapi/v1/indexPriceKlines",
            params={"pair": "BNBUSDT", "interval": "1m", "limit": 5},
        )
        reqs: list[Any] = [ticker_req, prem_req, k1_req, k5_req, k15_req, fut_k1_req, idx_k1_req]
        depth_idx: Optional[int] = None
        if not self._spot_connected:
            depth_idx = len(reqs)
            reqs.append(
                self._get_spot_ok(
                    self._client, "/api/v3/depth", {"symbol": "BNBUSDT", "limit": 5}
                )
            )

        resps = await asyncio.gather(*reqs, return_exceptions=True)
        if isinstance(resps[0], httpx.Response) and resps[0].status_code == 200:
            price = float(resps[0].json()["price"])
            self._spot_price = price
            self._spot_price_hist.append((now_ms, price))
            self._last_spot_ms = now_ms

        if depth_idx is not None and len(resps) > depth_idx and isinstance(resps[depth_idx], httpx.Response) and resps[depth_idx].status_code == 200:
            sd = resps[depth_idx].json()
            raw_obi = compute_obi5(sd.get("bids", []), sd.get("asks", []))
            self._spot_obi5 = self._smooth_obi(
                self._spot_obi5, self._last_spot_depth_ms, raw_obi, now_ms
            )
            self._last_spot_depth_ms = now_ms

        if isinstance(resps[1], httpx.Response) and resps[1].status_code == 200:
            pdata = resps[1].json()
            self._futures_mark = float(pdata.get("markPrice", self._futures_mark))
            self._binance_index = float(pdata.get("indexPrice", self._binance_index))
            self._funding_rate = float(pdata.get("lastFundingRate", self._funding_rate))
            if not self._futures_connected and self._futures_mark > 0:
                self._futures_price = self._futures_mark
                self._fut_price_hist.append((now_ms, self._futures_price))
            self._roll_index_bar(self._binance_index, now_ms)
            self._last_mark_ms = now_ms
            self._last_fut_ms = now_ms

        for idx, attr, maxlen in [
            (2, "_klines_1m", self.config.kline_backfill_limit),
            (3, "_klines_5m", 60),
            (4, "_klines_15m", 60),
            (5, "_fut_klines_1m", self.config.kline_backfill_limit),
            (6, "_index_klines_1m", self.config.kline_backfill_limit),
        ]:
            r = resps[idx]
            if isinstance(r, httpx.Response) and r.status_code == 200:
                for row in r.json():
                    bar = parse_rest_kline(row, is_closed=(int(row[6]) <= now_ms))
                    self._upsert_kline(getattr(self, attr), bar, maxlen)

    async def _rest_fallback_loop(self) -> None:
        while self._running:
            try:
                now_ms = int(time.time() * 1000)
                min_hist = min(self.config.kline_backfill_limit, 485)
                hist_incomplete = (
                    len(self._klines_1m) < min_hist
                    and (now_ms - self._last_backfill_attempt_ms) >= 30_000
                )
                need_poll = (
                    not self._spot_connected
                    or not self._futures_connected
                    or (now_ms - min(self._last_spot_ms, self._last_fut_ms) > 2000)
                    or len(self._klines_1m) < 20
                )
                if need_poll or hist_incomplete:
                    if len(self._klines_1m) < 20 or hist_incomplete:
                        await self.backfill()
                    else:
                        await self._rest_poll_once()
                else:
                    # Periodically refresh 5m/15m partial klines gently
                    await self._refresh_higher_tf_bars()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Binance REST fallback error: %s", exc)
            await asyncio.sleep(self.config.rest_poll_interval_sec)

    async def _refresh_higher_tf_bars(self) -> None:
        if self._client is None:
            return
        fut_base = self.config.binance_futures_rest.rstrip("/")
        now_ms = int(time.time() * 1000)

        reqs: list[Any] = [
            self._get_spot_ok(
                self._client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "1m", "limit": 2}
            ),
            self._client.get(
                f"{fut_base}/fapi/v1/klines",
                params={"symbol": "BNBUSDT", "interval": "1m", "limit": 2},
            ),
            self._client.get(
                f"{fut_base}/fapi/v1/indexPriceKlines",
                params={"pair": "BNBUSDT", "interval": "1m", "limit": 2},
            ),
        ]
        fetch_prem = (now_ms - self._last_mark_ms) > 1500
        prem_idx: Optional[int] = None
        if fetch_prem:
            prem_idx = len(reqs)
            reqs.append(
                self._client.get(
                    f"{fut_base}/fapi/v1/premiumIndex",
                    params={"symbol": "BNBUSDT"},
                )
            )
        fetch_htf = (now_ms - self._last_htf_refresh_ms) >= 10_000
        htf_idx: Optional[int] = None
        if fetch_htf:
            htf_idx = len(reqs)
            reqs.append(
                self._get_spot_ok(
                    self._client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "5m", "limit": 2}
                )
            )
            reqs.append(
                self._get_spot_ok(
                    self._client, "/api/v3/klines", {"symbol": "BNBUSDT", "interval": "15m", "limit": 2}
                )
            )

        resps = await asyncio.gather(*reqs, return_exceptions=True)

        for r_idx, attr in [(0, "_klines_1m"), (1, "_fut_klines_1m"), (2, "_index_klines_1m")]:
            r = resps[r_idx]
            if isinstance(r, httpx.Response) and r.status_code == 200:
                for row in r.json():
                    bar = parse_rest_kline(row, is_closed=(int(row[6]) <= now_ms))
                    self._upsert_kline(getattr(self, attr), bar, self.config.kline_backfill_limit)

        if prem_idx is not None:
            r_prem = resps[prem_idx]
            if isinstance(r_prem, httpx.Response) and r_prem.status_code == 200:
                pdata = r_prem.json()
                self._futures_mark = float(pdata.get("markPrice", self._futures_mark))
                self._binance_index = float(pdata.get("indexPrice", self._binance_index))
                self._funding_rate = float(pdata.get("lastFundingRate", self._funding_rate))
                if self._futures_mark > 0:
                    self._futures_price = self._futures_mark
                    self._fut_price_hist.append((now_ms, self._futures_price))
                self._roll_index_bar(self._binance_index, now_ms)
                self._last_mark_ms = now_ms
                self._last_fut_ms = now_ms

        if htf_idx is not None:
            self._last_htf_refresh_ms = now_ms
            for offset, attr in [(0, "_klines_5m"), (1, "_klines_15m")]:
                r = resps[htf_idx + offset]
                if isinstance(r, httpx.Response) and r.status_code == 200:
                    for row in r.json():
                        bar = parse_rest_kline(row, is_closed=(int(row[6]) <= now_ms))
                        self._upsert_kline(getattr(self, attr), bar, 60)

    @staticmethod
    def _upsert_kline(bars: list[KlineBar], bar: KlineBar, maxlen: int) -> None:
        if bars and bars[-1].open_time_ms == bar.open_time_ms:
            bars[-1] = bar
        elif not bars or bar.open_time_ms > bars[-1].open_time_ms:
            bars.append(bar)
            if len(bars) > maxlen:
                del bars[: len(bars) - maxlen]
        else:
            for i, existing in enumerate(bars):
                if existing.open_time_ms == bar.open_time_ms:
                    bars[i] = bar
                    break

    def _roll_synthetic_higher_tf(self, k1: KlineBar) -> None:
        """Update live 5m and 15m current bars immediately from 1m ticks."""
        for tf_ms, attr, maxlen in [(300_000, "_klines_5m", 60), (900_000, "_klines_15m", 60)]:
            bars: list[KlineBar] = getattr(self, attr)
            bucket_open = (k1.open_time_ms // tf_ms) * tf_ms
            bucket_close = bucket_open + tf_ms - 1
            if bars and bars[-1].open_time_ms == bucket_open:
                cur = bars[-1]
                bars[-1] = KlineBar(
                    open_time_ms=bucket_open,
                    open=cur.open,
                    high=max(cur.high, k1.high),
                    low=min(cur.low, k1.low),
                    close=k1.close,
                    volume=cur.volume,  # exact volume kept by periodic REST sync
                    close_time_ms=bucket_close,
                    taker_buy_base_vol=cur.taker_buy_base_vol,
                    is_closed=False,
                )
            elif not bars or bucket_open > bars[-1].open_time_ms:
                if bars:
                    bars[-1] = bars[-1].model_copy(update={"is_closed": True})
                bars.append(
                    KlineBar(
                        open_time_ms=bucket_open,
                        open=k1.open,
                        high=k1.high,
                        low=k1.low,
                        close=k1.close,
                        volume=k1.volume,
                        close_time_ms=bucket_close,
                        taker_buy_base_vol=k1.taker_buy_base_vol,
                        is_closed=False,
                    )
                )
                if len(bars) > maxlen:
                    del bars[: len(bars) - maxlen]

    async def _spot_ws_loop(self) -> None:
        url = (
            f"{self.config.binance_spot_ws}"
            "?streams=bnbusdt@aggTrade/bnbusdt@bookTicker/bnbusdt@depth20@100ms/bnbusdt@kline_1m/bnbusdt@kline_5m"
        )
        backoff = 1.0
        while self._running:
            try:
                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=1.5,
                    open_timeout=5.0,
                ) as ws:
                    self._spot_connected = True
                    backoff = 1.0
                    async for raw in ws:
                        if not self._running:
                            break
                        self._handle_spot_message(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._spot_connected = False
                logger.warning("Binance Spot WS error: %s (reconnecting in %.1fs)", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)

    def _roll_index_bar(self, index_px: float, ts_ms: int) -> None:
        if index_px <= 0:
            return
        bucket_open = (ts_ms // 60_000) * 60_000
        bucket_close = bucket_open + 59_999
        bars = self._index_klines_1m
        if bars and bars[-1].open_time_ms == bucket_open:
            cur = bars[-1]
            bars[-1] = cur.model_copy(
                update={
                    "high": max(cur.high, index_px),
                    "low": min(cur.low, index_px),
                    "close": index_px,
                    "is_closed": False,
                }
            )
        elif not bars or bucket_open > bars[-1].open_time_ms:
            if bars and bars[-1].close_time_ms <= ts_ms:
                bars[-1] = bars[-1].model_copy(update={"is_closed": True})
            bars.append(
                KlineBar(
                    open_time_ms=bucket_open,
                    open=index_px,
                    high=index_px,
                    low=index_px,
                    close=index_px,
                    volume=0.0,
                    close_time_ms=bucket_close,
                    taker_buy_base_vol=0.0,
                    is_closed=False,
                )
            )
            maxlen = self.config.kline_backfill_limit
            if len(bars) > maxlen:
                del bars[: len(bars) - maxlen]

    async def _futures_ws_loop(self) -> None:
        url = (
            f"{self.config.binance_futures_ws}"
            "?streams=bnbusdt@aggTrade/bnbusdt@markPrice@1s/bnbusdt@depth20@100ms/bnbusdt@kline_1m"
        )
        backoff = 1.0
        while self._running:
            try:
                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=1.5,
                    open_timeout=5.0,
                ) as ws:
                    self._futures_connected = True
                    backoff = 1.0
                    async for raw in ws:
                        if not self._running:
                            break
                        self._handle_futures_message(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._futures_connected = False
                logger.warning("Binance Futures WS error: %s (reconnecting in %.1fs)", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)

    def _update_exchange_offset(self, now_ms: int, exchange_ts_ms: int) -> None:
        sample = now_ms - exchange_ts_ms
        self._offset_samples.append(sample)
        if abs(sample) <= 500:
            self._exchange_offset_ms = 0
            return
        if len(self._offset_samples) >= 3:
            recent = list(self._offset_samples)[-3:]
            if all(s > 500 for s in recent) or all(s < -500 for s in recent):
                sorted_recent = sorted(recent)
                self._exchange_offset_ms = int(sorted_recent[len(sorted_recent) // 2])

    @staticmethod
    def _smooth_obi(prev_val: float, prev_ms: int, raw_val: float, now_ms: int) -> float:
        if prev_ms <= 0:
            return raw_val
        dt_ms = max(100, min(5_000, now_ms - prev_ms))
        # ~2s EMA decay (tau = 500ms => alpha ~ 0.181 at 100ms updates)
        alpha = 1.0 - math.exp(-dt_ms / 500.0)
        return max(-1.0, min(1.0, alpha * raw_val + (1.0 - alpha) * prev_val))

    def _prune_trades(self, trades: Deque[tuple[int, float]], now_ms: int) -> None:
        cutoff = now_ms - 360_000
        off = self._exchange_offset_ms
        while trades and (trades[0][0] + off) < cutoff:
            trades.popleft()

    def spot_depth_age_ms(self, now_ms: Optional[int] = None) -> int:
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        return max(0, ts_ms - self._last_spot_depth_ms) if self._last_spot_depth_ms > 0 else 999_999

    def fut_agg_age_ms(self, now_ms: Optional[int] = None) -> int:
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        return max(0, ts_ms - self._last_fut_agg_ms) if self._last_fut_agg_ms > 0 else 999_999

    def _handle_spot_message(self, raw: str | bytes) -> None:
        msg = json.loads(raw)
        stream = msg.get("stream", "")
        data = msg.get("data", msg)
        now_ms = int(time.time() * 1000)

        if "aggTrade" in stream or data.get("e") == "aggTrade":
            price = float(data["p"])
            qty = float(data["q"])
            ts_ms = int(data.get("T", now_ms))
            if "T" in data:
                self._update_exchange_offset(now_ms, ts_ms)
            # m=True means buyer is maker -> taker SELL (-qty); m=False -> taker BUY (+qty)
            signed_qty = -qty if data.get("m", False) else qty
            self._spot_price = price
            self._last_spot_ms = now_ms
            self._spot_trades.append((ts_ms, signed_qty))
            self._spot_price_hist.append((now_ms, price))
            self._prune_trades(self._spot_trades, now_ms)

        elif "bookTicker" in stream or ("b" in data and "a" in data and "u" in data):
            bid_px = float(data["b"])
            ask_px = float(data["a"])
            if bid_px > 0 and ask_px > 0:
                if self._spot_price <= 0:
                    self._spot_price = 0.5 * (bid_px + ask_px)
                self._last_spot_ms = now_ms

        elif "depth" in stream or ("bids" in data and "asks" in data):
            bids_raw = data.get("bids", [])
            asks_raw = data.get("asks", [])
            raw_obi = compute_obi5(bids_raw, asks_raw)
            raw_obi20 = compute_obi(bids_raw, asks_raw, depth=20)
            self._spot_obi5 = self._smooth_obi(
                self._spot_obi5, self._last_spot_depth_ms, raw_obi, now_ms
            )
            self._spot_obi20 = self._smooth_obi(
                self._spot_obi20, self._last_spot_depth_ms, raw_obi20, now_ms
            )
            self._last_spot_depth_ms = now_ms
            self._last_spot_ms = now_ms

        elif "kline" in stream or data.get("e") == "kline":
            k = data["k"]
            interval = str(k.get("i", "1m"))
            bar = KlineBar(
                open_time_ms=int(k["t"]),
                open=float(k["o"]),
                high=float(k["h"]),
                low=float(k["l"]),
                close=float(k["c"]),
                volume=float(k["v"]),
                close_time_ms=int(k["T"]),
                taker_buy_base_vol=float(k.get("V", 0.0)),
                is_closed=bool(k.get("x", False)),
            )
            if interval == "5m" or stream.endswith("kline_5m"):
                self._upsert_kline(self._klines_5m, bar, 60)
            else:
                self._upsert_kline(self._klines_1m, bar, self.config.kline_backfill_limit)
                self._roll_synthetic_higher_tf(bar)
            self._spot_price = bar.close
            self._last_spot_ms = now_ms

    def _handle_futures_message(self, raw: str | bytes) -> None:
        msg = json.loads(raw)
        stream = msg.get("stream", "")
        data = msg.get("data", msg)
        now_ms = int(time.time() * 1000)

        if "aggTrade" in stream or data.get("e") == "aggTrade":
            price = float(data["p"])
            qty = float(data.get("q", 0.0))
            ts_ms = int(data.get("T", now_ms))
            if "T" in data:
                self._update_exchange_offset(now_ms, ts_ms)
            signed_qty = -qty if data.get("m", False) else qty
            self._futures_price = price
            self._fut_price_hist.append((now_ms, price))
            if qty > 0:
                self._fut_trades.append((ts_ms, signed_qty))
                self._prune_trades(self._fut_trades, now_ms)
            self._last_fut_agg_ms = now_ms
            self._last_fut_ms = now_ms

        elif "markPrice" in stream or data.get("e") == "markPriceUpdate":
            self._futures_mark = float(data["p"])
            self._binance_index = float(data.get("i", self._binance_index))
            self._funding_rate = float(data.get("r", self._funding_rate))
            if self._futures_price <= 0:
                self._futures_price = self._futures_mark
            if self._binance_index > 0 and self._futures_mark > 0:
                b_bps = ((self._futures_mark - self._binance_index) / self._binance_index) * 10_000.0
                self._basis_hist.append((now_ms, b_bps))
            self._roll_index_bar(self._binance_index, now_ms)
            self._last_mark_ms = now_ms
            self._last_fut_ms = now_ms

        elif "kline" in stream or data.get("e") == "kline":
            k = data["k"]
            bar = KlineBar(
                open_time_ms=int(k["t"]),
                open=float(k["o"]),
                high=float(k["h"]),
                low=float(k["l"]),
                close=float(k["c"]),
                volume=float(k["v"]),
                close_time_ms=int(k["T"]),
                taker_buy_base_vol=float(k.get("V", 0.0)),
                is_closed=bool(k.get("x", False)),
            )
            self._upsert_kline(self._fut_klines_1m, bar, self.config.kline_backfill_limit)
            self._futures_price = bar.close
            self._last_fut_ms = now_ms

        elif "depth" in stream or ("b" in data and "a" in data):
            bids = data.get("b", data.get("bids", []))
            asks = data.get("a", data.get("asks", []))
            raw_obi = compute_obi5(bids, asks)
            raw_obi20 = compute_obi(bids, asks, depth=20)
            self._fut_obi5 = self._smooth_obi(
                self._fut_obi5, self._last_fut_depth_ms, raw_obi, now_ms
            )
            self._fut_obi20 = self._smooth_obi(
                self._fut_obi20, self._last_fut_depth_ms, raw_obi20, now_ms
            )
            self._last_fut_depth_ms = now_ms
            self._last_fut_ms = now_ms

    def get_snapshot(self, now_ms: Optional[int] = None) -> BinanceSnapshot:
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        last_update = max(self._last_spot_ms, self._last_fut_ms)
        feed_age_ms = max(0, ts_ms - last_update) if last_update > 0 else 999_999

        off = self._exchange_offset_ms
        cut15 = ts_ms - 15_000
        cut60 = ts_ms - 60_000
        cut300 = (ts_ms // 300_000) * 300_000

        spot_15 = 0.0
        spot_60 = 0.0
        spot_300 = 0.0
        spot_gross_60 = 0.0
        for t_ms, sqty in self._spot_trades:
            adj_t = t_ms + off
            if adj_t >= cut300 and adj_t <= ts_ms + 5_000:
                spot_300 += sqty
            if adj_t >= cut60:
                spot_60 += sqty
                spot_gross_60 += abs(sqty)
                if adj_t >= cut15:
                    spot_15 += sqty

        fut_15 = 0.0
        fut_60 = 0.0
        fut_300 = 0.0
        fut_gross_60 = 0.0
        for t_ms, sqty in self._fut_trades:
            adj_t = t_ms + off
            if adj_t >= cut300 and adj_t <= ts_ms + 5_000:
                fut_300 += sqty
            if adj_t >= cut60:
                fut_60 += sqty
                fut_gross_60 += abs(sqty)
                if adj_t >= cut15:
                    fut_15 += sqty

        # Blend Spot + scaled Futures aggTrade signed flow (Futures ~3-4x Spot volume)
        cvd_15s = spot_15 + 0.25 * fut_15
        cvd_60s = spot_60 + 0.25 * fut_60
        cvd_300s = spot_300 + 0.25 * fut_300

        if spot_gross_60 > 1e-6 and fut_gross_60 > 1e-6:
            cvd_blend_scale = max(1.0, min(2.5, (spot_gross_60 + 0.25 * fut_gross_60) / spot_gross_60))
        elif self._futures_connected and (self._spot_trades or self._fut_trades):
            cvd_blend_scale = 1.75
        else:
            cvd_blend_scale = 1.0

        # Fallback to trailing 1m bar taker delta only if no aggTrade tape has populated yet
        if not self._spot_trades and not self._fut_trades and self._klines_1m:
            cvd_60s = self._klines_1m[-1].taker_delta
            cvd_blend_scale = 1.0

        spot_px = self._spot_price or (self._klines_1m[-1].close if self._klines_1m else 0.0)
        index_px = self._binance_index or spot_px
        fut_mark = self._futures_mark or self._futures_price or spot_px
        basis_bps = ((fut_mark - index_px) / index_px) * 10_000.0 if index_px > 0 else 0.0
        if index_px > 0 and fut_mark > 0:
            self._basis_hist.append((ts_ms, basis_bps))
        b_5 = _price_at_or_before(self._basis_hist, ts_ms - 5_000)
        b_15 = _price_at_or_before(self._basis_hist, ts_ms - 15_000)
        b_60 = _price_at_or_before(self._basis_hist, ts_ms - 60_000)
        basis_delta_5s = round(basis_bps - b_5, 4) if b_5 is not None else 0.0
        basis_delta_15s = round(basis_bps - b_15, 4) if b_15 is not None else 0.0
        basis_delta_60s = round(basis_bps - b_60, 4) if b_60 is not None else 0.0
        lead_lag_10s = compute_lead_lag(self._spot_price_hist, self._fut_price_hist, ts_ms, 10_000)

        denom15 = max(spot_gross_60 * 0.25, 1.0) if spot_gross_60 > 0 else 1.0
        taker_burst_15s = max(-5.0, min(5.0, (spot_15 + 0.25 * fut_15) / denom15)) if (self._spot_trades or self._fut_trades) else 0.0

        return BinanceSnapshot(
            ts_ms=ts_ms,
            spot_price=spot_px,
            futures_mark=fut_mark,
            binance_index=index_px,
            funding_rate=self._funding_rate,
            basis_bps=basis_bps,
            lead_lag_10s=lead_lag_10s,
            cvd_15s=cvd_15s,
            cvd_60s=cvd_60s,
            cvd_300s=cvd_300s,
            cvd_blend_scale=round(cvd_blend_scale, 4),
            spot_obi5=self._spot_obi5,
            fut_obi5=self._fut_obi5,
            spot_obi20=self._spot_obi20 or self._spot_obi5,
            fut_obi20=self._fut_obi20 or self._fut_obi5,
            basis_delta_5s=basis_delta_5s,
            basis_delta_15s=basis_delta_15s,
            basis_delta_60s=basis_delta_60s,
            spot_cvd_60s=round(spot_60, 4),
            fut_cvd_60s=round(fut_60, 4),
            taker_burst_15s=round(taker_burst_15s, 4),
            klines_1m=list(self._klines_1m),
            klines_5m=list(self._klines_5m),
            klines_15m=list(self._klines_15m),
            fut_klines_1m=list(self._fut_klines_1m),
            index_klines_1m=list(self._index_klines_1m),
            feed_age_ms=feed_age_ms,
            spot_connected=self._spot_connected,
            futures_connected=self._futures_connected,
        )
