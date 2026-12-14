from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Optional

import httpx
import websockets

from app.config import FeedConfig
from app.models import PolymarketSnapshot

logger = logging.getLogger(__name__)


def compute_taker_fee(price: float, fee_rate: float = 0.05) -> float:
    """Polymarket 5m binary market taker fee per share: fee(p) = fee_rate * p * (1 - p)."""
    p = max(0.0, min(1.0, float(price)))
    return fee_rate * p * (1.0 - p)


def parse_clob_book(book_json: dict[str, Any]) -> dict[str, Any]:
    """Parse Polymarket CLOB /book response, fixing reverse-sorted bids/asks.

    CLOB `/book` returns bids ASCENDING ($0.001 first) and asks DESCENDING ($0.999 first).
    Always compute best_bid = max(bids, key=price) and best_ask = min(asks, key=price).
    """
    raw_bids = book_json.get("bids", []) or []
    raw_asks = book_json.get("asks", []) or []

    bids: list[tuple[float, float]] = []
    for lvl in raw_bids:
        try:
            p = float(lvl["price"])
            s = float(lvl["size"])
            if s > 0:
                bids.append((p, s))
        except (KeyError, TypeError, ValueError):
            continue

    asks: list[tuple[float, float]] = []
    for lvl in raw_asks:
        try:
            p = float(lvl["price"])
            s = float(lvl["size"])
            if s > 0:
                asks.append((p, s))
        except (KeyError, TypeError, ValueError):
            continue

    best_bid = max((p for p, _ in bids), default=None)
    best_ask = min((p for p, _ in asks), default=None)

    # Top-5 levels nearest the touch for realistic liquidity depth in USDC
    bids_sorted = sorted(bids, key=lambda x: x[0], reverse=True)[:5]
    asks_sorted = sorted(asks, key=lambda x: x[0])[:5]
    depth_usdc = sum(p * s for p, s in bids_sorted) + sum(p * s for p, s in asks_sorted)

    mid: Optional[float] = None
    if best_bid is not None and best_ask is not None:
        mid = round((best_bid + best_ask) / 2.0, 4)
    elif best_bid is not None:
        mid = best_bid
    elif best_ask is not None:
        mid = best_ask

    tick_size = float(book_json.get("tick_size", 0.01) or 0.01)
    return {
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "depth_usdc": round(depth_usdc, 2),
        "tick_size": tick_size,
    }


def _parse_json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return []
    return []


def parse_gamma_event(payload: Any, epoch: int) -> dict[str, Any]:
    """Parse Gamma API /events?slug=bnb-updown-5m-{epoch} payload."""
    if isinstance(payload, list):
        if not payload:
            return {}
        ev = payload[0]
    elif isinstance(payload, dict):
        ev = payload
    else:
        return {}

    meta = ev.get("eventMetadata") or {}
    raw_ptb = meta.get("priceToBeat")
    price_to_beat: Optional[float] = None
    if raw_ptb is not None and raw_ptb != "":
        try:
            price_to_beat = float(raw_ptb)
        except (TypeError, ValueError):
            price_to_beat = None

    markets = ev.get("markets") or []
    up_token_id: Optional[str] = None
    down_token_id: Optional[str] = None

    if markets:
        m0 = markets[0]
        token_ids = _parse_json_list(m0.get("clobTokenIds"))
        outcomes = [o.strip().lower() for o in _parse_json_list(m0.get("outcomes"))]
        if len(token_ids) >= 2:
            if outcomes and len(outcomes) == len(token_ids):
                for tok, out in zip(token_ids, outcomes):
                    if out in ("up", "yes", "tăng"):
                        up_token_id = tok
                    elif out in ("down", "no", "giảm"):
                        down_token_id = tok
            if up_token_id is None:
                up_token_id = token_ids[0]
            if down_token_id is None:
                down_token_id = token_ids[1]

    return {
        "epoch": epoch,
        "slug": ev.get("slug") or f"bnb-updown-5m-{epoch}",
        "gamma_price_to_beat": price_to_beat,
        "up_token_id": up_token_id,
        "down_token_id": down_token_id,
    }


class PolymarketFeed:
    """Polymarket Gamma 5m discovery + CLOB WS & REST book feed with graceful fallbacks."""

    def __init__(self, config: Optional[FeedConfig] = None) -> None:
        self.config = config or FeedConfig()
        self._running = False
        self._client: Optional[httpx.AsyncClient] = None
        self._tasks: list[asyncio.Task[Any]] = []
        self._meta_cache: dict[int, dict[str, Any]] = {}
        self._book_cache: dict[str, dict[str, Any]] = {}
        self._expired_epochs: set[int] = set()
        self._404_counts: dict[int, int] = {}
        self._active_epoch: Optional[int] = None
        self._subscribed_tokens: tuple[Optional[str], Optional[str]] = (None, None)
        self._last_error: Optional[str] = None
        self._ws_connected: bool = False
        self._last_book_update_ms: dict[str, int] = {}

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._client = httpx.AsyncClient(timeout=self.config.http_timeout_sec)
        self._tasks = [
            asyncio.create_task(self._poll_loop(), name="polymarket-poll"),
            asyncio.create_task(self._clob_ws_loop(), name="polymarket-clob-ws"),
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
                logger.warning("PolymarketFeed tasks did not finish within 2.5s; continuing shutdown")
            self._tasks.clear()
        if self._client is not None:
            try:
                await asyncio.wait_for(self._client.aclose(), timeout=1.5)
            except (asyncio.TimeoutError, TimeoutError):
                pass
            self._client = None

    async def discover_epoch(self, epoch: int, force_refresh: bool = False) -> dict[str, Any]:
        cached = self._meta_cache.get(epoch)
        if cached and not force_refresh and cached.get("gamma_price_to_beat") is not None:
            return cached

        client = self._client or httpx.AsyncClient(timeout=self.config.http_timeout_sec)
        own = self._client is None
        slug = f"bnb-updown-5m-{epoch}"
        try:
            url = f"{self.config.polymarket_gamma_rest.rstrip('/')}/events"
            resp = await client.get(url, params={"slug": slug})
            if resp.status_code == 200:
                parsed = parse_gamma_event(resp.json(), epoch)
                if parsed:
                    self._meta_cache[epoch] = parsed
                    self._last_error = None
                    return parsed
                self._last_error = f"Empty Gamma event for {slug}"
            else:
                self._last_error = f"Gamma HTTP {resp.status_code} for {slug}"
        except Exception as exc:
            self._last_error = f"Gamma error: {exc}"
        finally:
            if own:
                await client.aclose()
        return cached or {}

    async def fetch_clob_book(self, token_id: str) -> tuple[Optional[dict[str, Any]], Optional[int]]:
        """Fetch /book for a token_id. Returns (parsed_book, http_status)."""
        client = self._client or httpx.AsyncClient(timeout=self.config.http_timeout_sec)
        own = self._client is None
        try:
            url = f"{self.config.polymarket_clob_rest.rstrip('/')}/book"
            resp = await client.get(url, params={"token_id": token_id})
            if resp.status_code == 404:
                return None, 404
            if resp.status_code == 200:
                parsed = parse_clob_book(resp.json())
                self._book_cache[token_id] = parsed
                self._last_book_update_ms[token_id] = int(time.time() * 1000)
                return parsed, 200
            self._last_error = f"CLOB /book HTTP {resp.status_code}"
            return None, resp.status_code
        except Exception as exc:
            self._last_error = f"CLOB /book error: {exc}"
            return None, None
        finally:
            if own:
                await client.aclose()

    async def refresh_epoch(self, epoch: int) -> PolymarketSnapshot:
        self._active_epoch = epoch
        meta = await self.discover_epoch(
            epoch,
            force_refresh=(
                epoch not in self._meta_cache
                or self._meta_cache[epoch].get("gamma_price_to_beat") is None
            ),
        )
        up_id = meta.get("up_token_id")
        down_id = meta.get("down_token_id")
        if not up_id or not down_id:
            return self.get_snapshot(epoch)

        res_up, res_down = await asyncio.gather(
            self.fetch_clob_book(up_id),
            self.fetch_clob_book(down_id),
        )
        if res_up[1] == 404 or res_down[1] == 404:
            cnt = self._404_counts.get(epoch, 0) + 1
            self._404_counts[epoch] = cnt
            if time.time() >= epoch + 300 or cnt >= 3:
                self._expired_epochs.add(epoch)
                self._last_error = "HTTP 404: Market settled or expired"
            else:
                self._last_error = f"Transient HTTP 404 ({cnt}/3) for epoch {epoch}"
        elif res_up[1] == 200 and res_down[1] == 200:
            self._404_counts.pop(epoch, None)
            self._expired_epochs.discard(epoch)
        return self.get_snapshot(epoch)

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                now_sec = int(time.time())
                epoch = (now_sec // 300) * 300
                self._active_epoch = epoch
                await self.refresh_epoch(epoch)
                # Pre-fetch metadata for next epoch near end of current round
                if (now_sec - epoch) >= 240:
                    await self.discover_epoch(epoch + 300)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Polymarket poll error: %s", exc)
            await asyncio.sleep(self.config.rest_poll_interval_sec)

    async def _clob_ws_loop(self) -> None:
        backoff = 1.0
        while self._running:
            epoch = self._active_epoch or ((int(time.time()) // 300) * 300)
            meta = self._meta_cache.get(epoch, {})
            up_id = meta.get("up_token_id")
            down_id = meta.get("down_token_id")
            if not up_id or not down_id:
                await asyncio.sleep(1.0)
                continue

            try:
                async with websockets.connect(
                    self.config.polymarket_clob_ws,
                    ping_interval=None,
                    close_timeout=1.5,
                    open_timeout=5.0,
                ) as ws:
                    self._ws_connected = True
                    backoff = 1.0
                    sub_payload = {
                        "assets_ids": [up_id, down_id],
                        "type": "market",
                        "custom_feature_enabled": True,
                    }
                    await ws.send(json.dumps(sub_payload))
                    self._subscribed_tokens = (up_id, down_id)
                    last_ping = time.monotonic()

                    while self._running:
                        cur_epoch = self._active_epoch or ((int(time.time()) // 300) * 300)
                        cur_meta = self._meta_cache.get(cur_epoch, {})
                        cur_pair = (cur_meta.get("up_token_id"), cur_meta.get("down_token_id"))
                        if cur_pair != self._subscribed_tokens and all(cur_pair):
                            break

                        now_mono = time.monotonic()
                        if now_mono - last_ping >= self.config.ws_ping_interval_sec:
                            await ws.send("PING")
                            last_ping = now_mono

                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except asyncio.TimeoutError:
                            continue

                        if raw == "PONG":
                            continue
                        self._handle_ws_message(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._ws_connected = False
                logger.debug("Polymarket CLOB WS error: %s (retry in %.1fs)", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(20.0, backoff * 2.0)

    def _handle_ws_message(self, raw: str | bytes) -> None:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return

        events = payload if isinstance(payload, list) else [payload]
        now_ms = int(time.time() * 1000)
        for ev in events:
            if not isinstance(ev, dict):
                continue
            asset_id = ev.get("asset_id")
            ev_type = ev.get("event_type", "")
            if asset_id and ("bids" in ev or "asks" in ev):
                parsed = parse_clob_book(ev)
                self._book_cache[asset_id] = parsed
                self._last_book_update_ms[asset_id] = now_ms
            elif ev_type == "best_bid_ask" and asset_id:
                existing = dict(self._book_cache.get(asset_id, {}))
                prev_bid = existing.get("best_bid")
                prev_ask = existing.get("best_ask")
                best_bid = float(ev["best_bid"]) if ev.get("best_bid") is not None else prev_bid
                best_ask = float(ev["best_ask"]) if ev.get("best_ask") is not None else prev_ask
                mid = (
                    round((best_bid + best_ask) / 2.0, 4)
                    if best_bid is not None and best_ask is not None
                    else existing.get("mid")
                )
                bid_sz_raw = ev.get("best_bid_size", ev.get("bid_size"))
                ask_sz_raw = ev.get("best_ask_size", ev.get("ask_size"))
                if bid_sz_raw is not None or ask_sz_raw is not None:
                    b_sz = float(bid_sz_raw or 0.0)
                    a_sz = float(ask_sz_raw or 0.0)
                    depth_usdc = round(
                        (best_bid or 0.0) * b_sz + (best_ask or 0.0) * a_sz,
                        2,
                    )
                elif best_bid != prev_bid or best_ask != prev_ask:
                    # Touch moved without full L2 depth payload; avoid presenting stale level depth as current
                    depth_usdc = 0.0
                else:
                    depth_usdc = float(existing.get("depth_usdc", 0.0))
                existing.update(
                    {
                        "best_bid": best_bid,
                        "best_ask": best_ask,
                        "mid": mid,
                        "depth_usdc": depth_usdc,
                    }
                )
                self._book_cache[asset_id] = existing
                self._last_book_update_ms[asset_id] = now_ms

    def get_snapshot(
        self,
        epoch: int,
        now_ms: Optional[int] = None,
        synthetic_fair_up: Optional[float] = None,
    ) -> PolymarketSnapshot:
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        slug = f"bnb-updown-5m-{epoch}"
        meta = self._meta_cache.get(epoch, {})
        up_id = meta.get("up_token_id")
        down_id = meta.get("down_token_id")
        ptb = meta.get("gamma_price_to_beat")

        syn_up = round(synthetic_fair_up, 4) if synthetic_fair_up is not None else None
        syn_down = round(1.0 - synthetic_fair_up, 4) if synthetic_fair_up is not None else None

        if epoch in self._expired_epochs:
            return PolymarketSnapshot(
                epoch=epoch,
                slug=slug,
                gamma_price_to_beat=ptb,
                up_token_id=up_id,
                down_token_id=down_id,
                status="EXPIRED",
                synthetic_fair_up=syn_up,
                synthetic_fair_down=syn_down,
                error_detail=self._last_error or "Market expired (404)",
            )

        if not up_id or not down_id:
            return PolymarketSnapshot(
                epoch=epoch,
                slug=slug,
                gamma_price_to_beat=ptb,
                status="UNAVAILABLE",
                synthetic_fair_up=syn_up,
                synthetic_fair_down=syn_down,
                error_detail=self._last_error or "Market not discovered yet",
            )

        up_book = self._book_cache.get(up_id)
        down_book = self._book_cache.get(down_id)
        if not up_book or not down_book:
            return PolymarketSnapshot(
                epoch=epoch,
                slug=slug,
                gamma_price_to_beat=ptb,
                up_token_id=up_id,
                down_token_id=down_id,
                status="DEGRADED",
                synthetic_fair_up=syn_up,
                synthetic_fair_down=syn_down,
                error_detail=self._last_error or "Waiting for CLOB book",
            )

        last_upd = min(
            self._last_book_update_ms.get(up_id, 0),
            self._last_book_update_ms.get(down_id, 0),
        )
        age_ms = max(0, ts_ms - last_upd) if last_upd > 0 else 999_999
        status = "ACTIVE" if age_ms <= 10_000 else "DEGRADED"

        return PolymarketSnapshot(
            epoch=epoch,
            slug=slug,
            gamma_price_to_beat=ptb,
            up_token_id=up_id,
            down_token_id=down_id,
            up_best_bid=up_book.get("best_bid"),
            up_best_ask=up_book.get("best_ask"),
            down_best_bid=down_book.get("best_bid"),
            down_best_ask=down_book.get("best_ask"),
            up_mid=up_book.get("mid"),
            down_mid=down_book.get("mid"),
            up_book_depth_usdc=float(up_book.get("depth_usdc", 0.0)),
            down_book_depth_usdc=float(down_book.get("depth_usdc", 0.0)),
            tick_size=float(up_book.get("tick_size", 0.01)),
            feed_age_ms=age_ms,
            status=status,
            synthetic_fair_up=syn_up,
            synthetic_fair_down=syn_down,
            error_detail=self._last_error if status != "ACTIVE" else None,
        )
