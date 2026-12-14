from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd

from app.feeds.binance_ws import parse_rest_kline
from app.models import KlineBar


def fetch_binance_klines_range(
    start_ms: int,
    end_ms: int,
    symbol: str = "BNBUSDT",
    interval: str = "1m",
    base_url: str = "https://api.binance.com",
) -> list[KlineBar]:
    """Fetch real historical Binance klines synchronously across [start_ms, end_ms]."""
    bars_by_open: dict[int, KlineBar] = {}
    cursor = int(start_ms)
    url = f"{base_url.rstrip('/')}/api/v3/klines"

    with httpx.Client(timeout=15.0) as client:
        while cursor < end_ms:
            resp = client.get(
                url,
                params={
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 1000,
                },
            )
            resp.raise_for_status()
            rows = resp.json()
            if not rows:
                break
            for row in rows:
                bar = parse_rest_kline(row, is_closed=True)
                bars_by_open[bar.open_time_ms] = bar
            last_open = int(rows[-1][0])
            if last_open < cursor:
                break
            cursor = last_open + 60_000
            if len(rows) < 1000:
                break

    sorted_bars = [bars_by_open[k] for k in sorted(bars_by_open.keys())]
    return sorted_bars


def save_klines_csv(bars: list[KlineBar], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([b.model_dump() for b in bars])
    df.to_csv(csv_path, index=False)


def load_klines_csv(csv_path: Path) -> list[KlineBar]:
    df = pd.read_csv(csv_path)
    bars: list[KlineBar] = []
    for row in df.to_dict(orient="records"):
        bars.append(
            KlineBar(
                open_time_ms=int(row["open_time_ms"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                close_time_ms=int(row["close_time_ms"]),
                taker_buy_base_vol=float(row.get("taker_buy_base_vol", 0.0)),
                is_closed=bool(row.get("is_closed", True)),
            )
        )
    return bars


def load_multifeed_csv(csv_path: Path) -> tuple[list[KlineBar], list[KlineBar], list[KlineBar]]:
    """Load Spot 1m, Perpetual Futures 1m, and Index 1m KlineBars from unified multi-feed CSV."""
    df = pd.read_csv(csv_path)
    spot_bars: list[KlineBar] = []
    fut_bars: list[KlineBar] = []
    idx_bars: list[KlineBar] = []
    has_fut = {"fut_open", "fut_high", "fut_low", "fut_close", "fut_volume"}.issubset(df.columns)
    has_idx = {"index_open", "index_close"}.issubset(df.columns)

    for row in df.to_dict(orient="records"):
        open_ms = int(row["open_time_ms"])
        close_ms = int(row["close_time_ms"])
        closed = bool(row.get("is_closed", True))
        spot_bars.append(
            KlineBar(
                open_time_ms=open_ms,
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                close_time_ms=close_ms,
                taker_buy_base_vol=float(row.get("taker_buy_base_vol", 0.0)),
                is_closed=closed,
            )
        )
        if has_fut:
            fut_bars.append(
                KlineBar(
                    open_time_ms=open_ms,
                    open=float(row["fut_open"]),
                    high=float(row["fut_high"]),
                    low=float(row["fut_low"]),
                    close=float(row["fut_close"]),
                    volume=float(row["fut_volume"]),
                    close_time_ms=close_ms,
                    taker_buy_base_vol=float(row.get("fut_taker_buy_base_vol", 0.0)),
                    is_closed=closed,
                )
            )
        if has_idx:
            io = float(row["index_open"])
            ic = float(row["index_close"])
            idx_bars.append(
                KlineBar(
                    open_time_ms=open_ms,
                    open=io,
                    high=max(io, ic),
                    low=min(io, ic),
                    close=ic,
                    volume=0.0,
                    close_time_ms=close_ms,
                    taker_buy_base_vol=0.0,
                    is_closed=closed,
                )
            )
    return spot_bars, fut_bars, idx_bars


def load_or_fetch_binance_1m(
    data_dir: str | Path,
    days: int = 30,
    force_refresh: bool = False,
    max_cache_age_hours: float = 12.0,
) -> list[KlineBar]:
    """Load cached real Binance BNBUSDT 1m klines or download `days` days from Binance Spot REST."""
    d_dir = Path(data_dir)
    d_dir.mkdir(parents=True, exist_ok=True)
    csv_path = d_dir / f"bnbusdt_1m_{days}d.csv"

    if csv_path.exists() and not force_refresh:
        age_sec = time.time() - csv_path.stat().st_mtime
        if age_sec <= max_cache_age_hours * 3600:
            bars = load_klines_csv(csv_path)
            if len(bars) >= days * 1200:
                return bars

    end_ms = int(time.time() // 60) * 60 * 1000 - 60_000
    start_ms = end_ms - days * 86_400 * 1000
    bars = fetch_binance_klines_range(start_ms=start_ms, end_ms=end_ms)
    if bars:
        save_klines_csv(bars, csv_path)
    return bars


def resample_klines(bars_1m: list[KlineBar], tf_minutes: int) -> list[KlineBar]:
    """Deterministically resample 1m bars into complete `tf_minutes` UTC-aligned bars."""
    tf_ms = tf_minutes * 60_000
    buckets: dict[int, list[KlineBar]] = {}
    for b in bars_1m:
        bucket = (b.open_time_ms // tf_ms) * tf_ms
        buckets.setdefault(bucket, []).append(b)

    out: list[KlineBar] = []
    for bucket_open in sorted(buckets.keys()):
        group = sorted(buckets[bucket_open], key=lambda x: x.open_time_ms)
        if len(group) < tf_minutes:
            continue
        out.append(
            KlineBar(
                open_time_ms=bucket_open,
                open=group[0].open,
                high=max(x.high for x in group),
                low=min(x.low for x in group),
                close=group[-1].close,
                volume=sum(x.volume for x in group),
                close_time_ms=bucket_open + tf_ms - 1,
                taker_buy_base_vol=sum(x.taker_buy_base_vol for x in group),
                is_closed=True,
            )
        )
    return out
