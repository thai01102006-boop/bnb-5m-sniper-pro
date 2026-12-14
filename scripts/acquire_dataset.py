from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Optional
import zipfile

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backtest.data_loader import load_klines_csv

# Exact UTC bounds (seconds)
HOLDOUT_A_WARMUP_START = 1788739200  # 2026-09-07T00:00:00Z
HOLDOUT_A_EVAL_START = 1788746400    # 2026-09-07T02:00:00Z
HOLDOUT_A_END = 1791331200           # 2026-10-07T00:00:00Z (exclusive)

# Purge Gap 2: [1791331200, 1791410400) -> 22h excluded
TRAIN_WARMUP_START = 1791410400      # 2026-10-07T22:00:00Z
TRAIN_EVAL_START = 1791417600        # 2026-10-08T00:00:00Z
TRAIN_END = 1794787200               # 2026-11-16T00:00:00Z (exclusive)

# Purge Gap 1: [1794787200, 1794808800) -> 6h excluded from eval (04:00-06:00Z is Val warmup)
VAL_WARMUP_START = 1794801600        # 2026-11-16T04:00:00Z
VAL_EVAL_START = 1794808800          # 2026-11-16T06:00:00Z
VAL_END = 1796518800                 # 2026-12-06T01:00:00Z (exclusive)

HOLDOUT_B_START = 1796519700         # 2026-12-06T01:15:00Z
HOLDOUT_B_END = 1796576100           # 2026-12-06T16:55:00Z (exclusive)

GLOBAL_START_MS = HOLDOUT_A_WARMUP_START * 1000
GLOBAL_END_MS = HOLDOUT_B_END * 1000


def _iso(ts_sec: int) -> str:
    return datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


async def _fetch_rest_klines_chunk(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    symbol_params: dict[str, Any],
    start_ms: int,
    end_ms: int,
) -> list[list[Any]]:
    out: list[list[Any]] = []
    cursor = int(start_ms)
    async with sem:
        while cursor < end_ms:
            params = {
                **symbol_params,
                "interval": "1m",
                "startTime": cursor,
                "endTime": end_ms - 1,
                "limit": 1000,
            }
            for attempt in range(5):
                try:
                    resp = await client.get(url, params=params)
                    if resp.status_code == 429:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    rows = resp.json()
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    await asyncio.sleep(0.5 * (attempt + 1))
            if not rows:
                break
            out.extend(rows)
            last_open = int(rows[-1][0])
            if last_open < cursor:
                break
            cursor = last_open + 60_000
            if len(rows) < 1000:
                break
    return out


async def fetch_rest_klines_parallel(
    client: httpx.AsyncClient,
    url: str,
    symbol_params: dict[str, Any],
    start_ms: int,
    end_ms: int,
    concurrency: int = 6,
) -> dict[int, list[Any]]:
    chunk_ms = 1000 * 60_000  # 1000 minutes per chunk
    ranges = []
    cur = start_ms
    while cur < end_ms:
        nxt = min(end_ms, cur + chunk_ms)
        ranges.append((cur, nxt))
        cur = nxt

    sem = asyncio.Semaphore(concurrency)
    tasks = [
        _fetch_rest_klines_chunk(client, sem, url, symbol_params, s, e)
        for s, e in ranges
    ]
    results = await asyncio.gather(*tasks)
    by_open: dict[int, list[Any]] = {}
    for chunk in results:
        for row in chunk:
            by_open[int(row[0])] = row
    return by_open


async def download_vision_zip(client: httpx.AsyncClient, url: str) -> dict[int, list[Any]]:
    resp = await client.get(url, timeout=60.0)
    resp.raise_for_status()
    by_open: dict[int, list[Any]] = {}
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                if not row or not row[0].isdigit():
                    continue
                by_open[int(row[0])] = row
    return by_open


async def acquire_multi_feed_1m(data_dir: Path) -> pd.DataFrame:
    existing_30d = data_dir / "btcusdt_1m_30d.csv"
    spot_map: dict[int, dict[str, Any]] = {}
    if existing_30d.exists():
        print(f"[1/4] Loading cached Spot 1m bars from {existing_30d}...")
        for b in load_klines_csv(existing_30d):
            if GLOBAL_START_MS <= b.open_time_ms < GLOBAL_END_MS:
                spot_map[b.open_time_ms] = {
                    "open_time_ms": b.open_time_ms,
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": b.volume,
                    "close_time_ms": b.close_time_ms,
                    "taker_buy_base_vol": b.taker_buy_base_vol,
                    "is_closed": True,
                }
        print(f"      Reused {len(spot_map)} cached Spot 1m bars.")

    async with httpx.AsyncClient(timeout=20.0) as client:
        # Fetch missing Spot ranges around cached 30d CSV
        missing_ranges: list[tuple[int, int]] = []
        if spot_map:
            min_cached = min(spot_map.keys())
            max_cached = max(spot_map.keys())
            if GLOBAL_START_MS < min_cached:
                missing_ranges.append((GLOBAL_START_MS, min_cached))
            if max_cached + 60_000 < GLOBAL_END_MS:
                missing_ranges.append((max_cached + 60_000, GLOBAL_END_MS))
        else:
            missing_ranges.append((GLOBAL_START_MS, GLOBAL_END_MS))

        for s_ms, e_ms in missing_ranges:
            print(f"      Fetching Spot 1m REST [{_iso(s_ms//1000)} .. {_iso(e_ms//1000)})...")
            rows = await fetch_rest_klines_parallel(
                client,
                "https://api.binance.com/api/v3/klines",
                {"symbol": "BTCUSDT"},
                s_ms,
                e_ms,
                concurrency=6,
            )
            for ot, r in rows.items():
                spot_map[ot] = {
                    "open_time_ms": int(r[0]),
                    "open": float(r[1]),
                    "high": float(r[2]),
                    "low": float(r[3]),
                    "close": float(r[4]),
                    "volume": float(r[5]),
                    "close_time_ms": int(r[6]),
                    "taker_buy_base_vol": float(r[9]),
                    "is_closed": True,
                }

        # Futures, Index, Mark: monthly zips (2026-09, 2026-10, 2026-11) + Dec REST
        dec_start_ms = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        months = ("2026-09", "2026-10", "2026-11")

        print("[2/4] Downloading Binance Vision Futures/Index/Mark monthly zips + Dec REST...")
        fut_map: dict[int, list[Any]] = {}
        idx_map: dict[int, list[Any]] = {}
        mrk_map: dict[int, list[Any]] = {}

        for m in months:
            f_url = f"https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip"
            i_url = f"https://data.binance.vision/data/futures/um/monthly/indexPriceKlines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip"
            m_url = f"https://data.binance.vision/data/futures/um/monthly/markPriceKlines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip"
            f_res, i_res, m_res = await asyncio.gather(
                download_vision_zip(client, f_url),
                download_vision_zip(client, i_url),
                download_vision_zip(client, m_url),
            )
            fut_map.update(f_res)
            idx_map.update(i_res)
            mrk_map.update(m_res)

        f_dec, i_dec, m_dec = await asyncio.gather(
            fetch_rest_klines_parallel(
                client, "https://fapi.binance.com/fapi/v1/klines", {"symbol": "BTCUSDT"}, dec_start_ms, GLOBAL_END_MS
            ),
            fetch_rest_klines_parallel(
                client, "https://fapi.binance.com/fapi/v1/indexPriceKlines", {"pair": "BTCUSDT"}, dec_start_ms, GLOBAL_END_MS
            ),
            fetch_rest_klines_parallel(
                client, "https://fapi.binance.com/fapi/v1/markPriceKlines", {"symbol": "BTCUSDT"}, dec_start_ms, GLOBAL_END_MS
            ),
        )
        fut_map.update(f_dec)
        idx_map.update(i_dec)
        mrk_map.update(m_dec)

        # Backfill any tiny Spot gaps if any remain
        expected_times = list(range(GLOBAL_START_MS, GLOBAL_END_MS, 60_000))
        missing_spot = [t for t in expected_times if t not in spot_map]
        if missing_spot:
            print(f"      Fetching {len(missing_spot)} Spot gap bars...")
            gap_rows = await fetch_rest_klines_parallel(
                client,
                "https://api.binance.com/api/v3/klines",
                {"symbol": "BTCUSDT"},
                min(missing_spot),
                max(missing_spot) + 60_000,
                concurrency=4,
            )
            for ot, r in gap_rows.items():
                spot_map[ot] = {
                    "open_time_ms": int(r[0]),
                    "open": float(r[1]),
                    "high": float(r[2]),
                    "low": float(r[3]),
                    "close": float(r[4]),
                    "volume": float(r[5]),
                    "close_time_ms": int(r[6]),
                    "taker_buy_base_vol": float(r[9]),
                    "is_closed": True,
                }

    rows_merged: list[dict[str, Any]] = []
    for t_ms in range(GLOBAL_START_MS, GLOBAL_END_MS, 60_000):
        sp = spot_map.get(t_ms)
        fu = fut_map.get(t_ms)
        ix = idx_map.get(t_ms)
        mk = mrk_map.get(t_ms)
        if sp is None or fu is None or ix is None or mk is None:
            raise RuntimeError(
                f"Missing bar at {t_ms} ({_iso(t_ms//1000)}): sp={sp is not None}, fu={fu is not None}, ix={ix is not None}, mk={mk is not None}"
            )
        rows_merged.append(
            {
                **sp,
                "fut_open": float(fu[1]),
                "fut_high": float(fu[2]),
                "fut_low": float(fu[3]),
                "fut_close": float(fu[4]),
                "fut_volume": float(fu[5]),
                "fut_taker_buy_base_vol": float(fu[9]),
                "index_open": float(ix[1]),
                "index_close": float(ix[4]),
                "mark_open": float(mk[1]),
                "mark_close": float(mk[4]),
            }
        )
    df = pd.DataFrame(rows_merged)
    print(f"      Merged {len(df)} multi-feed 1m bars with 0 gaps.")
    return df


def _verify_df_integrity(df: pd.DataFrame, start_sec: int, end_sec: int) -> dict[str, Any]:
    expected_rows = (end_sec - start_sec) // 60
    if len(df) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows, got {len(df)}")
    diffs = df["open_time_ms"].diff().dropna()
    if not (diffs == 60_000).all():
        raise RuntimeError("Detected non-60000ms gap in 1m DataFrame")
    if df[["open", "high", "low", "close", "volume", "fut_close", "index_close", "mark_close"]].isna().any().any():
        raise RuntimeError("Detected null OHLCV values")
    return {
        "rows": int(len(df)),
        "start_utc": _iso(start_sec),
        "end_utc_exclusive": _iso(end_sec),
        "first_open_ms": int(df["open_time_ms"].iloc[0]),
        "last_open_ms": int(df["open_time_ms"].iloc[-1]),
        "zero_gaps": True,
        "non_null_ohlcv": True,
    }


def _parse_json_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return []
    return []


async def _fetch_poly_epoch(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    epoch: int,
    block: str,
) -> Optional[dict[str, Any]]:
    slug = f"btc-updown-5m-{epoch}"
    async with sem:
        ev = None
        for attempt in range(4):
            try:
                resp = await client.get(
                    "https://gamma-api.polymarket.com/events",
                    params={"slug": slug},
                )
                if resp.status_code == 429:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                if resp.status_code == 200:
                    payload = resp.json()
                    if isinstance(payload, list) and payload:
                        ev = payload[0]
                    break
            except Exception:
                await asyncio.sleep(0.4 * (attempt + 1))

        if not ev:
            return None

        meta = ev.get("eventMetadata") or {}
        raw_ptb = meta.get("priceToBeat")
        ptb = float(raw_ptb) if raw_ptb not in (None, "") else None
        markets = ev.get("markets") or []
        if not markets:
            return None
        m0 = markets[0]
        token_ids = _parse_json_list(m0.get("clobTokenIds"))
        outcomes = _parse_json_list(m0.get("outcomes"))
        outcome_prices = _parse_json_list(m0.get("outcomePrices"))

        up_tok = token_ids[0] if len(token_ids) >= 2 else None
        dn_tok = token_ids[1] if len(token_ids) >= 2 else None
        if outcomes and len(outcomes) == len(token_ids):
            for tok, out in zip(token_ids, outcomes):
                if out.strip().lower() in ("up", "yes"):
                    up_tok = tok
                elif out.strip().lower() in ("down", "no"):
                    dn_tok = tok

        async def _get_hist(tok: Optional[str]) -> list[dict[str, Any]]:
            if not tok:
                return []
            for attempt in range(3):
                try:
                    r = await client.get(
                        "https://clob.polymarket.com/prices-history",
                        params={
                            "market": tok,
                            "startTs": epoch,
                            "endTs": epoch + 300,
                            "fidelity": 1,
                        },
                    )
                    if r.status_code == 429:
                        await asyncio.sleep(1.0 * (attempt + 1))
                        continue
                    if r.status_code == 200:
                        return r.json().get("history", []) or []
                    return []
                except Exception:
                    await asyncio.sleep(0.3 * (attempt + 1))
            return []

        up_hist, dn_hist = await asyncio.gather(_get_hist(up_tok), _get_hist(dn_tok))
        return {
            "epoch": epoch,
            "block": block,
            "slug": slug,
            "price_to_beat": ptb,
            "outcomes": outcomes,
            "outcome_prices": outcome_prices,
            "up_token_id": up_tok,
            "down_token_id": dn_tok,
            "up_history": up_hist,
            "down_history": dn_hist,
        }


async def acquire_holdout_poly(out_path: Path, block_a_stride: int = 6) -> dict[str, Any]:
    """Fetch real Polymarket Gamma + CLOB prices-history for Holdout epochs (zero strategy inspection)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs_a = list(range(HOLDOUT_A_EVAL_START, HOLDOUT_A_END, 300 * block_a_stride))
    epochs_b = list(range(HOLDOUT_B_START, HOLDOUT_B_END, 300))
    targets = [(ep, "A") for ep in epochs_a] + [(ep, "B") for ep in epochs_b]
    print(
        f"[3/4] Fetching Polymarket Holdout 5m Gamma + CLOB prices-history "
        f"({len(epochs_a)} Block A stride={block_a_stride} + {len(epochs_b)} Block B full = {len(targets)} epochs)..."
    )

    sem = asyncio.Semaphore(14)
    records: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=12.0) as client:
        batch_size = 150
        for i in range(0, len(targets), batch_size):
            batch = targets[i : i + batch_size]
            res = await asyncio.gather(*[_fetch_poly_epoch(client, sem, ep, blk) for ep, blk in batch])
            for item in res:
                if item is not None:
                    records.append(item)
            print(f"      Polymarket Holdout progress: {min(i + batch_size, len(targets))}/{len(targets)} (valid={len(records)})")

    records.sort(key=lambda r: r["epoch"])
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    return {
        "rows": len(records),
        "block_a_stride": block_a_stride,
        "block_a_epochs": sum(1 for r in records if r["block"] == "A"),
        "block_b_epochs": sum(1 for r in records if r["block"] == "B"),
        "with_price_to_beat": sum(1 for r in records if r["price_to_beat"] is not None),
        "with_clob_history": sum(1 for r in records if r["up_history"] or r["down_history"]),
    }


async def main_async(skip_poly: bool = False, block_a_stride: int = 6) -> None:
    data_dir = ROOT / "data"
    splits_dir = data_dir / "splits"
    holdout_dir = data_dir / "holdout_sealed"
    splits_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)

    df_all = await acquire_multi_feed_1m(data_dir)

    def _slice(start_sec: int, end_sec: int, warmup_end_sec: Optional[int] = None) -> pd.DataFrame:
        sub = df_all[
            (df_all["open_time_ms"] >= start_sec * 1000)
            & (df_all["open_time_ms"] < end_sec * 1000)
        ].copy()
        if warmup_end_sec is not None:
            sub["is_warmup"] = (sub["open_time_ms"] < warmup_end_sec * 1000).astype(int)
        else:
            sub["is_warmup"] = 0
        return sub

    train_df = _slice(TRAIN_WARMUP_START, TRAIN_END, TRAIN_EVAL_START)
    val_df = _slice(VAL_WARMUP_START, VAL_END, VAL_EVAL_START)
    holdout_a_df = _slice(HOLDOUT_A_WARMUP_START, HOLDOUT_A_END, HOLDOUT_A_EVAL_START)
    holdout_b_df = _slice(HOLDOUT_B_START, HOLDOUT_B_END, None)

    train_path = splits_dir / "train_1m.csv"
    val_path = splits_dir / "val_1m.csv"
    holdout_a_path = holdout_dir / "holdout_1m.csv"
    holdout_b_path = holdout_dir / "holdout_block_b_1m.csv"
    poly_path = holdout_dir / "holdout_poly_5m.jsonl"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    holdout_a_df.to_csv(holdout_a_path, index=False)
    holdout_b_df.to_csv(holdout_b_path, index=False)

    train_meta = _verify_df_integrity(train_df, TRAIN_WARMUP_START, TRAIN_END)
    val_meta = _verify_df_integrity(val_df, VAL_WARMUP_START, VAL_END)
    hold_a_meta = _verify_df_integrity(holdout_a_df, HOLDOUT_A_WARMUP_START, HOLDOUT_A_END)
    hold_b_meta = _verify_df_integrity(holdout_b_df, HOLDOUT_B_START, HOLDOUT_B_END)

    if not skip_poly:
        poly_meta = await acquire_holdout_poly(poly_path, block_a_stride=block_a_stride)
    else:
        poly_meta = {"rows": 0, "skipped": True}

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_span": {
            "start_utc": _iso(HOLDOUT_A_WARMUP_START),
            "end_utc_exclusive": _iso(HOLDOUT_B_END),
            "total_bars_1m": int(len(df_all)),
            "feeds": ["spot_btcusdt_1m", "futures_btcusdt_1m", "index_btcusdt_1m", "mark_btcusdt_1m", "polymarket_holdout_5m"],
        },
        "purge_gaps": {
            "purge_gap_1": {
                "start_utc": _iso(TRAIN_END),
                "end_utc_exclusive": _iso(VAL_EVAL_START),
                "note": "6h eval gap between Train end and Val eval start (04:00-06:00Z is Val warmup-only)",
            },
            "purge_gap_2": {
                "start_utc": _iso(HOLDOUT_A_END),
                "end_utc_exclusive": _iso(TRAIN_WARMUP_START),
                "note": "22h strict isolation gap separating Holdout Block A from Train warmup",
            },
        },
        "files": {
            "train_1m": {
                "path": "data/splits/train_1m.csv",
                "eval_start_utc": _iso(TRAIN_EVAL_START),
                "eval_epoch_range": [TRAIN_EVAL_START, TRAIN_END],
                **train_meta,
                "sha256": _sha256_file(train_path),
            },
            "val_1m": {
                "path": "data/splits/val_1m.csv",
                "eval_start_utc": _iso(VAL_EVAL_START),
                "eval_epoch_range": [VAL_EVAL_START, VAL_END],
                **val_meta,
                "sha256": _sha256_file(val_path),
            },
            "holdout_1m": {
                "path": "data/holdout_sealed/holdout_1m.csv",
                "block": "A",
                "eval_start_utc": _iso(HOLDOUT_A_EVAL_START),
                "eval_epoch_range": [HOLDOUT_A_EVAL_START, HOLDOUT_A_END],
                **hold_a_meta,
                "sha256": _sha256_file(holdout_a_path),
            },
            "holdout_block_b_1m": {
                "path": "data/holdout_sealed/holdout_block_b_1m.csv",
                "block": "B",
                "eval_start_utc": _iso(HOLDOUT_B_START),
                "eval_epoch_range": [HOLDOUT_B_START, HOLDOUT_B_END],
                **hold_b_meta,
                "sha256": _sha256_file(holdout_b_path),
            },
            "holdout_poly_5m": {
                "path": "data/holdout_sealed/holdout_poly_5m.jsonl",
                **poly_meta,
                "sha256": _sha256_file(poly_path) if poly_path.exists() else None,
            },
        },
    }

    manifest_path = splits_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[4/4] Wrote {manifest_path} successfully!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Acquire 90-day multi-feed dataset and write leak-free splits + MANIFEST.json.")
    parser.add_argument("--skip-poly", action="store_true")
    parser.add_argument("--block-a-stride", type=int, default=6)
    args = parser.parse_args()
    asyncio.run(main_async(skip_poly=args.skip_poly, block_a_stride=args.block_a_stride))
