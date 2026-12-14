from __future__ import annotations

import gzip
import json
import math
import sys
import time
from bisect import bisect_right
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backtest.simulator import RoundCheckpoint, build_round_checkpoints
from app.models import KlineBar
from app.quant.binance_patterns import (
    _d5_predict_from_features,
    detect_binance_post_round_and_counter_patterns,
)
from app.quant.early_4m30 import (
    EARLY_4M30_COEF,
    EARLY_4M30_FEATURE_NAMES,
    EARLY_4M30_INTERCEPT,
    EARLY_4M30_SCALER_MEAN,
    EARLY_4M30_SCALER_SCALE,
    EPS,
    _align_tail_arrays,
    _bar_ntvi_tail,
    _fast_extract_closed_1m,
    _fast_resample_5m_lists,
    _fast_wilder_rsi_last,
    _last_roll_sum_z_prev,
    _last_vwap_z,
    _norm_ret_last,
    _timeframe_trend_np,
    evaluate_early_4m30,
)
from app.quant.features import compute_ewma_vol
from app.quant.patterns import (
    _align_series,
    _build_bar_arrays,
    _causal_closed_1m,
    _clean_float,
    _compute_streak,
    _resample_closed_5m,
    _roll_sum_z_prev,
    _rolling_mean_excl,
    _rolling_mean_incl,
    _rolling_std_incl,
    _rolling_vwap_and_z,
    _sigmoid,
    _wilder_atr,
    _wilder_rsi,
)
from app.quant.probability import ProbabilityModel, _student_t5_cdf


HIST_DIR = ROOT / "data" / "bnb_history"
ARTIFACTS_DIR = ROOT / "artifacts"

DAYS_BACK = 45
PURGE_SEC = 3600  # 60 minutes strict purge gap between splits


def _iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _fetch_series(
    client: httpx.Client,
    url: str,
    base_params: dict[str, Any],
    start_ms: int,
    end_ms: int,
    limit: int,
    cache_path: Path,
    label: str,
) -> list[list[Any]]:
    if cache_path.exists():
        try:
            with gzip.open(cache_path, "rt", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, list) and len(cached) >= 40_000:
                print(f"[cache] {label}: {len(cached)} bars from {cache_path.name}")
                return cached
        except Exception:
            pass

    rows_by_open: dict[int, list[Any]] = {}
    cursor = int(start_ms)
    req_count = 0
    while cursor < end_ms:
        params = {
            **base_params,
            "interval": "1m",
            "startTime": cursor,
            "endTime": end_ms - 1,
            "limit": limit,
        }
        rows: list[list[Any]] = []
        for attempt in range(6):
            try:
                resp = client.get(url, params=params, timeout=20.0)
                if resp.status_code in (418, 429, 500, 502, 503, 504):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                rows = resp.json()
                break
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f"Failed fetching {label} at {cursor}: {exc}") from exc
                time.sleep(0.6 * (attempt + 1))
        req_count += 1
        if not rows:
            break
        for row in rows:
            ot = (int(row[0]) // 60_000) * 60_000
            rows_by_open[ot] = [
                ot,
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
                ot + 59_999,
                float(row[9]) if len(row) > 9 else 0.0,
            ]
        last_ot = (int(rows[-1][0]) // 60_000) * 60_000
        if last_ot < cursor:
            break
        cursor = last_ot + 60_000
        if len(rows) < limit:
            break
        if req_count % 15 == 0:
            time.sleep(0.15)
        else:
            time.sleep(0.04)

    ordered = [rows_by_open[k] for k in sorted(rows_by_open.keys()) if start_ms <= k < end_ms]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        json.dump(ordered, f)
    print(f"[fetch] {label}: {len(ordered)} bars saved to {cache_path.name} ({req_count} requests)")
    return ordered


def _rows_to_bars(rows: list[list[Any]], closed_only: bool = True) -> list[KlineBar]:
    return [
        KlineBar(
            open_time_ms=int(r[0]),
            open=float(r[1]),
            high=float(r[2]),
            low=float(r[3]),
            close=float(r[4]),
            volume=float(r[5]),
            close_time_ms=int(r[6]),
            taker_buy_base_vol=float(r[7]),
            is_closed=closed_only,
        )
        for r in rows
    ]


def _align_bars_strictly(
    ref_bars: list[KlineBar],
    other_rows: list[list[Any]],
) -> list[KlineBar]:
    by_ot = {int(r[0]): r for r in other_rows}
    out: list[KlineBar] = []
    for rb in ref_bars:
        r = by_ot.get(rb.open_time_ms)
        if r is not None and float(r[4]) > 0.0:
            out.append(
                KlineBar(
                    open_time_ms=int(r[0]),
                    open=float(r[1]),
                    high=float(r[2]),
                    low=float(r[3]),
                    close=float(r[4]),
                    volume=float(r[5]),
                    close_time_ms=int(r[6]),
                    taker_buy_base_vol=float(r[7]),
                    is_closed=True,
                )
            )
        else:
            out.append(rb)
    return out


def _aggregate_higher_tf(bars_1m: list[KlineBar], step_min: int) -> list[KlineBar]:
    tf_ms = step_min * 60_000
    buckets: dict[int, list[KlineBar]] = {}
    for b in bars_1m:
        key = (b.open_time_ms // tf_ms) * tf_ms
        buckets.setdefault(key, []).append(b)
    out: list[KlineBar] = []
    for key in sorted(buckets.keys()):
        grp = buckets[key]
        if len(grp) != step_min:
            continue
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
                is_closed=True,
            )
        )
    return out


def _brier_and_wr(probs_up: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p = np.clip(probs_up, 0.005, 0.995)
    brier = float(np.mean((p - y) ** 2))
    pred = (p >= 0.50).astype(np.int32)
    wr = float(np.mean(pred == y))
    return brier, wr


def _bucket_stats(probs_up: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    conf = np.where(probs_up >= 0.50, probs_up, 1.0 - probs_up)
    correct = ((probs_up >= 0.50).astype(np.int32) == y).astype(np.int32)
    buckets = [
        ("50-60%", 0.50, 0.60),
        ("60-70%", 0.60, 0.70),
        ("70-80%", 0.70, 0.80),
        ("80-90%", 0.80, 0.90),
        ("90-100%", 0.90, 1.01),
    ]
    out: dict[str, Any] = {}
    for label, lo, hi in buckets:
        mask = (conf >= lo) & (conf < hi)
        n = int(np.sum(mask))
        w = int(np.sum(correct[mask])) if n > 0 else 0
        ci_lo, ci_hi = wilson_ci(w, n)
        out[label] = {
            "n": n,
            "wins": w,
            "wr": round(w / n, 4) if n > 0 else 0.0,
            "ci_lo": round(ci_lo, 4),
            "ci_hi": round(ci_hi, 4),
        }
    mask_ge70 = conf >= 0.70
    n70 = int(np.sum(mask_ge70))
    w70 = int(np.sum(correct[mask_ge70])) if n70 > 0 else 0
    ci_lo70, ci_hi70 = wilson_ci(w70, n70)
    out[">=70%"] = {
        "n": n70,
        "wins": w70,
        "wr": round(w70 / n70, 4) if n70 > 0 else 0.0,
        "coverage": round(n70 / len(y), 4) if len(y) > 0 else 0.0,
        "ci_lo": round(ci_lo70, 4),
        "ci_hi": round(ci_hi70, 4),
    }
    return out


def _extract_early_4m30_features(
    bars_1m: list[KlineBar],
    fut_bars_1m: list[KlineBar],
    index_bars_1m: list[KlineBar],
    now_ms: int,
    tau_sec: float,
    active_strike: float,
    spot_price: float,
) -> Optional[list[float]]:
    round_epoch = ((now_ms // 1000) // 300) * 300
    round_start_ms = round_epoch * 1000
    n_k1, ot_l, o_l, h_l, l_l, c_l, ot_arr, o, h, l, c, v, tb = _fast_extract_closed_1m(
        bars_1m, cutoff_ms=now_ms, max_bars=480
    )
    if n_k1 < 60:
        return None
    ot_tail = ot_arr[-70:]
    cutoff_open = int(ot_tail[0])
    n_tail = len(ot_tail)
    o_tail = o[-n_tail:]
    tb_tail = tb[-n_tail:]
    c_tail = c[-n_tail:]
    v_tail = v[-n_tail:]
    vd_spot = 2.0 * tb_tail - v_tail

    fc, fv_arr, ftb_arr, has_fut = _align_tail_arrays(ot_tail, fut_bars_1m, now_ms, cutoff_open, c_tail)
    ic, _, _, has_idx = _align_tail_arrays(ot_tail, index_bars_1m, now_ms, cutoff_open, c_tail)
    vd_fut = 2.0 * ftb_arr - fv_arr

    rng_last = max(float(h[-1] - l[-1]), EPS)
    body_last = float(c[-1] - o_tail[-1])
    abs_body_last = abs(body_last)
    uw_last = max(0.0, float(h[-1]) - max(float(o_tail[-1]), float(c[-1])))
    lw_last = max(0.0, min(float(o_tail[-1]), float(c[-1])) - float(l[-1]))

    clv_1m = max(-1.0, min(1.0, ((float(c[-1]) - float(l[-1])) - (float(h[-1]) - float(c[-1]))) / rng_last))
    uw_ratio = max(0.0, min(1.0, uw_last / rng_last))
    lw_ratio = max(0.0, min(1.0, lw_last / rng_last))
    body_ratio = max(0.0, min(1.0, abs_body_last / rng_last))
    wick_net = lw_ratio - uw_ratio
    opp_wick_ratio = uw_ratio if body_last >= 0.0 else lw_ratio

    spot_px = float(spot_price) if spot_price > 0.0 else float(c[-1])
    strike_px = float(active_strike) if active_strike > 0.0 else float(o_tail[-1])

    sigma_1m = compute_ewma_vol(c[-61:], lam=0.94, sigma_min=0.00025)
    lag_c = c[-35:-5] if len(c) >= 35 else c[:-2]
    sigma_lagged = compute_ewma_vol(lag_c, lam=0.94, sigma_min=0.00025)
    vol_ratio = sigma_1m / max(sigma_lagged, EPS)

    tau_min = max(tau_sec / 60.0, 0.25)
    z_dist = _clean_float(math.log(max(spot_px, EPS) / max(strike_px, EPS)) / (sigma_1m * math.sqrt(tau_min)), 0.0)
    net_15 = abs(float(c[-1] - c[-16]))
    path_15 = float(np.sum(np.abs(np.diff(c[-16:]))))
    er_15m = net_15 / max(path_15, EPS)

    p_t5 = _student_t5_cdf(z_dist)
    z_t5_logit = math.log(max(1e-6, min(1.0 - 1e-6, p_t5)) / (1.0 - max(1e-6, min(1.0 - 1e-6, p_t5))))
    z_vol_ratio = z_dist / max(0.5, min(2.0, vol_ratio))

    ret_1m_z = _norm_ret_last(c, 1, sigma_1m)
    ret_2m_z = _norm_ret_last(c, 2, sigma_1m)
    ret_3m_z = _norm_ret_last(c, 3, sigma_1m)
    ret_5m_z = _norm_ret_last(c, 5, sigma_1m)
    ret_15m_z = _norm_ret_last(c, 15, sigma_1m)

    k5_closed = _fast_resample_5m_lists(ot_l, o_l, h_l, l_l, c_l, before_epoch_ms=round_start_ms)
    if k5_closed:
        _, b5_o, b5_h, b5_l, b5_c = k5_closed[-1]
        b5_rng = max(b5_h - b5_l, EPS)
        clv_prev5 = max(-1.0, min(1.0, ((b5_c - b5_l) - (b5_h - b5_c)) / b5_rng))
        ret_prev5_z = max(-5.0, min(5.0, (b5_c - b5_o) / max(b5_c * sigma_1m * math.sqrt(5.0), EPS)))
        b5_sgn = np.asarray([1 if x[4] > x[1] else (-1 if x[4] < x[1] else 0) for x in k5_closed], dtype=np.int32)
        streak_5m = int(_compute_streak(b5_sgn)[-1])
    else:
        clv_prev5 = 0.0
        ret_prev5_z = 0.0
        streak_5m = 0

    z_vwap60 = _clean_float(_last_vwap_z(c, h, l, v, 60), 0.0)
    z_vwap240 = _clean_float(_last_vwap_z(c, h, l, v, 240), 0.0)
    c_rsi = c[-100:]
    rsi2_val = _fast_wilder_rsi_last(c_rsi, 2)
    rsi14_val = _fast_wilder_rsi_last(c_rsi, 14)
    rsi2_c = (rsi2_val - 50.0) / 50.0
    rsi14_c = (rsi14_val - 50.0) / 50.0

    mu20 = float(np.mean(c[-20:]))
    sd20 = float(np.std(c[-20:], ddof=0))
    pct_b20 = float((c[-1] - (mu20 - 2.0 * sd20)) / (4.0 * sd20)) if (math.isfinite(sd20) and sd20 > EPS) else 0.5
    pct_b20_c = pct_b20 - 0.5

    sgn1 = np.where(c[-40:] > o_tail[-40:], 1, np.where(c[-40:] < o_tail[-40:], -1, 0)).astype(np.int32)
    streak_1m = int(_compute_streak(sgn1)[-1])

    mtf_1m = _timeframe_trend_np(c[-40:])
    mtf_5m = _timeframe_trend_np(np.asarray([x[4] for x in k5_closed], dtype=np.float64)) if len(k5_closed) >= 14 else 0
    cur_15m_ms = (now_ms // 900_000) * 900_000
    k15_closes: list[float] = []
    if len(k5_closed) >= 3:
        buckets_15: dict[int, list[tuple[int, float, float, float, float]]] = {}
        for x in k5_closed:
            if x[0] < cur_15m_ms:
                b15 = (x[0] // 900_000) * 900_000
                buckets_15.setdefault(b15, []).append(x)
        for b15 in sorted(buckets_15.keys()):
            grp = buckets_15[b15]
            if len(grp) == 3:
                k15_closes.append(grp[-1][4])
    mtf_15m = _timeframe_trend_np(np.asarray(k15_closes, dtype=np.float64)) if len(k15_closes) >= 14 else 0
    mtf_score = mtf_1m + mtf_5m + mtf_15m

    spot_ntvi_1m = _bar_ntvi_tail(v_tail, tb_tail, 1)
    fut_ntvi_1m = _bar_ntvi_tail(fv_arr, ftb_arr, 1) if has_fut else spot_ntvi_1m
    z_vd1 = _last_roll_sum_z_prev(vd_spot, 1, 60)
    z_vd5 = _last_roll_sum_z_prev(vd_spot, 5, 60)
    z_fvd1 = _last_roll_sum_z_prev(vd_fut, 1, 60) if has_fut else z_vd1
    z_fvd5 = _last_roll_sum_z_prev(vd_fut, 5, 60) if has_fut else z_vd5

    if has_fut and len(c_tail) >= 60:
        bs_arr = 10_000.0 * (fc[-60:] - c_tail[-60:]) / np.maximum(c_tail[-60:], EPS)
        bs_mu = float(np.mean(bs_arr))
        bs_sd = float(np.std(bs_arr, ddof=0))
        z_bs60 = float((bs_arr[-1] - bs_mu) / max(bs_sd, EPS)) if (math.isfinite(bs_mu) and math.isfinite(bs_sd)) else 0.0
    else:
        z_bs60 = 0.0

    ig_bps = (10_000.0 * (float(ic[-1]) - float(c_tail[-1])) / max(float(c_tail[-1]), EPS)) if has_idx else 0.0
    fut_lead_1m = max(-4.0, min(4.0, _norm_ret_last(fc, 1, sigma_1m) - ret_1m_z)) if has_fut else 0.0
    idx_lead_1m = max(-4.0, min(4.0, _norm_ret_last(ic, 1, sigma_1m) - ret_1m_z)) if has_idx else 0.0

    log_diff_idx = np.log(np.maximum(ic[-60:], EPS) / np.maximum(c_tail[-60:], EPS))
    idx_minus_spot_z = max(-4.0, min(4.0, (float(log_diff_idx[-1]) - float(np.median(log_diff_idx))) / max(sigma_1m, 0.00025))) if has_idx else 0.0

    log_diff_fut = np.log(np.maximum(fc[-60:], EPS) / np.maximum(c_tail[-60:], EPS))
    fut_minus_spot_z = max(-4.0, min(4.0, (float(log_diff_fut[-1]) - float(np.median(log_diff_fut))) / max(sigma_1m, 0.00025))) if has_fut else 0.0

    if has_fut and has_idx and len(c_tail) >= 5:
        basis_now = ((float(fc[-1]) - float(ic[-1])) / max(float(ic[-1]), 1.0)) * 10_000.0
        basis_prev = ((float(fc[-2]) - float(ic[-2])) / max(float(ic[-2]), 1.0)) * 10_000.0
        d_basis_1m = max(-4.0, min(4.0, (basis_now - basis_prev) / 3.0))
    else:
        d_basis_1m = 0.0

    dir_move = 1.0 if body_last >= 0.0 else -1.0
    ntvi_align = dir_move * 0.5 * (fut_ntvi_1m + spot_ntvi_1m)
    z_clv = z_dist * abs(clv_1m)
    z_opp_wick = z_dist * opp_wick_ratio
    z_ntvi_align = z_dist * ntvi_align
    blowoff_signed = uw_ratio if z_vwap60 >= 1.5 else (-lw_ratio if z_vwap60 <= -1.5 else 0.0)

    raw_vec = (
        z_dist, z_t5_logit, z_vol_ratio, ret_1m_z, ret_2m_z, ret_3m_z, ret_5m_z,
        ret_15m_z, ret_prev5_z, clv_1m, clv_prev5, wick_net, body_ratio, z_clv,
        z_opp_wick, z_ntvi_align, blowoff_signed, z_vwap60, z_vwap240, rsi2_c,
        rsi14_c, pct_b20_c, float(streak_1m), float(streak_5m), float(mtf_score),
        er_15m, spot_ntvi_1m, fut_ntvi_1m, z_vd1, z_fvd1, z_vd5, z_fvd5, z_bs60,
        ig_bps, fut_lead_1m, idx_lead_1m, idx_minus_spot_z, fut_minus_spot_z, d_basis_1m,
    )
    cleaned: list[float] = []
    for fname, val in zip(EARLY_4M30_FEATURE_NAMES, raw_vec):
        v_clean = _clean_float(val, 0.0)
        if fname == "ig_bps":
            v_clean = max(-15.0, min(15.0, v_clean))
        elif fname in ("streak_1m", "streak_5m"):
            v_clean = max(-10.0, min(10.0, v_clean))
        else:
            v_clean = max(-4.5, min(4.5, v_clean))
        cleaned.append(v_clean)
    return cleaned


def _extract_d5_features(
    bars_1m: list[KlineBar],
    fut_bars_1m: list[KlineBar],
    index_bars_1m: list[KlineBar],
    mark_bars_1m: list[KlineBar],
    now_ms: int,
) -> Optional[list[float]]:
    """Exact replica of _compute_d5_signal feature extraction in app/quant/binance_patterns.py."""
    round_epoch = (now_ms // 300_000) * 300
    round_start_ms = round_epoch * 1000
    k1_pre = _causal_closed_1m(bars_1m, cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    if len(k1_pre) < 60 or (k1_pre[-1].open_time_ms // 60_000) * 60_000 < (round_start_ms - 120_000):
        return None
    k5_pre = _resample_closed_5m(k1_pre, before_epoch_ms=round_start_ms)
    if len(k5_pre) < 20:
        return None

    k1_tail = k1_pre[-300:]
    s1 = _build_bar_arrays(k1_tail)
    n1 = len(k1_tail)
    s5 = _build_bar_arrays(k5_pre[-120:])

    def _f(arr: np.ndarray, idx: int = -1, default: float = 0.0) -> float:
        if len(arr) == 0:
            return default
        v = float(arr[idx])
        return v if math.isfinite(v) else default

    atr14_1_arr = _wilder_atr(s1["h"], s1["l"], s1["c"], 14)
    atr100_1_arr = _wilder_atr(s1["h"], s1["l"], s1["c"], 100)
    atr5_arr = _wilder_atr(s5["h"], s5["l"], s5["c"], 14)
    rsi2 = _wilder_rsi(s1["c"], 2)
    rsi14 = _wilder_rsi(s1["c"], 14)
    mu20 = _rolling_mean_incl(s1["c"], 20)
    sd20 = _rolling_std_incl(s1["c"], 20)
    _, z_vwap60 = _rolling_vwap_and_z(s1["c"], s1["h"], s1["l"], s1["v"], 60)
    _, z_vwap240 = _rolling_vwap_and_z(s1["c"], s1["h"], s1["l"], s1["v"], 240)
    streak1 = _compute_streak(s1["sgn"])
    streak5 = _compute_streak(s5["sgn"])

    z_vd1 = _roll_sum_z_prev(s1["vd"], 1, 60)
    z_vd5 = _roll_sum_z_prev(s1["vd"], 5, 60)
    rvol20 = s1["v"] / np.maximum(_rolling_mean_excl(s1["v"], 20), EPS)

    f1_raw = _causal_closed_1m(fut_bars_1m, cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    i1_raw = _causal_closed_1m(index_bars_1m, cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    m1_raw = _causal_closed_1m(mark_bars_1m, cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    has_fut = len(f1_raw) >= 60
    has_idx = len(i1_raw) >= 60
    has_mark = len(m1_raw) >= 60

    sf1 = _build_bar_arrays(_align_series(k1_tail, f1_raw)) if has_fut else s1
    si1 = _build_bar_arrays(_align_series(k1_tail, i1_raw)) if has_idx else s1
    sm1 = _build_bar_arrays(_align_series(k1_tail, m1_raw)) if has_mark else sf1

    if has_fut:
        z_fvd1 = _roll_sum_z_prev(sf1["vd"], 1, 60)
        z_fvd5 = _roll_sum_z_prev(sf1["vd"], 5, 60)
        bs_bps = 1e4 * (sf1["c"] - s1["c"]) / np.maximum(s1["c"], EPS)
        z_bs60 = (bs_bps - _rolling_mean_incl(bs_bps, 60)) / np.maximum(_rolling_std_incl(bs_bps, 60), EPS)
        lead_1m_bps = float(1e4 * (sf1["ret1"][-1] - s1["ret1"][-1]))
    else:
        z_fvd1 = z_fvd5 = z_bs60 = np.zeros(n1, dtype=np.float64)
        lead_1m_bps = 0.0

    ig = 1e4 * (si1["c"] - s1["c"]) / np.maximum(s1["c"], EPS) if has_idx else np.zeros(n1, dtype=np.float64)
    if has_mark and has_idx:
        bm_bps = 1e4 * (sm1["c"] - si1["c"]) / np.maximum(si1["c"], EPS)
        z_bm60 = (bm_bps - _rolling_mean_incl(bm_bps, 60)) / np.maximum(_rolling_std_incl(bm_bps, 60), EPS)
    else:
        z_bm60 = np.zeros(n1, dtype=np.float64)

    i1, i2 = n1 - 1, n1 - 2
    p1 = len(s5["c"]) - 1
    atr1 = max(_f(atr14_1_arr, i1, float(s1["rng"][i1])), EPS)
    atr100_v = max(_f(atr100_1_arr, i1, atr1), EPS)
    atr5 = max(_f(atr5_arr, p1, float(s5["rng"][p1])), EPS)
    zw60 = _f(z_vwap60, i1, 0.0)
    zw240 = _f(z_vwap240, i1, 0.0)
    st1 = int(streak1[i1])
    st5 = int(streak5[p1])

    if math.isfinite(mu20[i1]) and math.isfinite(sd20[i1]) and float(sd20[i1]) > EPS:
        pctb1 = float((s1["c"][i1] - (mu20[i1] - 2.0 * sd20[i1])) / (4.0 * sd20[i1]))
    else:
        pctb1 = 0.5

    clv_1m_v = (2.0 * (float(s1["c"][i1]) - float(s1["l"][i1])) / float(s1["rng"][i1])) - 1.0
    clv_5m_v = (2.0 * (float(s5["c"][p1]) - float(s5["l"][p1])) / float(s5["rng"][p1])) - 1.0
    wick_asym_1m_v = (float(s1["lw"][i1]) - float(s1["uw"][i1])) / float(s1["rng"][i1])
    wick_asym_5m_v = (float(s5["lw"][p1]) - float(s5["uw"][p1])) / float(s5["rng"][p1])
    ret_5m_atr_v = (float(s5["c"][p1]) - float(s5["o"][p1])) / atr5
    ret_15m_atr_v = (float(s1["c"][i1]) - float(s1["c"][-16])) / max(atr1 * math.sqrt(15.0), EPS)

    raw_zvd5 = _f(z_vd5, i1)
    raw_zfvd5 = _f(z_fvd5, i1) if has_fut else 0.0
    zvd1_v = float(np.clip(_f(z_vd1, i1), -4.0, 4.0))
    zvd5_v = float(np.clip(raw_zvd5, -4.0, 4.0))
    zfvd1_v = float(np.clip(_f(z_fvd1, i1), -4.0, 4.0)) if has_fut else 0.0
    zfvd5_v = float(np.clip(raw_zfvd5, -4.0, 4.0)) if has_fut else 0.0
    cvd_div_5m_v = float(np.clip(raw_zvd5 - raw_zfvd5, -4.0, 4.0)) if has_fut else 0.0
    zbs60_v = float(np.clip(_f(z_bs60, i1), -4.0, 4.0)) if has_fut else 0.0
    zbm60_v = float(np.clip(_f(z_bm60, i1), -4.0, 4.0)) if (has_mark and has_idx) else 0.0
    ig_v = float(np.clip(_f(ig, i1), -15.0, 15.0)) if has_idx else 0.0
    flead_v = float(np.clip(lead_1m_bps, -15.0, 15.0)) if has_fut else 0.0

    bs_prev1 = 1e4 * (float(sf1["c"][i2]) - float(s1["c"][i2])) / max(float(s1["c"][i2]), EPS) if has_fut else 0.0
    bs_prev3 = 1e4 * (float(sf1["c"][-4]) - float(s1["c"][-4])) / max(float(s1["c"][-4]), EPS) if has_fut and len(s1["c"]) >= 4 else 0.0
    bs_now = 1e4 * (float(sf1["c"][i1]) - float(s1["c"][i1])) / max(float(s1["c"][i1]), EPS) if has_fut else 0.0
    d_basis_1m_v = max(-4.0, min(4.0, (bs_now - bs_prev1) / 3.0)) if has_fut else 0.0
    d_basis_3m_v = max(-4.0, min(4.0, (bs_now - bs_prev3) / 4.0)) if has_fut else 0.0

    sig_pre = max(0.00025, math.sqrt(float(np.mean(s1["ret1"][max(0, n1 - 31) :] ** 2))))
    rv5_pre = max(0.00015, math.sqrt(float(np.mean(s1["ret1"][max(0, n1 - 5) :] ** 2))))
    fast_vr_pre = max(0.25, min(3.5, rv5_pre / sig_pre))
    vr_pre = max(0.3, min(3.5, atr1 / atr100_v))
    if has_fut:
        fut_sp_arr = np.log(np.maximum(sf1["c"][-60:], EPS) / np.maximum(s1["c"][-60:], EPS))
        fut_minus_spot_z_pre = max(-4.0, min(4.0, (float(fut_sp_arr[-1]) - float(np.median(fut_sp_arr))) / sig_pre))
    else:
        fut_minus_spot_z_pre = 0.0

    cvd_div_1m_pre = max(-4.0, min(4.0, zvd1_v - zfvd1_v)) if has_fut else 0.0
    tbr_s_pre = max(-0.5, min(0.5, float(s1["tbr"][i1]) - 0.5))
    tbr_f_pre = max(-0.5, min(0.5, float(sf1["tbr"][i1]) - 0.5)) if has_fut else 0.0

    uw_r_pre = float(s1["uw"][i1]) / float(s1["rng"][i1])
    lw_r_pre = float(s1["lw"][i1]) / float(s1["rng"][i1])
    rvol_pre = min(3.0, max(0.2, float(rvol20[i1]) if math.isfinite(float(rvol20[i1])) else 1.0))

    def _pre_rej(zwv: float) -> float:
        if zwv >= 1.5 and uw_r_pre >= 0.25:
            return -min(3.5, zwv * uw_r_pre * math.sqrt(rvol_pre))
        if zwv <= -1.5 and lw_r_pre >= 0.25:
            return min(3.5, abs(zwv) * lw_r_pre * math.sqrt(rvol_pre))
        return 0.0

    vwap_rej_60_pre = _pre_rej(zw60)
    vwap_rej_240_pre = _pre_rej(zw240)
    net15_pre = abs(float(s1["c"][i1]) - float(s1["c"][-16])) if len(s1["c"]) >= 16 else 0.0
    path15_pre = float(np.sum(np.abs(np.diff(s1["c"][-16:])))) if len(s1["c"]) >= 16 else 1.0
    er15_pre = min(1.0, max(0.0, net15_pre / max(path15_pre, EPS)))
    r1z_pre = abs(float(s1["ret1"][i1])) / sig_pre
    rsig_pre = float(s1["rng"][i1]) / max(sig_pre * float(s1["c"][i1]), EPS)
    is_cascade_pre = bool((vr_pre >= 1.55) or (fast_vr_pre >= 2.0) or (r1z_pre >= 2.6) or (rsig_pre >= 2.8))
    is_chop_pre = bool((not is_cascade_pre) and ((sig_pre * 10000.0 < 4.5) or (er15_pre < 0.16)))

    return [
        float(max(-6, min(6, st1))),
        float(max(-5, min(5, st5))),
        float(np.clip(zw60, -4.0, 4.0)),
        float(np.clip(zw240, -4.0, 4.0)),
        (_f(rsi2, i1, 50.0) - 50.0) / 50.0,
        (_f(rsi14, i1, 50.0) - 50.0) / 50.0,
        float(np.clip(pctb1 - 0.5, -1.5, 1.5)),
        clv_1m_v,
        clv_5m_v,
        wick_asym_1m_v,
        wick_asym_5m_v,
        float(np.clip(ret_5m_atr_v, -4.0, 4.0)),
        float(np.clip(ret_15m_atr_v, -4.0, 4.0)),
        zvd1_v,
        zvd5_v,
        zfvd1_v,
        zfvd5_v,
        cvd_div_5m_v,
        zbs60_v,
        zbm60_v,
        ig_v,
        flead_v,
        d_basis_1m_v,
        d_basis_3m_v,
        fut_minus_spot_z_pre,
        cvd_div_1m_pre,
        vwap_rej_60_pre,
        vwap_rej_240_pre,
        er15_pre,
        vr_pre,
        fast_vr_pre,
        tbr_s_pre,
        tbr_f_pre,
        1.0 if is_chop_pre else 0.0,
        1.0 if is_cascade_pre else 0.0,
    ]


def _predict_l2(X: np.ndarray, mu: np.ndarray, sc: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    Xs = np.clip((X - mu) / np.maximum(sc, EPS), -6.0, 6.0)
    z = intercept + Xs @ coef
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _ev_binance_at52(wins: int, n: int, cost: float = 0.52, fee_rate: float = 0.05, slip: float = 0.01) -> float:
    if n <= 0:
        return 0.0
    p_ask = min(0.99, cost + slip)
    fee = fee_rate * min(p_ask, 1.0 - p_ask)
    eff_cost = p_ask + fee
    wr = wins / n
    return wr - eff_cost


def main() -> None:
    t_all = time.perf_counter()
    with httpx.Client() as client:
        srv_resp = client.get("https://api.binance.com/api/v3/time", timeout=15.0)
        srv_resp.raise_for_status()
        now_srv_ms = int(srv_resp.json()["serverTime"])
        end_ms = (now_srv_ms // 300_000) * 300_000
        start_ms = end_ms - DAYS_BACK * 86_400_000

        print(f"Fetching {DAYS_BACK}d BNBUSDT 1m history: {_iso(start_ms)} -> {_iso(end_ms)}")
        spot_rows = _fetch_series(
            client, "https://api.binance.com/api/v3/klines", {"symbol": "BNBUSDT"},
            start_ms, end_ms, 1000, HIST_DIR / "spot_1m.json.gz", "Spot BNBUSDT",
        )
        fut_rows = _fetch_series(
            client, "https://fapi.binance.com/fapi/v1/klines", {"symbol": "BNBUSDT"},
            start_ms, end_ms, 1500, HIST_DIR / "fut_1m.json.gz", "Futures BNBUSDT",
        )
        idx_rows = _fetch_series(
            client, "https://fapi.binance.com/fapi/v1/indexPriceKlines", {"pair": "BNBUSDT"},
            start_ms, end_ms, 1500, HIST_DIR / "index_1m.json.gz", "Index BNBUSDT",
        )
        mark_rows = _fetch_series(
            client, "https://fapi.binance.com/fapi/v1/markPriceKlines", {"symbol": "BNBUSDT"},
            start_ms, end_ms, 1500, HIST_DIR / "mark_1m.json.gz", "Mark BNBUSDT",
        )

    spot_bars = _rows_to_bars(spot_rows)
    fut_bars = _align_bars_strictly(spot_bars, fut_rows)
    idx_bars = _align_bars_strictly(spot_bars, idx_rows)
    mark_bars = _align_bars_strictly(spot_bars, mark_rows)

    spot_by_ot = {b.open_time_ms: b for b in spot_bars}
    idx_by_ot = {b.open_time_ms: b for b in idx_bars}
    bars_5m = _aggregate_higher_tf(spot_bars, 5)
    bars_15m = _aggregate_higher_tf(spot_bars, 15)

    # Enumerate complete 5m epochs with >=300 bars warmup before them
    min_open_ms = spot_bars[300].open_time_ms
    first_epoch = ((min_open_ms // 1000) // 300 + 1) * 300
    last_epoch = ((spot_bars[-1].open_time_ms // 1000) // 300 - 1) * 300

    valid_epochs: list[int] = []
    round_meta: dict[int, dict[str, Any]] = {}
    for ep in range(first_epoch, last_epoch + 1, 300):
        e_ms = ep * 1000
        s_bars = [spot_by_ot.get(e_ms + i * 60_000) for i in range(5)]
        i_bars = [idx_by_ot.get(e_ms + i * 60_000) for i in range(5)]
        if any(b is None for b in s_bars):
            continue
        strike_spot = s_bars[0].open
        close_spot = s_bars[-1].close
        y_spot = 1 if close_spot >= strike_spot else 0
        strike_idx = i_bars[0].open if i_bars[0] is not None else strike_spot
        close_idx = i_bars[-1].close if i_bars[-1] is not None else close_spot
        y_idx = 1 if close_idx >= strike_idx else 0
        valid_epochs.append(ep)
        round_meta[ep] = {
            "e_ms": e_ms,
            "strike_spot": strike_spot,
            "close_spot": close_spot,
            "y_spot": y_spot,
            "y_idx": y_idx,
        }

    n_ep = len(valid_epochs)
    tr_end_idx = int(n_ep * 0.60)
    tr_end_ep = valid_epochs[tr_end_idx - 1]
    val_start_ep_min = tr_end_ep + PURGE_SEC

    val_candidates = [i for i, ep in enumerate(valid_epochs) if ep >= val_start_ep_min]
    val_start_idx = val_candidates[0]
    val_len = int(n_ep * 0.15)
    val_end_idx = min(n_ep - 1, val_start_idx + val_len)
    val_end_ep = valid_epochs[val_end_idx - 1]
    ho_start_ep_min = val_end_ep + PURGE_SEC
    ho_candidates = [i for i, ep in enumerate(valid_epochs) if ep >= ho_start_ep_min]
    ho_start_idx = ho_candidates[0]

    train_epochs = valid_epochs[:tr_end_idx]
    val_epochs = valid_epochs[val_start_idx:val_end_idx]
    holdout_epochs = valid_epochs[ho_start_idx:]

    print(
        f"Total 5m rounds={n_ep} | Train={len(train_epochs)} ({_iso(train_epochs[0]*1000)}..{_iso(train_epochs[-1]*1000)}) | "
        f"Val={len(val_epochs)} | Holdout={len(holdout_epochs)} ({_iso(holdout_epochs[0]*1000)}..{_iso(holdout_epochs[-1]*1000)})"
    )

    opens_1m = [b.open_time_ms for b in spot_bars]
    opens_fut = [b.open_time_ms for b in fut_bars]
    opens_idx = [b.open_time_ms for b in idx_bars]
    opens_mark = [b.open_time_ms for b in mark_bars]

    # =========================================================================
    # MODEL 1: ProbabilityModel (bayes-multifeed-t5-v4-bnb)
    # =========================================================================
    print("\n=== Step 2.1: Training ProbabilityModel on BNBUSDT Train ===")
    tr_end_ms = (tr_end_ep + 300) * 1000
    tr_bar_end = bisect_right(opens_1m, tr_end_ms - 1)
    spot_tr = spot_bars[:tr_bar_end]
    fut_tr = fut_bars[: bisect_right(opens_fut, tr_end_ms - 1)]
    idx_tr = idx_bars[: bisect_right(opens_idx, tr_end_ms - 1)]
    bars_5m_tr = [b for b in bars_5m if b.close_time_ms <= tr_end_ms]
    bars_15m_tr = [b for b in bars_15m if b.close_time_ms <= tr_end_ms]

    train_cps = build_round_checkpoints(
        spot_tr, bars_5m_tr, bars_15m_tr, checkpoints_m=(1, 2, 3, 4), fut_bars_1m=fut_tr, index_bars_1m=idx_tr
    )
    print(f"Built {len(train_cps)} causal Train checkpoints")

    ho_eval_start_ms = holdout_epochs[0] * 1000
    ho_slice_start_ms = ho_eval_start_ms - 180 * 60_000
    lo_s = bisect_right(opens_1m, ho_slice_start_ms)
    lo_f = bisect_right(opens_fut, ho_slice_start_ms)
    lo_i = bisect_right(opens_idx, ho_slice_start_ms)
    ho_set = set(holdout_epochs)
    all_ho_cps = build_round_checkpoints(
        spot_bars[lo_s:],
        [b for b in bars_5m if b.open_time_ms >= ho_slice_start_ms],
        [b for b in bars_15m if b.open_time_ms >= ho_slice_start_ms],
        checkpoints_m=(1, 2, 3, 4),
        fut_bars_1m=fut_bars[lo_f:],
        index_bars_1m=idx_bars[lo_i:],
    )
    holdout_cps = [cp for cp in all_ho_cps if cp.epoch in ho_set]
    print(f"Built {len(holdout_cps)} causal Blind Holdout checkpoints")

    btc_prob_path = ARTIFACTS_DIR / "prob_model_weights.json"
    btc_prob_model = ProbabilityModel(btc_prob_path)

    bnb_prob_model = ProbabilityModel()
    bnb_prob_model.fit_multifeed(
        spot_bars=spot_tr,
        fut_bars=fut_tr,
        index_bars=idx_tr,
        train_checkpoints=train_cps,
        eval_start_epoch=train_epochs[0],
        model_version="bayes-multifeed-t5-v4-bnb",
    )

    def _eval_prob_model(model: ProbabilityModel, cps: list[RoundCheckpoint]) -> dict[str, Any]:
        y_all = np.asarray([cp.y_up for cp in cps], dtype=np.int32)
        p_all = np.asarray([model.predict(cp.features).p_cal_up for cp in cps], dtype=np.float64)
        ov_brier, ov_wr = _brier_and_wr(p_all, y_all)
        by_m: dict[str, Any] = {}
        for m, label in ((1, "@4:00"), (2, "@3:00"), (3, "@2:00"), (4, "@1:00")):
            mask = np.asarray([cp.checkpoint_m == m for cp in cps], dtype=bool)
            b, w = _brier_and_wr(p_all[mask], y_all[mask])
            by_m[label] = {"n": int(np.sum(mask)), "brier": round(b, 6), "wr": round(w, 4)}
        return {"n": len(cps), "overall_brier": round(ov_brier, 6), "overall_wr": round(ov_wr, 4), "by_m": by_m}

    m1_before = _eval_prob_model(btc_prob_model, holdout_cps)
    m1_after = _eval_prob_model(bnb_prob_model, holdout_cps)
    m1_promote = (m1_after["overall_brier"] < m1_before["overall_brier"]) or (
        m1_after["by_m"]["@4:00"]["brier"] < m1_before["by_m"]["@4:00"]["brier"]
        and m1_after["overall_brier"] <= m1_before["overall_brier"] + 0.0005
    )
    print(f"Model 1 Holdout BEFORE (BTC): {m1_before}")
    print(f"Model 1 Holdout AFTER  (BNB): {m1_after} -> PROMOTE={m1_promote}")
    if m1_promote:
        bnb_prob_model.oos_brier = m1_after["overall_brier"]
        bnb_prob_model.save_weights(btc_prob_path)

    # =========================================================================
    # MODEL 2: EARLY_4M30 (@4:00 39-feature L2 Logistic)
    # =========================================================================
    print("\n=== Step 2.2: Training EARLY_4M30 (@4:00) on BNBUSDT ===")
    def _build_m2_dataset(epochs: list[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
        Xs: list[list[float]] = []
        ys: list[int] = []
        eps: list[int] = []
        for ep in epochs:
            meta = round_meta[ep]
            e_ms = meta["e_ms"]
            now_ms = e_ms + 60_000
            idx1 = bisect_right(opens_1m, now_ms - 60_000)
            idxf = bisect_right(opens_fut, now_ms - 60_000)
            idxi = bisect_right(opens_idx, now_ms - 60_000)
            k1_sl = spot_bars[max(0, idx1 - 540) : idx1]
            kf_sl = fut_bars[max(0, idxf - 90) : idxf]
            ki_sl = idx_bars[max(0, idxi - 90) : idxi]
            if not k1_sl:
                continue
            fv_vec = _extract_early_4m30_features(
                k1_sl, kf_sl, ki_sl, now_ms=now_ms, tau_sec=240.0,
                active_strike=meta["strike_spot"], spot_price=k1_sl[-1].close,
            )
            if fv_vec is None:
                continue
            Xs.append(fv_vec)
            ys.append(meta["y_spot"])
            eps.append(ep)
        return np.asarray(Xs, dtype=np.float64), np.asarray(ys, dtype=np.int32), eps

    X2_tr, y2_tr, _ = _build_m2_dataset(train_epochs)
    X2_val, y2_val, _ = _build_m2_dataset(val_epochs)
    X2_ho, y2_ho, ep2_ho = _build_m2_dataset(holdout_epochs)

    # Parity check on 30 holdout rounds against production evaluate_early_4m30
    btc_mu2 = np.asarray(EARLY_4M30_SCALER_MEAN, dtype=np.float64)
    btc_sc2 = np.asarray(EARLY_4M30_SCALER_SCALE, dtype=np.float64)
    btc_w2 = np.asarray(EARLY_4M30_COEF, dtype=np.float64)
    p2_ho_btc = _predict_l2(X2_ho, btc_mu2, btc_sc2, btc_w2, EARLY_4M30_INTERCEPT)

    max_diff = 0.0
    for idx_chk in range(min(30, len(ep2_ho))):
        ep_chk = ep2_ho[idx_chk]
        now_chk = ep_chk * 1000 + 60_000
        i1_chk = bisect_right(opens_1m, now_chk - 60_000)
        if_chk = bisect_right(opens_fut, now_chk - 60_000)
        ii_chk = bisect_right(opens_idx, now_chk - 60_000)
        k1_chk = spot_bars[max(0, i1_chk - 540) : i1_chk]
        scan_chk = evaluate_early_4m30(
            bars_1m=k1_chk, now_ms=now_chk, tau_sec=240.0,
            active_strike=round_meta[ep_chk]["strike_spot"], spot_price=k1_chk[-1].close,
            fut_bars_1m=fut_bars[max(0, if_chk - 90) : if_chk],
            index_bars_1m=idx_bars[max(0, ii_chk - 90) : ii_chk],
        )
        max_diff = max(max_diff, abs(scan_chk.p_up_4m30 - float(p2_ho_btc[idx_chk])))
    print(f"EARLY_4M30 Train/Serve feature parity max |dp| = {max_diff:.6f}")

    # Hyperparameter C selection strictly on Val
    best_c2 = 0.008
    best_val_brier2 = 999.0
    best_pipe2: tuple[StandardScaler, LogisticRegression] | None = None
    for c_cand in (0.002, 0.005, 0.008, 0.02, 0.05):
        sc = StandardScaler()
        Xs_tr = np.clip(sc.fit_transform(X2_tr), -6.0, 6.0)
        clf = LogisticRegression(C=c_cand, penalty="l2", max_iter=1000, solver="lbfgs")
        clf.fit(Xs_tr, y2_tr)
        p_val = _predict_l2(X2_val, sc.mean_, sc.scale_, clf.coef_[0], float(clf.intercept_[0]))
        vb, _ = _brier_and_wr(p_val, y2_val)
        print(f"  [Val] M2 C={c_cand}: val_brier={vb:.6f}")
        if vb < best_val_brier2:
            best_val_brier2 = vb
            best_c2 = c_cand
            best_pipe2 = (sc, clf)

    assert best_pipe2 is not None
    sc2_bnb, clf2_bnb = best_pipe2
    p2_ho_bnb = _predict_l2(X2_ho, sc2_bnb.mean_, sc2_bnb.scale_, clf2_bnb.coef_[0], float(clf2_bnb.intercept_[0]))

    b2_before, wr2_before = _brier_and_wr(p2_ho_btc, y2_ho)
    b2_after, wr2_after = _brier_and_wr(p2_ho_bnb, y2_ho)
    buckets2_before = _bucket_stats(p2_ho_btc, y2_ho)
    buckets2_after = _bucket_stats(p2_ho_bnb, y2_ho)
    m2_promote = b2_after < b2_before
    print(f"Model 2 Holdout BEFORE (BTC): brier={b2_before:.6f}, wr={wr2_before:.4f}, >=70%={buckets2_before['>=70%']}, 60-70%={buckets2_before['60-70%']}")
    print(f"Model 2 Holdout AFTER  (BNB): brier={b2_after:.6f}, wr={wr2_after:.4f}, >=70%={buckets2_after['>=70%']}, 60-70%={buckets2_after['60-70%']} -> PROMOTE={m2_promote}")
    if m2_promote:
        m2_payload = {
            "model_version": "early-4m30-l2-v1-bnb",
            "trained_on": f"BNBUSDT 1m Train ({len(X2_tr)} rounds)",
            "validated_on": f"BNBUSDT 1m Val ({len(X2_val)} rounds)",
            "selected_C": best_c2,
            "val_brier": round(best_val_brier2, 6),
            "holdout_n": len(y2_ho),
            "holdout_brier": round(b2_after, 6),
            "holdout_wr": round(wr2_after, 4),
            "feature_names": list(EARLY_4M30_FEATURE_NAMES),
            "scaler_mean": [round(float(x), 8) for x in sc2_bnb.mean_],
            "scaler_scale": [round(float(x), 8) for x in sc2_bnb.scale_],
            "coef": [round(float(x), 8) for x in clf2_bnb.coef_[0]],
            "intercept": round(float(clf2_bnb.intercept_[0]), 8),
        }
        (ARTIFACTS_DIR / "early_4m30_weights.json").write_text(json.dumps(m2_payload, indent=2), encoding="utf-8")

    # Also test blended @4p-3p30s (0.60 * early_4m30 + 0.40 * ProbabilityModel@4:00) on Holdout!
    cp_by_ep_m1 = {cp.epoch: cp for cp in holdout_cps if cp.checkpoint_m == 1}
    blend_btc_p, blend_bnb_p, blend_y = [], [], []
    m1_use_after = bnb_prob_model if m1_promote else btc_prob_model
    for idx_i, ep_i in enumerate(ep2_ho):
        cp_m1 = cp_by_ep_m1.get(ep_i)
        if cp_m1 is None:
            continue
        p_m1_old = btc_prob_model.predict(cp_m1.features).p_cal_up
        p_m1_new = m1_use_after.predict(cp_m1.features).p_cal_up
        blend_btc_p.append(0.6 * float(p2_ho_btc[idx_i]) + 0.4 * p_m1_old)
        blend_bnb_p.append(0.6 * float(p2_ho_bnb[idx_i] if m2_promote else p2_ho_btc[idx_i]) + 0.4 * p_m1_new)
        blend_y.append(int(y2_ho[idx_i]))
    blend_btc_arr = np.asarray(blend_btc_p, dtype=np.float64)
    blend_bnb_arr = np.asarray(blend_bnb_p, dtype=np.float64)
    blend_y_arr = np.asarray(blend_y, dtype=np.int32)
    blend_b_before, blend_wr_before = _brier_and_wr(blend_btc_arr, blend_y_arr)
    blend_b_after, blend_wr_after = _brier_and_wr(blend_bnb_arr, blend_y_arr)
    blend_buckets_before = _bucket_stats(blend_btc_arr, blend_y_arr)
    blend_buckets_after = _bucket_stats(blend_bnb_arr, blend_y_arr)
    print(f"Blended @4p-3p30s Holdout BEFORE: brier={blend_b_before:.6f} wr={blend_wr_before:.4f} >=70%={blend_buckets_before['>=70%']} 60-70%={blend_buckets_before['60-70%']}")
    print(f"Blended @4p-3p30s Holdout AFTER : brier={blend_b_after:.6f} wr={blend_wr_after:.4f} >=70%={blend_buckets_after['>=70%']} 60-70%={blend_buckets_after['60-70%']}")

    # =========================================================================
    # MODEL 3: D5_BINANCE_SELECTIVE (@5:00 Pre-Round 35-feature L2 Logistic)
    # =========================================================================
    print("\n=== Step 2.3: Training D5_BINANCE_SELECTIVE (@5:00) on BNBUSDT ===")
    def _build_d5_dataset(epochs: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
        Xs: list[list[float]] = []
        ys_spot: list[int] = []
        ys_idx: list[int] = []
        eps: list[int] = []
        for ep in epochs:
            meta = round_meta[ep]
            now_ms = meta["e_ms"]
            i1 = bisect_right(opens_1m, now_ms - 60_000)
            i_f = bisect_right(opens_fut, now_ms - 60_000)
            i_i = bisect_right(opens_idx, now_ms - 60_000)
            i_m = bisect_right(opens_mark, now_ms - 60_000)
            vec = _extract_d5_features(
                spot_bars[max(0, i1 - 310) : i1],
                fut_bars[max(0, i_f - 310) : i_f],
                idx_bars[max(0, i_i - 310) : i_i],
                mark_bars[max(0, i_m - 310) : i_m],
                now_ms=now_ms,
            )
            if vec is None:
                continue
            Xs.append(vec)
            ys_spot.append(meta["y_spot"])
            ys_idx.append(meta["y_idx"])
            eps.append(ep)
        return np.asarray(Xs, dtype=np.float64), np.asarray(ys_spot, dtype=np.int32), np.asarray(ys_idx, dtype=np.int32), eps

    X3_tr, y3_tr, _, _ = _build_d5_dataset(train_epochs)
    X3_val, y3_val_spot, y3_val_idx, _ = _build_d5_dataset(val_epochs)
    X3_ho, y3_ho_spot, y3_ho_idx, ep3_ho = _build_d5_dataset(holdout_epochs)

    btc_d5_path = ARTIFACTS_DIR / "binance_d5_weights.json"
    btc_d5_cfg = json.loads(btc_d5_path.read_text(encoding="utf-8"))
    # Clip identically to _d5_predict_from_features (scaled features clipped [-4.5, 4.5])
    def _predict_d5_parity(X: np.ndarray, mu: list[float], sc: list[float], coef: list[float], intercept: float) -> np.ndarray:
        mu_a = np.asarray(mu, dtype=np.float64)
        sc_a = np.maximum(np.asarray(sc, dtype=np.float64), EPS)
        w_a = np.asarray(coef, dtype=np.float64)
        xs = np.clip((X - mu_a) / sc_a, -4.5, 4.5)
        z = float(intercept) + xs @ w_a
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))

    p3_ho_btc = _predict_d5_parity(
        X3_ho, btc_d5_cfg["scaler_mean"], btc_d5_cfg["scaler_scale"], btc_d5_cfg["coef"], btc_d5_cfg["intercept"]
    )
    max_d5_diff = 0.0
    for idx_chk in range(min(30, len(X3_ho))):
        res_p = _d5_predict_from_features(X3_ho[idx_chk].tolist())
        if res_p is not None:
            max_d5_diff = max(max_d5_diff, abs(res_p[0] - float(p3_ho_btc[idx_chk])))
    print(f"D5 Train/Serve parity max |dp| = {max_d5_diff:.8f}")

    # Tune C and confidence_threshold strictly on Val (exclude cascade feature X[:, 34] == 1.0)
    best_c3 = 0.002
    best_val_brier3 = 999.0
    best_pipe3: tuple[StandardScaler, LogisticRegression] | None = None
    for c_cand in (0.002, 0.005, 0.01, 0.02, 0.05):
        sc = StandardScaler()
        sc.fit(X3_tr)
        Xs_tr = np.clip((X3_tr - sc.mean_) / np.maximum(sc.scale_, EPS), -4.5, 4.5)
        clf = LogisticRegression(C=c_cand, penalty="l2", max_iter=1000, solver="lbfgs")
        clf.fit(Xs_tr, y3_tr)
        p_val = _predict_d5_parity(X3_val, sc.mean_.tolist(), sc.scale_.tolist(), clf.coef_[0].tolist(), float(clf.intercept_[0]))
        vb, _ = _brier_and_wr(p_val, y3_val_spot)
        print(f"  [Val] M3 C={c_cand}: val_brier={vb:.6f}")
        if vb < best_val_brier3:
            best_val_brier3 = vb
            best_c3 = c_cand
            best_pipe3 = (sc, clf)

    assert best_pipe3 is not None
    sc3_bnb, clf3_bnb = best_pipe3
    p3_val_bnb = _predict_d5_parity(X3_val, sc3_bnb.mean_.tolist(), sc3_bnb.scale_.tolist(), clf3_bnb.coef_[0].tolist(), float(clf3_bnb.intercept_[0]))
    val_nocasc = X3_val[:, 34] < 0.5
    best_thr3 = 0.57
    best_thr_score = -999.0
    for thr_cand in (0.55, 0.56, 0.57, 0.58, 0.60):
        conf_v = np.where(p3_val_bnb >= 0.5, p3_val_bnb, 1.0 - p3_val_bnb)
        mask_v = val_nocasc & (conf_v >= thr_cand)
        nv = int(np.sum(mask_v))
        if nv < 100:
            continue
        wv = int(np.sum(((p3_val_bnb[mask_v] >= 0.5).astype(np.int32)) == y3_val_spot[mask_v]))
        ci_lo_v, _ = wilson_ci(wv, nv)
        print(f"  [Val] M3 thr={thr_cand:.2f}: n={nv}, wr={wv/nv:.4f}, ci_lo={ci_lo_v:.4f}")
        if ci_lo_v > best_thr_score:
            best_thr_score = ci_lo_v
            best_thr3 = thr_cand

    p3_ho_bnb = _predict_d5_parity(X3_ho, sc3_bnb.mean_.tolist(), sc3_bnb.scale_.tolist(), clf3_bnb.coef_[0].tolist(), float(clf3_bnb.intercept_[0]))

    def _eval_d5_selective(p_arr: np.ndarray, X_arr: np.ndarray, thr: float) -> dict[str, Any]:
        brier_s, wr_all_s = _brier_and_wr(p_arr, y3_ho_spot)
        conf = np.where(p_arr >= 0.5, p_arr, 1.0 - p_arr)
        mask = (X_arr[:, 34] < 0.5) & (conf >= thr)
        n = int(np.sum(mask))
        pred = (p_arr[mask] >= 0.5).astype(np.int32)
        w_spot = int(np.sum(pred == y3_ho_spot[mask])) if n > 0 else 0
        w_idx = int(np.sum(pred == y3_ho_idx[mask])) if n > 0 else 0
        ci_s = wilson_ci(w_spot, n)
        ci_i = wilson_ci(w_idx, n)
        return {
            "brier": round(brier_s, 6),
            "all_wr": round(wr_all_s, 4),
            "thr": thr,
            "n": n,
            "spot_wins": w_spot,
            "spot_wr": round(w_spot / n, 4) if n > 0 else 0.0,
            "spot_ci_lo": round(ci_s[0], 4),
            "spot_ci_hi": round(ci_s[1], 4),
            "spot_ev52": round(_ev_binance_at52(w_spot, n), 4),
            "idx_wins": w_idx,
            "idx_wr": round(w_idx / n, 4) if n > 0 else 0.0,
            "idx_ci_lo": round(ci_i[0], 4),
            "idx_ci_hi": round(ci_i[1], 4),
            "idx_ev52": round(_ev_binance_at52(w_idx, n), 4),
        }

    m3_before = _eval_d5_selective(p3_ho_btc, X3_ho, float(btc_d5_cfg.get("confidence_threshold", 0.57)))
    m3_after = _eval_d5_selective(p3_ho_bnb, X3_ho, best_thr3)
    m3_promote = (m3_after["brier"] < m3_before["brier"]) or (m3_after["spot_wr"] > m3_before["spot_wr"])
    print(f"Model 3 Holdout BEFORE (BTC): {m3_before}")
    print(f"Model 3 Holdout AFTER  (BNB): {m3_after} -> PROMOTE={m3_promote}")

    if m3_promote:
        new_d5_cfg = {
            "model_version": "binance-d5-selective-v2-bnb",
            "trained_on": f"BNBUSDT 1m Train ({len(X3_tr)} rounds)",
            "validated_on": f"BNBUSDT 1m Val ({len(X3_val)} rounds)",
            "selected_C": best_c3,
            "val_brier": round(best_val_brier3, 6),
            "confidence_threshold": best_thr3,
            "exclude_cascade": True,
            "holdout_n": len(y3_ho_spot),
            "holdout_brier": m3_after["brier"],
            "feature_names": btc_d5_cfg["feature_names"],
            "scaler_mean": [round(float(x), 8) for x in sc3_bnb.mean_],
            "scaler_scale": [round(float(x), 8) for x in sc3_bnb.scale_],
            "coef": [round(float(x), 8) for x in clf3_bnb.coef_[0]],
            "intercept": round(float(clf3_bnb.intercept_[0]), 8),
        }
        btc_d5_path.write_text(json.dumps(new_d5_cfg, indent=2), encoding="utf-8")

    # Audit B3_VWAP240_Z2.0_S2.0_REV on BNB Blind Holdout (Spot & Index)
    b3_n = 0
    b3_w_spot = 0
    b3_w_idx = 0
    for ep in holdout_epochs:
        meta = round_meta[ep]
        now_ms = meta["e_ms"]
        i1 = bisect_right(opens_1m, now_ms - 60_000)
        if1 = bisect_right(opens_fut, now_ms - 60_000)
        ii1 = bisect_right(opens_idx, now_ms - 60_000)
        scan_b3 = detect_binance_post_round_and_counter_patterns(
            bars_1m=spot_bars[max(0, i1 - 310) : i1],
            fut_bars_1m=fut_bars[max(0, if1 - 310) : if1],
            index_bars_1m=idx_bars[max(0, ii1 - 310) : ii1],
            now_ms=now_ms,
            tau_sec=300.0,
            active_strike=meta["strike_spot"],
            spot_price=meta["strike_spot"],
            settlement_venue="BINANCE_SPOT",
        )
        b3_pat = next((p for p in scan_b3.patterns if p.id == "B3_VWAP240_Z2.0_S2.0_REV"), None)
        if b3_pat is not None:
            b3_n += 1
            pred_up = 1 if b3_pat.direction == "UP" else 0
            if pred_up == meta["y_spot"]:
                b3_w_spot += 1
            if pred_up == meta["y_idx"]:
                b3_w_idx += 1
    b3_ci_s = wilson_ci(b3_w_spot, b3_n)
    b3_ci_i = wilson_ci(b3_w_idx, b3_n)
    b3_audit = {
        "n": b3_n,
        "spot_wins": b3_w_spot,
        "spot_wr": round(b3_w_spot / b3_n, 4) if b3_n > 0 else 0.0,
        "spot_ci_lo": round(b3_ci_s[0], 4),
        "spot_ev52": round(_ev_binance_at52(b3_w_spot, b3_n), 4),
        "idx_wins": b3_w_idx,
        "idx_wr": round(b3_w_idx / b3_n, 4) if b3_n > 0 else 0.0,
        "idx_ci_lo": round(b3_ci_i[0], 4),
        "idx_ev52": round(_ev_binance_at52(b3_w_idx, b3_n), 4),
    }
    print(f"B3_VWAP240_Z2.0_S2.0_REV Holdout Audit: {b3_audit}")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "days_back": DAYS_BACK,
        "total_rounds": n_ep,
        "train_rounds": len(train_epochs),
        "val_rounds": len(val_epochs),
        "holdout_rounds": len(holdout_epochs),
        "train_range": [_iso(train_epochs[0] * 1000), _iso(train_epochs[-1] * 1000)],
        "holdout_range": [_iso(holdout_epochs[0] * 1000), _iso(holdout_epochs[-1] * 1000)],
        "model_1_prob": {"before": m1_before, "after": m1_after, "promoted": m1_promote},
        "model_2_early_4m30": {
            "before": {"brier": round(b2_before, 6), "wr": round(wr2_before, 4), "buckets": buckets2_before},
            "after": {"brier": round(b2_after, 6), "wr": round(wr2_after, 4), "selected_C": best_c2, "buckets": buckets2_after},
            "promoted": m2_promote,
            "blended_4m30_before": {"brier": round(blend_b_before, 6), "wr": round(blend_wr_before, 4), "buckets": blend_buckets_before},
            "blended_4m30_after": {"brier": round(blend_b_after, 6), "wr": round(blend_wr_after, 4), "buckets": blend_buckets_after},
        },
        "model_3_d5_selective": {"before": m3_before, "after": m3_after, "promoted": m3_promote},
        "b3_vwap240_holdout": b3_audit,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    (ARTIFACTS_DIR / "bnb_retrain_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# BNBUSDT Retrain & Blind Holdout Report",
        f"- Generated: `{summary['generated_at']}` (elapsed `{summary['elapsed_sec']}s`)",
        f"- Data: `{DAYS_BACK}` days BNBUSDT 1m (`{n_ep}` 5m rounds) -> Train `{len(train_epochs)}` | 60m Purge | Val `{len(val_epochs)}` | 60m Purge | Blind Holdout `{len(holdout_epochs)}`",
        "",
        "## Model 1 — `ProbabilityModel` (`bayes-multifeed-t5-v4-bnb`)",
        f"- Promoted: `{m1_promote}`",
        f"- Holdout Before (BTC): Overall Brier `{m1_before['overall_brier']}`, WR `{m1_before['overall_wr']*100:.2f}%`, @4:00 Brier `{m1_before['by_m']['@4:00']['brier']}` WR `{m1_before['by_m']['@4:00']['wr']*100:.2f}%`",
        f"- Holdout After (BNB):  Overall Brier `{m1_after['overall_brier']}`, WR `{m1_after['overall_wr']*100:.2f}%`, @4:00 Brier `{m1_after['by_m']['@4:00']['brier']}` WR `{m1_after['by_m']['@4:00']['wr']*100:.2f}%`",
        "",
        "## Model 2 — `EARLY_4M30` (`@4:00` L2 Logistic)",
        f"- Promoted: `{m2_promote}` (Best C on Val: `{best_c2}`)",
        f"- Holdout M2 Before (BTC): Brier `{b2_before:.6f}`, WR `{wr2_before*100:.2f}%` | 60-70%: `{buckets2_before['60-70%']['wr']*100:.2f}%` (n={buckets2_before['60-70%']['n']}) | >=70%: `{buckets2_before['>=70%']['wr']*100:.2f}%` (n={buckets2_before['>=70%']['n']})",
        f"- Holdout M2 After (BNB):  Brier `{b2_after:.6f}`, WR `{wr2_after*100:.2f}%` | 60-70%: `{buckets2_after['60-70%']['wr']*100:.2f}%` (n={buckets2_after['60-70%']['n']}) | >=70%: `{buckets2_after['>=70%']['wr']*100:.2f}%` (n={buckets2_after['>=70%']['n']})",
        f"- Blended 0.6*M2+0.4*M1 Before: Brier `{blend_b_before:.6f}`, WR `{blend_wr_before*100:.2f}%`, 60-70% `{blend_buckets_before['60-70%']['wr']*100:.2f}%` vs >=70% `{blend_buckets_before['>=70%']['wr']*100:.2f}%`",
        f"- Blended 0.6*M2+0.4*M1 After:  Brier `{blend_b_after:.6f}`, WR `{blend_wr_after*100:.2f}%`, 60-70% `{blend_buckets_after['60-70%']['wr']*100:.2f}%` (n={blend_buckets_after['60-70%']['n']}) vs >=70% `{blend_buckets_after['>=70%']['wr']*100:.2f}%` (n={blend_buckets_after['>=70%']['n']})",
        "",
        "## Model 3 — `D5_BINANCE_SELECTIVE` (`@5:00`)",
        f"- Promoted: `{m3_promote}` (Best C=`{best_c3}`, Val Thr=`{best_thr3}`)",
        f"- Holdout Before (BTC): Brier `{m3_before['brier']}`, n=`{m3_before['n']}`, Spot WR `{m3_before['spot_wr']*100:.2f}%` (CI_lo `{m3_before['spot_ci_lo']*100:.1f}%`, EV `{m3_before['spot_ev52']:+.4f}`), Index WR `{m3_before['idx_wr']*100:.2f}%`",
        f"- Holdout After (BNB):  Brier `{m3_after['brier']}`, n=`{m3_after['n']}`, Spot WR `{m3_after['spot_wr']*100:.2f}%` (CI_lo `{m3_after['spot_ci_lo']*100:.1f}%`, EV `{m3_after['spot_ev52']:+.4f}`), Index WR `{m3_after['idx_wr']*100:.2f}%`",
        "",
        "## `B3_VWAP240_Z2.0_S2.0_REV` Holdout Audit",
        f"- n=`{b3_audit['n']}`, Spot WR `{b3_audit['spot_wr']*100:.2f}%` (CI_lo `{b3_audit['spot_ci_lo']*100:.1f}%`, EV `{b3_audit['spot_ev52']:+.4f}`), Index WR `{b3_audit['idx_wr']*100:.2f}%`",
    ]
    (ARTIFACTS_DIR / "bnb_retrain_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nSaved artifacts/bnb_retrain_metrics.json and artifacts/bnb_retrain_report.md")


if __name__ == "__main__":
    main()
