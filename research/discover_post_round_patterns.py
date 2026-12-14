from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.quant.risk import wilson_ci

TRAIN_EVAL_START = 1791417600  # 2026-10-08T00:00:00Z
VAL_EVAL_START = 1794808800    # 2026-11-16T06:00:00Z

FEE_RATE = 0.05
BENCHMARK_ASKS = (0.51, 0.52, 0.53)
EPS = 1e-9


def compute_taker_fee(p: float, fee_rate: float = FEE_RATE) -> float:
    return fee_rate * p * (1.0 - p)


def compute_ev_metrics(wins: int, n: int) -> dict[str, Any]:
    """Compute WR, Wilson 95% CI, and post-fee Net EV across realistic @5:00 asks."""
    wr = (wins / n) if n > 0 else 0.0
    ci_lo, ci_hi = wilson_ci(wins, n)
    ev_table: dict[str, dict[str, float]] = {}
    for p in BENCHMARK_ASKS:
        fee = compute_taker_fee(p, FEE_RATE)
        eff_taker = p + fee + 0.01
        eff_noslip = p + fee
        eff_maker = p
        ev_taker = wr - eff_taker
        ev_noslip = wr - eff_noslip
        ev_maker = wr - eff_maker
        ev_table[f"p_{int(round(p * 100))}"] = {
            "ask": p,
            "fee": round(fee, 6),
            "eff_taker_slip01": round(eff_taker, 6),
            "eff_taker_slip00": round(eff_noslip, 6),
            "ev_taker_slip01": round(ev_taker, 5),
            "ev_taker_slip00": round(ev_noslip, 5),
            "ev_maker_0fee": round(ev_maker, 5),
            "roi_taker_slip01": round(ev_taker / eff_taker, 5) if n > 0 else 0.0,
            "roi_taker_slip00": round(ev_noslip / eff_noslip, 5) if n > 0 else 0.0,
        }
    return {
        "n": int(n),
        "wins": int(wins),
        "wr": round(wr, 4),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "ev": ev_table,
    }


def _rolling_mean(arr: np.ndarray, w: int, exclude_current: bool = False) -> np.ndarray:
    """Strictly causal rolling mean using cumulative sum."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    if exclude_current:
        # mean of [i-w : i]
        for i in range(w, n):
            out[i] = (cs[i] - cs[i - w]) / w
    else:
        # mean of [i-w+1 : i+1]
        for i in range(w - 1, n):
            out[i] = (cs[i + 1] - cs[i + 1 - w]) / w
    return out


def _rolling_std(arr: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(arr).rolling(w, min_periods=w).std(ddof=0).to_numpy(dtype=np.float64)
    return s


def _ema(arr: np.ndarray, period: int) -> np.ndarray:
    out = np.empty(len(arr), dtype=np.float64)
    if len(arr) == 0:
        return out
    alpha = 2.0 / (period + 1.0)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    atr = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return atr
    atr[period - 1] = float(np.mean(tr[:period]))
    alpha = 1.0 / period
    for i in range(period, n):
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr[i]
    return atr


def _wilder_rsi(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    rsi = np.full(n, 50.0, dtype=np.float64)
    if n <= period:
        return rsi
    diff = np.diff(close, prepend=close[0])
    gain = np.maximum(diff, 0.0)
    loss = np.maximum(-diff, 0.0)
    avg_g = float(np.mean(gain[1 : period + 1]))
    avg_l = float(np.mean(loss[1 : period + 1]))
    rs = avg_g / max(avg_l, EPS)
    rsi[period] = 100.0 - (100.0 / (1.0 + rs))
    alpha = 1.0 / period
    for i in range(period + 1, n):
        avg_g = (1.0 - alpha) * avg_g + alpha * gain[i]
        avg_l = (1.0 - alpha) * avg_l + alpha * loss[i]
        if avg_l <= EPS and avg_g <= EPS:
            rsi[i] = 50.0
        elif avg_l <= EPS:
            rsi[i] = 100.0
        else:
            rsi[i] = 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    return rsi


def _wilder_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    adx = np.full(n, 20.0, dtype=np.float64)
    if n < 2 * period + 2:
        return adx
    tr = np.zeros(n, dtype=np.float64)
    pdm = np.zeros(n, dtype=np.float64)
    ndm = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        pdm[i] = up if (up > dn and up > 0.0) else 0.0
        ndm[i] = dn if (dn > up and dn > 0.0) else 0.0
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    atr = np.zeros(n, dtype=np.float64)
    sp = np.zeros(n, dtype=np.float64)
    sn = np.zeros(n, dtype=np.float64)
    atr[period] = np.sum(tr[1 : period + 1])
    sp[period] = np.sum(pdm[1 : period + 1])
    sn[period] = np.sum(ndm[1 : period + 1])
    dx = np.zeros(n, dtype=np.float64)
    for i in range(period + 1, n):
        atr[i] = atr[i - 1] - (atr[i - 1] / period) + tr[i]
        sp[i] = sp[i - 1] - (sp[i - 1] / period) + pdm[i]
        sn[i] = sn[i - 1] - (sn[i - 1] / period) + ndm[i]
        pdi = 100.0 * sp[i] / max(atr[i], EPS)
        ndi = 100.0 * sn[i] / max(atr[i], EPS)
        dx[i] = 100.0 * abs(pdi - ndi) / max(pdi + ndi, EPS)
    first_adx = 2 * period
    adx[first_adx] = float(np.mean(dx[period + 1 : first_adx + 1]))
    for i in range(first_adx + 1, n):
        adx[i] = ((adx[i - 1] * (period - 1)) + dx[i]) / period
    return adx


@dataclass
class SplitData:
    name: str
    df: pd.DataFrame
    # 1m arrays (length N1)
    open_s: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    tb: np.ndarray
    fo: np.ndarray
    fh: np.ndarray
    fl: np.ndarray
    fc: np.ndarray
    fv: np.ndarray
    ftb: np.ndarray
    io: np.ndarray
    ic: np.ndarray
    mo: np.ndarray
    mc: np.ndarray
    # Derived 1m primitives
    rng: np.ndarray
    body: np.ndarray
    abs_body: np.ndarray
    uw: np.ndarray
    lw: np.ndarray
    sgn: np.ndarray
    ret1: np.ndarray
    tbr_spot: np.ndarray
    vd_spot: np.ndarray
    tbr_fut: np.ndarray
    vd_fut: np.ndarray
    bs: np.ndarray
    bm: np.ndarray
    ig: np.ndarray
    atr14: np.ndarray
    atr100: np.ndarray
    rsi2: np.ndarray
    rsi14: np.ndarray
    adx14: np.ndarray
    ema20: np.ndarray
    ema50: np.ndarray
    ema200: np.ndarray
    bb_mu: np.ndarray
    bb_sd: np.ndarray
    pct_b20: np.ndarray
    pct_b25: np.ndarray
    rvol20: np.ndarray
    fut_rvol20: np.ndarray
    z_vwap60: np.ndarray
    z_vwap240: np.ndarray
    z_vd1: np.ndarray
    z_vd3: np.ndarray
    z_vd5: np.ndarray
    z_vd15: np.ndarray
    z_fvd1: np.ndarray
    z_fvd5: np.ndarray
    z_fvd15: np.ndarray
    z_bs60: np.ndarray
    z_bs240: np.ndarray
    z_bm60: np.ndarray
    sd20_ret: np.ndarray
    streak_1m: np.ndarray  # positive = consecutive green, negative = consecutive red
    # 5m bar arrays (each row corresponds to a complete 5m bar ending at bar5_end_idx)
    b5_open_s: np.ndarray
    b5_o: np.ndarray
    b5_h: np.ndarray
    b5_l: np.ndarray
    b5_c: np.ndarray
    b5_v: np.ndarray
    b5_tb: np.ndarray
    b5_vd: np.ndarray
    b5_tbr: np.ndarray
    b5_rng: np.ndarray
    b5_body: np.ndarray
    b5_abs_body: np.ndarray
    b5_uw: np.ndarray
    b5_lw: np.ndarray
    b5_sgn: np.ndarray
    b5_atr14: np.ndarray
    b5_rsi2: np.ndarray
    b5_rsi14: np.ndarray
    b5_adx14: np.ndarray
    b5_ema20: np.ndarray
    b5_ema50: np.ndarray
    b5_pct_b20: np.ndarray
    b5_rvol20: np.ndarray
    b5_z_vwap12: np.ndarray
    b5_z_vwap48: np.ndarray
    b5_streak: np.ndarray
    # Round evaluation indices (strictly >= eval_start_epoch, complete 5m round)
    round_t_idx: np.ndarray       # index t in 1m array of round open (open_s[t] % 300 == 0)
    round_prev5_idx: np.ndarray   # index k in 5m array of finalized prior 5m bar M_{-1}
    round_y_spot: np.ndarray      # 1 if c[t+4] >= o[t] else 0
    round_y_index: np.ndarray     # 1 if ic[t+4] >= io[t] else 0


def load_split_data(name: str, csv_path: Path, eval_start_epoch: int) -> SplitData:
    df = pd.read_csv(csv_path)
    open_s = (df["open_time_ms"].to_numpy(dtype=np.int64) // 1000)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    tb = df["taker_buy_base_vol"].to_numpy(dtype=np.float64)
    fo = df["fut_open"].to_numpy(dtype=np.float64)
    fh = df["fut_high"].to_numpy(dtype=np.float64)
    fl = df["fut_low"].to_numpy(dtype=np.float64)
    fc = df["fut_close"].to_numpy(dtype=np.float64)
    fv = df["fut_volume"].to_numpy(dtype=np.float64)
    ftb = df["fut_taker_buy_base_vol"].to_numpy(dtype=np.float64)
    io = df["index_open"].to_numpy(dtype=np.float64)
    ic = df["index_close"].to_numpy(dtype=np.float64)
    mo = df["mark_open"].to_numpy(dtype=np.float64)
    mc = df["mark_close"].to_numpy(dtype=np.float64)

    rng = np.maximum(h - l, EPS)
    body = c - o
    abs_body = np.abs(body)
    uw = np.maximum(0.0, h - np.maximum(o, c))
    lw = np.maximum(0.0, np.minimum(o, c) - l)
    sgn = np.where(body > 0.0, 1, np.where(body < 0.0, -1, 0))
    ret1 = np.zeros_like(c)
    ret1[1:] = np.log(np.maximum(c[1:], EPS) / np.maximum(c[:-1], EPS))

    tbr_spot = np.clip(tb / np.maximum(v, EPS), 0.0, 1.0)
    vd_spot = 2.0 * tb - v
    tbr_fut = np.clip(ftb / np.maximum(fv, EPS), 0.0, 1.0)
    vd_fut = 2.0 * ftb - fv

    bs = 1e4 * (fc - c) / np.maximum(c, EPS)
    bm = 1e4 * (mc - ic) / np.maximum(ic, EPS)
    ig = 1e4 * (ic - c) / np.maximum(c, EPS)

    atr14 = _wilder_atr(h, l, c, 14)
    atr100 = _wilder_atr(h, l, c, 100)
    rsi2 = _wilder_rsi(c, 2)
    rsi14 = _wilder_rsi(c, 14)
    adx14 = _wilder_adx(h, l, c, 14)
    ema20 = _ema(c, 20)
    ema50 = _ema(c, 50)
    ema200 = _ema(c, 200)

    bb_mu = _rolling_mean(c, 20, exclude_current=False)
    bb_sd = _rolling_std(c, 20)
    pct_b20 = (c - (bb_mu - 2.0 * bb_sd)) / np.maximum(4.0 * bb_sd, EPS)
    pct_b25 = (c - (bb_mu - 2.5 * bb_sd)) / np.maximum(5.0 * bb_sd, EPS)

    v_mean20_prev = _rolling_mean(v, 20, exclude_current=True)
    rvol20 = v / np.maximum(v_mean20_prev, EPS)
    fv_mean20_prev = _rolling_mean(fv, 20, exclude_current=True)
    fut_rvol20 = fv / np.maximum(fv_mean20_prev, EPS)

    tp = (h + l + c) / 3.0
    tp_v = tp * np.maximum(v, 0.0)
    vwap60 = _rolling_mean(tp_v, 60) / np.maximum(_rolling_mean(v, 60), EPS)
    vwap240 = _rolling_mean(tp_v, 240) / np.maximum(_rolling_mean(v, 240), EPS)
    z_vwap60 = (c - vwap60) / np.maximum(_rolling_std(c - vwap60, 60), EPS)
    z_vwap240 = (c - vwap240) / np.maximum(_rolling_std(c - vwap240, 240), EPS)

    def _roll_sum_z(arr: np.ndarray, w: int, z_win: int = 60) -> np.ndarray:
        s = pd.Series(arr).rolling(w, min_periods=w).sum().to_numpy(dtype=np.float64)
        mu = pd.Series(s).rolling(z_win, min_periods=z_win).mean().shift(1).to_numpy(dtype=np.float64)
        sd = pd.Series(s).rolling(z_win, min_periods=z_win).std(ddof=0).shift(1).to_numpy(dtype=np.float64)
        return (s - mu) / np.maximum(sd, EPS)

    z_vd1 = _roll_sum_z(vd_spot, 1, 60)
    z_vd3 = _roll_sum_z(vd_spot, 3, 60)
    z_vd5 = _roll_sum_z(vd_spot, 5, 60)
    z_vd15 = _roll_sum_z(vd_spot, 15, 60)
    z_fvd1 = _roll_sum_z(vd_fut, 1, 60)
    z_fvd5 = _roll_sum_z(vd_fut, 5, 60)
    z_fvd15 = _roll_sum_z(vd_fut, 15, 60)

    z_bs60 = (bs - _rolling_mean(bs, 60)) / np.maximum(_rolling_std(bs, 60), EPS)
    z_bs240 = (bs - _rolling_mean(bs, 240)) / np.maximum(_rolling_std(bs, 240), EPS)
    z_bm60 = (bm - _rolling_mean(bm, 60)) / np.maximum(_rolling_std(bm, 60), EPS)
    sd20_ret = _rolling_std(ret1, 20)

    streak_1m = np.zeros(len(c), dtype=np.int32)
    for i in range(len(c)):
        if sgn[i] > 0:
            streak_1m[i] = (streak_1m[i - 1] + 1) if (i > 0 and streak_1m[i - 1] > 0) else 1
        elif sgn[i] < 0:
            streak_1m[i] = (streak_1m[i - 1] - 1) if (i > 0 and streak_1m[i - 1] < 0) else -1
        else:
            streak_1m[i] = 0

    # Build deterministic finalized 5m bars
    idx_by_sec = {int(s): i for i, s in enumerate(open_s)}
    b5_epochs: list[int] = []
    b5_o_l, b5_h_l, b5_l_l, b5_c_l, b5_v_l, b5_tb_l = [], [], [], [], [], []
    epoch_to_b5_idx: dict[int, int] = {}

    first_5m = ((int(open_s[0]) // 300) + 1) * 300 if (int(open_s[0]) % 300 != 0) else int(open_s[0])
    last_5m = (int(open_s[-1]) // 300) * 300
    for ep in range(first_5m, last_5m + 1, 300):
        idxs = [idx_by_sec.get(ep + m * 60) for m in range(5)]
        if any(x is None for x in idxs):
            continue
        i0 = idxs[0]
        assert i0 is not None
        if idxs != [i0 + m for m in range(5)]:
            continue
        epoch_to_b5_idx[ep] = len(b5_epochs)
        b5_epochs.append(ep)
        b5_o_l.append(o[i0])
        b5_h_l.append(float(np.max(h[i0 : i0 + 5])))
        b5_l_l.append(float(np.min(l[i0 : i0 + 5])))
        b5_c_l.append(c[i0 + 4])
        b5_v_l.append(float(np.sum(v[i0 : i0 + 5])))
        b5_tb_l.append(float(np.sum(tb[i0 : i0 + 5])))

    b5_open_s = np.asarray(b5_epochs, dtype=np.int64)
    b5_o = np.asarray(b5_o_l, dtype=np.float64)
    b5_h = np.asarray(b5_h_l, dtype=np.float64)
    b5_l = np.asarray(b5_l_l, dtype=np.float64)
    b5_c = np.asarray(b5_c_l, dtype=np.float64)
    b5_v = np.asarray(b5_v_l, dtype=np.float64)
    b5_tb = np.asarray(b5_tb_l, dtype=np.float64)
    b5_vd = 2.0 * b5_tb - b5_v
    b5_tbr = np.clip(b5_tb / np.maximum(b5_v, EPS), 0.0, 1.0)
    b5_rng = np.maximum(b5_h - b5_l, EPS)
    b5_body = b5_c - b5_o
    b5_abs_body = np.abs(b5_body)
    b5_uw = np.maximum(0.0, b5_h - np.maximum(b5_o, b5_c))
    b5_lw = np.maximum(0.0, np.minimum(b5_o, b5_c) - b5_l)
    b5_sgn = np.where(b5_body > 0.0, 1, np.where(b5_body < 0.0, -1, 0))
    b5_atr14 = _wilder_atr(b5_h, b5_l, b5_c, 14)
    b5_rsi2 = _wilder_rsi(b5_c, 2)
    b5_rsi14 = _wilder_rsi(b5_c, 14)
    b5_adx14 = _wilder_adx(b5_h, b5_l, b5_c, 14)
    b5_ema20 = _ema(b5_c, 20)
    b5_ema50 = _ema(b5_c, 50)
    b5_bb_mu = _rolling_mean(b5_c, 20)
    b5_bb_sd = _rolling_std(b5_c, 20)
    b5_pct_b20 = (b5_c - (b5_bb_mu - 2.0 * b5_bb_sd)) / np.maximum(4.0 * b5_bb_sd, EPS)
    b5_rvol20 = b5_v / np.maximum(_rolling_mean(b5_v, 20, exclude_current=True), EPS)
    b5_tp_v = ((b5_h + b5_l + b5_c) / 3.0) * np.maximum(b5_v, 0.0)
    b5_vwap12 = _rolling_mean(b5_tp_v, 12) / np.maximum(_rolling_mean(b5_v, 12), EPS)
    b5_vwap48 = _rolling_mean(b5_tp_v, 48) / np.maximum(_rolling_mean(b5_v, 48), EPS)
    b5_z_vwap12 = (b5_c - b5_vwap12) / np.maximum(_rolling_std(b5_c - b5_vwap12, 12), EPS)
    b5_z_vwap48 = (b5_c - b5_vwap48) / np.maximum(_rolling_std(b5_c - b5_vwap48, 48), EPS)

    b5_streak = np.zeros(len(b5_c), dtype=np.int32)
    for i in range(len(b5_c)):
        if b5_sgn[i] > 0:
            b5_streak[i] = (b5_streak[i - 1] + 1) if (i > 0 and b5_streak[i - 1] > 0) else 1
        elif b5_sgn[i] < 0:
            b5_streak[i] = (b5_streak[i - 1] - 1) if (i > 0 and b5_streak[i - 1] < 0) else -1

    # Valid round opens >= eval_start_epoch with sufficient warmup (t >= 250 and prev5 >= 50)
    r_t, r_p5, r_ys, r_yi = [], [], [], []
    for ep, b5i in epoch_to_b5_idx.items():
        if ep < eval_start_epoch:
            continue
        t = idx_by_sec.get(ep)
        if t is None or t < 250:
            continue
        prev5 = epoch_to_b5_idx.get(ep - 300)
        if prev5 is None or prev5 < 50:
            continue
        if t + 4 >= len(c) or open_s[t + 4] != ep + 240:
            continue
        r_t.append(t)
        r_p5.append(prev5)
        r_ys.append(1 if c[t + 4] >= o[t] else 0)
        r_yi.append(1 if ic[t + 4] >= io[t] else 0)

    return SplitData(
        name=name,
        df=df,
        open_s=open_s,
        o=o,
        h=h,
        l=l,
        c=c,
        v=v,
        tb=tb,
        fo=fo,
        fh=fh,
        fl=fl,
        fc=fc,
        fv=fv,
        ftb=ftb,
        io=io,
        ic=ic,
        mo=mo,
        mc=mc,
        rng=rng,
        body=body,
        abs_body=abs_body,
        uw=uw,
        lw=lw,
        sgn=sgn,
        ret1=ret1,
        tbr_spot=tbr_spot,
        vd_spot=vd_spot,
        tbr_fut=tbr_fut,
        vd_fut=vd_fut,
        bs=bs,
        bm=bm,
        ig=ig,
        atr14=atr14,
        atr100=atr100,
        rsi2=rsi2,
        rsi14=rsi14,
        adx14=adx14,
        ema20=ema20,
        ema50=ema50,
        ema200=ema200,
        bb_mu=bb_mu,
        bb_sd=bb_sd,
        pct_b20=pct_b20,
        pct_b25=pct_b25,
        rvol20=rvol20,
        fut_rvol20=fut_rvol20,
        z_vwap60=z_vwap60,
        z_vwap240=z_vwap240,
        z_vd1=z_vd1,
        z_vd3=z_vd3,
        z_vd5=z_vd5,
        z_vd15=z_vd15,
        z_fvd1=z_fvd1,
        z_fvd5=z_fvd5,
        z_fvd15=z_fvd15,
        z_bs60=z_bs60,
        z_bs240=z_bs240,
        z_bm60=z_bm60,
        sd20_ret=sd20_ret,
        streak_1m=streak_1m,
        b5_open_s=b5_open_s,
        b5_o=b5_o,
        b5_h=b5_h,
        b5_l=b5_l,
        b5_c=b5_c,
        b5_v=b5_v,
        b5_tb=b5_tb,
        b5_vd=b5_vd,
        b5_tbr=b5_tbr,
        b5_rng=b5_rng,
        b5_body=b5_body,
        b5_abs_body=b5_abs_body,
        b5_uw=b5_uw,
        b5_lw=b5_lw,
        b5_sgn=b5_sgn,
        b5_atr14=b5_atr14,
        b5_rsi2=b5_rsi2,
        b5_rsi14=b5_rsi14,
        b5_adx14=b5_adx14,
        b5_ema20=b5_ema20,
        b5_ema50=b5_ema50,
        b5_pct_b20=b5_pct_b20,
        b5_rvol20=b5_rvol20,
        b5_z_vwap12=b5_z_vwap12,
        b5_z_vwap48=b5_z_vwap48,
        b5_streak=b5_streak,
        round_t_idx=np.asarray(r_t, dtype=np.int64),
        round_prev5_idx=np.asarray(r_p5, dtype=np.int64),
        round_y_spot=np.asarray(r_ys, dtype=np.int32),
        round_y_index=np.asarray(r_yi, dtype=np.int32),
    )


def eval_signal_array(
    sig: np.ndarray,  # +1 UP, -1 DOWN, 0 NONE
    y_spot: np.ndarray,
    y_index: np.ndarray,
) -> dict[str, Any]:
    active = sig != 0
    n = int(np.sum(active))
    if n == 0:
        empty = compute_ev_metrics(0, 0)
        return {
            "spot": empty,
            "index": empty,
            "n_up": 0,
            "wr_up": 0.0,
            "n_down": 0,
            "wr_down": 0.0,
        }
    pred_up = sig[active] == 1
    wins_spot = int(np.sum((pred_up & (y_spot[active] == 1)) | ((~pred_up) & (y_spot[active] == 0))))
    wins_idx = int(np.sum((pred_up & (y_index[active] == 1)) | ((~pred_up) & (y_index[active] == 0))))

    up_mask = sig == 1
    dn_mask = sig == -1
    n_up = int(np.sum(up_mask))
    n_dn = int(np.sum(dn_mask))
    w_up = int(np.sum(y_spot[up_mask] == 1)) if n_up > 0 else 0
    w_dn = int(np.sum(y_spot[dn_mask] == 0)) if n_dn > 0 else 0
    return {
        "spot": compute_ev_metrics(wins_spot, n),
        "index": compute_ev_metrics(wins_idx, n),
        "n_up": n_up,
        "wr_up": round(w_up / n_up, 4) if n_up > 0 else 0.0,
        "n_down": n_dn,
        "wr_down": round(w_dn / n_dn, 4) if n_dn > 0 else 0.0,
    }


def _compute_double_top_bottom(sd: SplitData, t_arr: np.ndarray, round_num_filter: bool = False) -> np.ndarray:
    """Strictly causal Double Top / Double Bottom over [t-20 : t-1]."""
    sig = np.zeros(len(t_arr), dtype=np.int8)
    for k, t in enumerate(t_arr):
        end = t - 1  # latest finalized 1m bar
        start = end - 19
        atr = sd.atr14[end]
        if not np.isfinite(atr) or atr <= EPS:
            continue
        lows = sd.l[start : end + 1]
        highs = sd.h[start : end + 1]
        c_end = sd.c[end]
        # Double Bottom: recent low near end (last 3 bars) matches an earlier low (>=4 bars earlier)
        idx_b_rel = int(np.argmin(lows[-3:])) + (len(lows) - 3)
        if idx_b_rel >= 5:
            lb = lows[idx_b_rel]
            earlier_lows = lows[: idx_b_rel - 3]
            idx_a_rel = int(np.argmin(earlier_lows))
            la = earlier_lows[idx_a_rel]
            mid_high = float(np.max(highs[idx_a_rel : idx_b_rel + 1]))
            if abs(la - lb) <= 0.30 * atr and (mid_high - max(la, lb)) >= 0.80 * atr:
                if c_end > lb + 0.15 * atr and sd.sgn[end] > 0:
                    if not round_num_filter or min(lb % 500.0, 500.0 - (lb % 500.0)) <= 50.0:
                        sig[k] = 1
                        continue
        # Double Top symmetric
        idx_b_rel = int(np.argmax(highs[-3:])) + (len(highs) - 3)
        if idx_b_rel >= 5:
            hb = highs[idx_b_rel]
            earlier_highs = highs[: idx_b_rel - 3]
            idx_a_rel = int(np.argmax(earlier_highs))
            ha = earlier_highs[idx_a_rel]
            mid_low = float(np.min(lows[idx_a_rel : idx_b_rel + 1]))
            if abs(ha - hb) <= 0.30 * atr and (min(ha, hb) - mid_low) >= 0.80 * atr:
                if c_end < hb - 0.15 * atr and sd.sgn[end] < 0:
                    if not round_num_filter or min(hb % 500.0, 500.0 - (hb % 500.0)) <= 50.0:
                        sig[k] = -1
    return sig


def evaluate_all_at_5m_open(sd: SplitData) -> dict[str, dict[str, Any]]:
    """Evaluate Families A, B, C, D1-D3 at @5:00 round open (t=0s, strictly <= t-1)."""
    t = sd.round_t_idx
    p = sd.round_prev5_idx
    i1 = t - 1      # finalized 1m bar t-1
    i2 = t - 2      # t-2
    i3 = t - 3      # t-3
    p1 = p          # finalized 5m bar M_{-1}
    p2 = p - 1      # M_{-2}
    p3 = p - 2      # M_{-3}

    results: dict[str, tuple[str, str, np.ndarray]] = {}

    def add(rule_id: str, family: str, desc: str, sig: np.ndarray) -> None:
        results[rule_id] = (family, desc, sig.astype(np.int8))

    # ==================== FAMILY A (5m & 1m) ====================
    # A1: Pin Bar / Hammer / Shooting Star / Hanging Man / Inverted Hammer
    for tf_name, idx, o, h, l, c, rng, body, absb, uw, lw, atr, pctb, zw in [
        ("5m", p1, sd.b5_o, sd.b5_h, sd.b5_l, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body, sd.b5_uw, sd.b5_lw, sd.b5_atr14, sd.b5_pct_b20, sd.b5_z_vwap12),
        ("1m", i1, sd.o, sd.h, sd.l, sd.c, sd.rng, sd.body, sd.abs_body, sd.uw, sd.lw, sd.atr14, sd.pct_b20, sd.z_vwap60),
    ]:
        for alpha in (2.0, 2.5, 3.0):
            beta = 0.20
            bull_pin = (lw[idx] >= alpha * np.maximum(absb[idx], 0.05 * rng[idx])) & (uw[idx] <= beta * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.5 * atr[idx])
            bear_pin = (uw[idx] >= alpha * np.maximum(absb[idx], 0.05 * rng[idx])) & (lw[idx] <= beta * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.5 * atr[idx])
            add(f"A1_PIN_RAW_{tf_name}_a{alpha:.1f}", "A1", f"Raw Pin Bar ({tf_name}, wick>={alpha}x body)", np.where(bull_pin, 1, np.where(bear_pin, -1, 0)))

        # Filtered Hammer / Shooting Star (prior trend + BB/VWAP extreme)
        prior_down = (c[idx - 1] - c[idx - 6]) < -1.0 * atr[idx]
        prior_up = (c[idx - 1] - c[idx - 6]) > 1.0 * atr[idx]
        hammer_f = (lw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (uw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.6 * atr[idx]) & prior_down & ((pctb[idx] < 0.15) | (zw[idx] <= -1.5))
        sstar_f = (uw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (lw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.6 * atr[idx]) & prior_up & ((pctb[idx] > 0.85) | (zw[idx] >= 1.5))
        add(f"A1_PIN_FILTERED_{tf_name}", "A1", f"Filtered Hammer/ShootingStar ({tf_name}, trend+BB/VWAP)", np.where(hammer_f, 1, np.where(sstar_f, -1, 0)))

        # Inverted Hammer / Hanging Man (raw trend-conditioned)
        inv_hammer = (uw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (lw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & prior_down
        hang_man = (lw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (uw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & prior_up
        add(f"A1_INVHAM_HANGMAN_{tf_name}", "A1", f"Inverted Hammer / Hanging Man ({tf_name})", np.where(inv_hammer, 1, np.where(hang_man, -1, 0)))

    # A2: Bullish / Bearish Engulfing
    for tf_name, idx1, idx2, o, c, body, absb, atr, rvol, vd in [
        ("5m", p1, p2, sd.b5_o, sd.b5_c, sd.b5_body, sd.b5_abs_body, sd.b5_atr14, sd.b5_rvol20, sd.b5_vd),
        ("1m", i1, i2, sd.o, sd.c, sd.body, sd.abs_body, sd.atr14, sd.rvol20, sd.vd_spot),
    ]:
        for eta in (1.0, 1.25):
            bull_eng = (body[idx2] < 0) & (body[idx1] > 0) & (o[idx1] <= c[idx2] + 0.05 * atr[idx1]) & (c[idx1] >= o[idx2]) & (absb[idx1] >= eta * absb[idx2]) & (absb[idx2] >= 0.2 * atr[idx1])
            bear_eng = (body[idx2] > 0) & (body[idx1] < 0) & (o[idx1] >= c[idx2] - 0.05 * atr[idx1]) & (c[idx1] <= o[idx2]) & (absb[idx1] >= eta * absb[idx2]) & (absb[idx2] >= 0.2 * atr[idx1])
            add(f"A2_ENGULF_RAW_{tf_name}_e{eta:.2f}", "A2", f"Raw Engulfing ({tf_name}, eta={eta})", np.where(bull_eng, 1, np.where(bear_eng, -1, 0)))
            if eta == 1.0:
                prior_dn = (c[idx2] - c[idx2 - 5]) < -0.8 * atr[idx1]
                prior_up = (c[idx2] - c[idx2 - 5]) > 0.8 * atr[idx1]
                bull_f = bull_eng & prior_dn & (rvol[idx1] >= 1.5) & (vd[idx1] > 0)
                bear_f = bear_eng & prior_up & (rvol[idx1] >= 1.5) & (vd[idx1] < 0)
                add(f"A2_ENGULF_FILTERED_{tf_name}", "A2", f"Filtered Engulfing ({tf_name}, trend+RVOL>=1.5+VD)", np.where(bull_f, 1, np.where(bear_f, -1, 0)))

    # A3: Morning / Evening Star
    for tf_name, idx1, idx2, idx3, o, c, rng, body, absb, atr, pctb in [
        ("5m", p1, p2, p3, sd.b5_o, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body, sd.b5_atr14, sd.b5_pct_b20),
        ("1m", i1, i2, i3, sd.o, sd.c, sd.rng, sd.body, sd.abs_body, sd.atr14, sd.pct_b20),
    ]:
        ms = (body[idx3] < 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (rng[idx3] >= 0.8 * atr[idx1]) & (absb[idx2] <= 0.30 * rng[idx3]) & (body[idx1] > 0) & (c[idx1] >= o[idx3] - 0.5 * absb[idx3])
        es = (body[idx3] > 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (rng[idx3] >= 0.8 * atr[idx1]) & (absb[idx2] <= 0.30 * rng[idx3]) & (body[idx1] < 0) & (c[idx1] <= o[idx3] + 0.5 * absb[idx3])
        add(f"A3_STAR_RAW_{tf_name}", "A3", f"Morning/Evening Star Raw ({tf_name})", np.where(ms, 1, np.where(es, -1, 0)))
        ms_f = ms & (pctb[idx2] < 0.05) & (pctb[idx1] > 0.05)
        es_f = es & (pctb[idx2] > 0.95) & (pctb[idx1] < 0.95)
        add(f"A3_STAR_BB_FILTERED_{tf_name}", "A3", f"Morning/Evening Star + BB Sweep ({tf_name})", np.where(ms_f, 1, np.where(es_f, -1, 0)))

    # A4: Three Inside Up / Down
    for tf_name, idx1, idx2, idx3, o, c, rng, body, absb, rvol, vd in [
        ("5m", p1, p2, p3, sd.b5_o, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body, sd.b5_rvol20, sd.b5_vd),
        ("1m", i1, i2, i3, sd.o, sd.c, sd.rng, sd.body, sd.abs_body, sd.rvol20, sd.vd_spot),
    ]:
        ti_up = (body[idx3] < 0) & (absb[idx3] >= 0.5 * rng[idx3]) & (body[idx2] > 0) & (np.maximum(o[idx2], c[idx2]) <= o[idx3]) & (np.minimum(o[idx2], c[idx2]) >= c[idx3]) & (c[idx1] > o[idx3])
        ti_dn = (body[idx3] > 0) & (absb[idx3] >= 0.5 * rng[idx3]) & (body[idx2] < 0) & (np.maximum(o[idx2], c[idx2]) <= c[idx3]) & (np.minimum(o[idx2], c[idx2]) >= o[idx3]) & (c[idx1] < o[idx3])
        add(f"A4_THREE_INSIDE_RAW_{tf_name}", "A4", f"Three Inside Up/Down Raw ({tf_name})", np.where(ti_up, 1, np.where(ti_dn, -1, 0)))
        ti_up_f = ti_up & (vd[idx1] > 0) & (rvol[idx1] >= 1.2)
        ti_dn_f = ti_dn & (vd[idx1] < 0) & (rvol[idx1] >= 1.2)
        add(f"A4_THREE_INSIDE_FILT_{tf_name}", "A4", f"Three Inside + RVOL+VD ({tf_name})", np.where(ti_up_f, 1, np.where(ti_dn_f, -1, 0)))

    # A5: Three White Soldiers / Black Crows (Continuation vs Exhaustion Fade)
    for tf_name, idx1, idx2, idx3, c, rng, body, absb, uw, lw, atr in [
        ("5m", p1, p2, p3, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body, sd.b5_uw, sd.b5_lw, sd.b5_atr14),
        ("1m", i1, i2, i3, sd.c, sd.rng, sd.body, sd.abs_body, sd.uw, sd.lw, sd.atr14),
    ]:
        tws = (body[idx3] > 0) & (body[idx2] > 0) & (body[idx1] > 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (absb[idx2] >= 0.55 * rng[idx2]) & (absb[idx1] >= 0.55 * rng[idx1]) & (c[idx1] > c[idx2]) & (c[idx2] > c[idx3]) & (uw[idx1] <= 0.25 * rng[idx1])
        tbc = (body[idx3] < 0) & (body[idx2] < 0) & (body[idx1] < 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (absb[idx2] >= 0.55 * rng[idx2]) & (absb[idx1] >= 0.55 * rng[idx1]) & (c[idx1] < c[idx2]) & (c[idx2] < c[idx3]) & (lw[idx1] <= 0.25 * rng[idx1])
        add(f"A5_3SOLDIERS_CONT_{tf_name}", "A5", f"Three Soldiers/Crows Continuation ({tf_name})", np.where(tws, 1, np.where(tbc, -1, 0)))
        add(f"A5_3SOLDIERS_FADE_{tf_name}", "A5", f"Three Soldiers/Crows Exhaustion Fade ({tf_name})", np.where(tws, -1, np.where(tbc, 1, 0)))
        move3 = np.abs(c[idx1] - c[idx3 - 1])
        add(f"A5_3SOLDIERS_FADE_STRETCH_{tf_name}", "A5", f"Three Soldiers/Crows Fade >2*ATR ({tf_name})", np.where(tws & (move3 > 2.0 * atr[idx1]), -1, np.where(tbc & (move3 > 2.0 * atr[idx1]), 1, 0)))

    # A6: Marubozu (Continuation vs Blow-off Fade)
    for tf_name, idx, body, absb, rng, atr, zw in [
        ("5m", p1, sd.b5_body, sd.b5_abs_body, sd.b5_rng, sd.b5_atr14, sd.b5_z_vwap12),
        ("1m", i1, sd.body, sd.abs_body, sd.rng, sd.atr14, sd.z_vwap60),
    ]:
        for kappa in (1.2, 1.5, 2.0):
            mb_bull = (body[idx] > 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= kappa * atr[idx])
            mb_bear = (body[idx] < 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= kappa * atr[idx])
            add(f"A6_MARUBOZU_CONT_{tf_name}_k{kappa:.1f}", "A6", f"Marubozu Continuation ({tf_name}, R>={kappa}ATR)", np.where(mb_bull, 1, np.where(mb_bear, -1, 0)))
            if kappa >= 1.5:
                add(f"A6_MARUBOZU_FADE_{tf_name}_k{kappa:.1f}", "A6", f"Marubozu Naked Fade ({tf_name}, R>={kappa}ATR)", np.where(mb_bull, -1, np.where(mb_bear, 1, 0)))
        blow_bull = (body[idx] > 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= 2.0 * atr[idx]) & (zw[idx] >= 2.0)
        blow_bear = (body[idx] < 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= 2.0 * atr[idx]) & (zw[idx] <= -2.0)
        add(f"A6_MARUBOZU_BLOWOFF_FADE_{tf_name}", "A6", f"Marubozu Blow-off Fade ({tf_name}, R>=2ATR & |Z_VWAP|>=2)", np.where(blow_bull, -1, np.where(blow_bear, 1, 0)))

    # A7: Inside Bar Breakout vs Fakeout
    for tf_name, idx1, idx2, idx3, h, l, c in [
        ("5m", p1, p2, p3, sd.b5_h, sd.b5_l, sd.b5_c),
        ("1m", i1, i2, i3, sd.h, sd.l, sd.c),
    ]:
        inside = (h[idx2] <= h[idx3]) & (l[idx2] >= l[idx3])
        brk_up = inside & (c[idx1] > h[idx3])
        brk_dn = inside & (c[idx1] < l[idx3])
        add(f"A7_INSIDE_BREAKOUT_{tf_name}", "A7", f"Inside Bar Breakout ({tf_name})", np.where(brk_up, 1, np.where(brk_dn, -1, 0)))
        fake_up = inside & (l[idx1] < l[idx3]) & (c[idx1] > l[idx3])
        fake_dn = inside & (h[idx1] > h[idx3]) & (c[idx1] < h[idx3])
        add(f"A7_INSIDE_FAKEOUT_{tf_name}", "A7", f"Inside Bar Fakeout Trap ({tf_name})", np.where(fake_up, 1, np.where(fake_dn, -1, 0)))

    # A8: Double Top / Bottom
    add("A8_DOUBLE_TOP_BOT_1m", "A8", "Double Top/Bottom (1m 20-bar)", _compute_double_top_bottom(sd, t, round_num_filter=False))
    add("A8_DOUBLE_TOP_BOT_500_1m", "A8", "Double Top/Bottom near $500 round level", _compute_double_top_bottom(sd, t, round_num_filter=True))

    # A9: Exhaustion Gap / Shock Proxy
    gap = (sd.o[i1] - sd.c[i2]) / np.maximum(sd.atr14[i1], EPS)
    shock = np.abs(sd.ret1[i1]) / np.maximum(sd.sd20_ret[i1], EPS)
    ex_bull = ((gap <= -0.30) | ((sd.ret1[i1] < 0) & (shock >= 3.0))) & (sd.lw[i1] >= 0.35 * sd.rng[i1])
    ex_bear = ((gap >= 0.30) | ((sd.ret1[i1] > 0) & (shock >= 3.0))) & (sd.uw[i1] >= 0.35 * sd.rng[i1])
    add("A9_EXHAUSTION_GAP_SHOCK_1m", "A9", "Exhaustion Gap / 3-Sigma Shock + Rejection Wick (1m)", np.where(ex_bull, 1, np.where(ex_bear, -1, 0)))

    # ==================== FAMILY B (Counter-Trend Exhaustion) ====================
    # B1: Consecutive Color Streak Fade
    for k_star in (3, 4, 5, 6):
        add(f"B1_STREAK_1m_K{k_star}", "B1", f"1m Color Streak Fade K>={k_star}", np.where(sd.streak_1m[i1] <= -k_star, 1, np.where(sd.streak_1m[i1] >= k_star, -1, 0)))
        for theta in (1.5, 2.5):
            move_k = np.abs(sd.c[i1] - sd.c[i1 - k_star])
            up_m = (sd.streak_1m[i1] <= -k_star) & (move_k >= theta * sd.atr14[i1])
            dn_m = (sd.streak_1m[i1] >= k_star) & (move_k >= theta * sd.atr14[i1])
            add(f"B1_STREAK_1m_K{k_star}_ATR{theta:.1f}", "B1", f"1m Streak K>={k_star} & move>={theta}*ATR", np.where(up_m, 1, np.where(dn_m, -1, 0)))

    for k5_star in (2, 3, 4):
        add(f"B1_STREAK_5m_K{k5_star}", "B1", f"5m Color Streak Fade K>={k5_star}", np.where(sd.b5_streak[p1] <= -k5_star, 1, np.where(sd.b5_streak[p1] >= k5_star, -1, 0)))
        move5 = np.abs(sd.b5_c[p1] - sd.b5_c[p1 - k5_star])
        add(f"B1_STREAK_5m_K{k5_star}_ATR1.5", "B1", f"5m Streak K>={k5_star} & move>=1.5*ATR5", np.where((sd.b5_streak[p1] <= -k5_star) & (move5 >= 1.5 * sd.b5_atr14[p1]), 1, np.where((sd.b5_streak[p1] >= k5_star) & (move5 >= 1.5 * sd.b5_atr14[p1]), -1, 0)))

    # B2: Connors RSI(2) + BB(20) Close-Back-Inside
    for kbb_name, pctb in [("2.0", sd.pct_b20), ("2.5", sd.pct_b25)]:
        for rho in (5, 10, 15):
            dip_prev = (pctb[i2] < 0.0) | (pctb[i3] < 0.0)
            rip_prev = (pctb[i2] > 1.0) | (pctb[i3] > 1.0)
            rsi_lo = (sd.rsi2[i2] <= rho) | (sd.rsi2[i3] <= rho)
            rsi_hi = (sd.rsi2[i2] >= 100.0 - rho) | (sd.rsi2[i3] >= 100.0 - rho)
            b2_up = dip_prev & rsi_lo & (pctb[i1] > 0.0) & (sd.sgn[i1] > 0)
            b2_dn = rip_prev & rsi_hi & (pctb[i1] < 1.0) & (sd.sgn[i1] < 0)
            add(f"B2_RSI2_BB{kbb_name}_r{rho}_1m", "B2", f"RSI(2)<={rho} + BB({kbb_name}) Close-Inside (1m)", np.where(b2_up, 1, np.where(b2_dn, -1, 0)))
            add(f"B2_RSI2_BB{kbb_name}_r{rho}_ADX25_1m", "B2", f"RSI(2)<={rho} + BB({kbb_name}) + ADX<25 (1m)", np.where(b2_up & (sd.adx14[i1] < 25.0), 1, np.where(b2_dn & (sd.adx14[i1] < 25.0), -1, 0)))

    # 5m B2
    b5_b2_up = ((sd.b5_pct_b20[p2] < 0.0) | (sd.b5_pct_b20[p3] < 0.0)) & ((sd.b5_rsi2[p2] <= 10.0) | (sd.b5_rsi2[p3] <= 10.0)) & (sd.b5_pct_b20[p1] > 0.0) & (sd.b5_sgn[p1] > 0)
    b5_b2_dn = ((sd.b5_pct_b20[p2] > 1.0) | (sd.b5_pct_b20[p3] > 1.0)) & ((sd.b5_rsi2[p2] >= 90.0) | (sd.b5_rsi2[p3] >= 90.0)) & (sd.b5_pct_b20[p1] < 1.0) & (sd.b5_sgn[p1] < 0)
    add("B2_RSI2_BB2.0_r10_5m", "B2", "RSI(2)<=10 + BB(2.0) Close-Inside (5m)", np.where(b5_b2_up, 1, np.where(b5_b2_dn, -1, 0)))

    # B3: VWAP Z-Score & ATR Stretch
    for w_name, zw in [("60", sd.z_vwap60), ("240", sd.z_vwap240)]:
        for z_star in (1.8, 2.0, 2.5):
            for s_star in (1.5, 2.0, 2.5):
                atr_stretch = (sd.c[i1] - sd.ema20[i1]) / np.maximum(sd.atr14[i1], EPS)
                up_b3 = (zw[i1] <= -z_star) & (atr_stretch <= -s_star)
                dn_b3 = (zw[i1] >= z_star) & (atr_stretch >= s_star)
                add(f"B3_VWAP{w_name}_Z{z_star}_S{s_star}_RAW", "B3", f"VWAP({w_name}) Z>={z_star} & EMA20-ATR>={s_star}", np.where(up_b3, 1, np.where(dn_b3, -1, 0)))
                up_rev = up_b3 & ((sd.sgn[i1] > 0) | (sd.lw[i1] > 1.5 * sd.abs_body[i1]))
                dn_rev = dn_b3 & ((sd.sgn[i1] < 0) | (sd.uw[i1] > 1.5 * sd.abs_body[i1]))
                add(f"B3_VWAP{w_name}_Z{z_star}_S{s_star}_REV", "B3", f"VWAP({w_name}) Z>={z_star} & ATR>={s_star} + ReversalBar", np.where(up_rev, 1, np.where(dn_rev, -1, 0)))

    # B4: Volume Climax + Rejection Wick
    for L in (5, 10, 15):
        for theta in (1.5, 2.0):
            for lam in (2.0, 2.5, 3.0):
                for w_star in (0.55, 0.65):
                    prior_dn = (sd.c[i2] - sd.c[i1 - L]) < -theta * sd.atr14[i1]
                    prior_up = (sd.c[i2] - sd.c[i1 - L]) > theta * sd.atr14[i1]
                    climax_up = prior_dn & (sd.rvol20[i1] >= lam) & ((sd.lw[i1] / sd.rng[i1]) >= w_star)
                    climax_dn = prior_up & (sd.rvol20[i1] >= lam) & ((sd.uw[i1] / sd.rng[i1]) >= w_star)
                    add(f"B4_CLIMAX_L{L}_t{theta}_v{lam}_w{int(w_star*100)}", "B4", f"Climax RVOL>={lam} + Wick>={int(w_star*100)}% after {L}m {theta}ATR", np.where(climax_up, 1, np.where(climax_dn, -1, 0)))

    # B5: Selling/Buying Exhaustion + Passive Absorption
    for lam in (2.0, 2.5):
        for tau_low in (0.30, 0.35, 0.40):
            small_body = (sd.abs_body[i1] <= 0.25 * sd.atr14[i1]) | (sd.abs_body[i1] <= 0.25 * sd.rng[i1])
            prior_dn = (sd.c[i2] - sd.c[i1 - 5]) < -0.5 * sd.atr14[i1]
            prior_up = (sd.c[i2] - sd.c[i1 - 5]) > 0.5 * sd.atr14[i1]
            abs_up = (sd.rvol20[i1] >= lam) & small_body & (sd.tbr_spot[i1] <= tau_low) & prior_dn
            abs_dn = (sd.rvol20[i1] >= lam) & small_body & (sd.tbr_spot[i1] >= 1.0 - tau_low) & prior_up
            add(f"B5_ABSORB_1m_v{lam}_t{int(tau_low*100)}", "B5", f"Absorption 1m RVOL>={lam} + SmallBody + TBR<={tau_low}", np.where(abs_up, 1, np.where(abs_dn, -1, 0)))

    # 5m absorption
    b5_sb = sd.b5_abs_body[p1] <= 0.25 * sd.b5_rng[p1]
    b5_abs_up = (sd.b5_rvol20[p1] >= 1.8) & b5_sb & (sd.b5_tbr[p1] <= 0.42) & (sd.b5_c[p2] < sd.b5_c[p2 - 3])
    b5_abs_dn = (sd.b5_rvol20[p1] >= 1.8) & b5_sb & (sd.b5_tbr[p1] >= 0.58) & (sd.b5_c[p2] > sd.b5_c[p2 - 3])
    add("B5_ABSORB_5m_v1.8", "B5", "Absorption 5m RVOL>=1.8 + SmallBody + TBR extreme", np.where(b5_abs_up, 1, np.where(b5_abs_dn, -1, 0)))

    # ==================== FAMILY C (Orderflow & Microstructure) ====================
    # C1: Taker Flow Overshoot Fade (and Continuation check)
    for m, z_vd in [(1, sd.z_vd1), (3, sd.z_vd3), (5, sd.z_vd5)]:
        tbr_m = np.array([float(np.sum(sd.tb[idx - m + 1 : idx + 1]) / max(np.sum(sd.v[idx - m + 1 : idx + 1]), EPS)) for idx in i1])
        disp_m = (sd.c[i1] - sd.c[i1 - m]) / np.maximum(sd.atr14[i1], EPS)
        ov_dn = (tbr_m > 0.62) & (z_vd[i1] > 1.8) & (disp_m > 1.2)
        ov_up = (tbr_m < 0.38) & (z_vd[i1] < -1.8) & (disp_m < -1.2)
        add(f"C1_TAKER_OVERSHOOT_FADE_m{m}", "C1", f"Taker Flow Overshoot Fade ({m}m)", np.where(ov_up, 1, np.where(ov_dn, -1, 0)))
        add(f"C1_TAKER_OVERSHOOT_CONT_m{m}", "C1", f"Taker Flow Overshoot Continuation ({m}m)", np.where(ov_up, -1, np.where(ov_dn, 1, 0)))

    # C2: Spot vs Perp CVD Divergence
    for w, z_s, z_f in [(5, sd.z_vd5, sd.z_fvd5), (15, sd.z_vd15, sd.z_fvd15)]:
        disp_w = (sd.c[i1] - sd.c[i1 - w]) / np.maximum(sd.atr14[i1], EPS)
        perp_fomo_dn = (disp_w > 1.0) & (z_f[i1] >= 1.5) & ((z_s[i1] <= 0.0) | ((z_f[i1] - z_s[i1]) >= 1.5))
        perp_fomo_up = (disp_w < -1.0) & (z_f[i1] <= -1.5) & ((z_s[i1] >= 0.0) | ((z_s[i1] - z_f[i1]) >= 1.5))
        add(f"C2_CVD_DIV_PERP_FADE_w{w}", "C2", f"Spot vs Perp CVD Divergence Fade ({w}m)", np.where(perp_fomo_up, 1, np.where(perp_fomo_dn, -1, 0)))

    # Bullish Spot Absorption / Bearish Distribution
    spot_acc_up = (sd.c[i1] < sd.c[i1 - 5]) & (sd.z_vd5[i1] > 0.75) & (sd.z_fvd5[i1] < 0.0)
    spot_dist_dn = (sd.c[i1] > sd.c[i1 - 5]) & (sd.z_vd5[i1] < -0.75) & (sd.z_fvd5[i1] > 0.0)
    add("C2_SPOT_ABSORB_VS_PRICE_5m", "C2", "Spot CVD vs Price Divergence (5m Absorption)", np.where(spot_acc_up, 1, np.where(spot_dist_dn, -1, 0)))

    # C3: Futures-Spot & Mark-Index Basis Stretch (Fade vs Follow)
    for w_name, zb in [("60", sd.z_bs60), ("240", sd.z_bs240)]:
        ret5 = sd.c[i1] - sd.c[i1 - 5]
        add(f"C3_BASIS_STRETCH_FADE_{w_name}", "C3", f"Fut-Spot Basis |Z|>2.0 Fade ({w_name}m)", np.where((zb[i1] <= -2.0) & (ret5 < 0), 1, np.where((zb[i1] >= 2.0) & (ret5 > 0), -1, 0)))
        add(f"C3_BASIS_FOLLOW_{w_name}", "C3", f"Fut-Spot Basis |Z|>=2.0 Lead-Lag Follow ({w_name}m)", np.where(zb[i1] >= 2.0, 1, np.where(zb[i1] <= -2.0, -1, 0)))
    add("C3_MARK_INDEX_STRETCH_FADE_60", "C3", "Mark-Index Basis |Z|>2.0 Fade (60m)", np.where(sd.z_bm60[i1] <= -2.0, 1, np.where(sd.z_bm60[i1] >= 2.0, -1, 0)))

    # C4: Cross-Exchange Index / Futures Lead-Lag
    r_fut_1m = np.log(np.maximum(sd.fc[i1], EPS) / np.maximum(sd.fc[i2], EPS))
    lead_1m_bps = 1e4 * (r_fut_1m - sd.ret1[i1])
    for dbps in (1.5, 3.0, 5.0):
        add(f"C4_INDEX_SPOT_LEAD_{dbps}bps", "C4", f"Index-Spot Gap |IG|>={dbps} bps Follow", np.where(sd.ig[i1] >= dbps, 1, np.where(sd.ig[i1] <= -dbps, -1, 0)))
        add(f"C4_FUT_SPOT_1m_LEAD_{dbps}bps", "C4", f"1m Fut-Spot Return Lead >={dbps} bps Follow", np.where(lead_1m_bps >= dbps, 1, np.where(lead_1m_bps <= -dbps, -1, 0)))
        add(f"C4_FUT_SPOT_1m_LEAD_FADE_{dbps}bps", "C4", f"1m Fut-Spot Return Lead >={dbps} bps Fade", np.where(lead_1m_bps >= dbps, -1, np.where(lead_1m_bps <= -dbps, 1, 0)))

    # C5: 5m Calendar-Boundary Flow Impulse
    v_prev4 = (sd.v[i2] + sd.v[i3] + sd.v[t - 4] + sd.v[t - 5]) / 4.0
    rvol_end = sd.v[i1] / np.maximum(v_prev4, EPS)
    add("C5_CALENDAR_IMPULSE_CONT", "C5", "5m Boundary RVOL_end>=1.8 + Fut TBR Continuation", np.where((rvol_end >= 1.8) & (sd.sgn[i1] > 0) & (sd.tbr_fut[i1] > 0.55), 1, np.where((rvol_end >= 1.8) & (sd.sgn[i1] < 0) & (sd.tbr_fut[i1] < 0.45), -1, 0)))
    add("C5_CALENDAR_IMPULSE_FADE", "C5", "5m Boundary RVOL_end>=1.8 + Fut TBR Exhaustion Fade", np.where((rvol_end >= 1.8) & (sd.sgn[i1] > 0) & (sd.tbr_fut[i1] > 0.55), -1, np.where((rvol_end >= 1.8) & (sd.sgn[i1] < 0) & (sd.tbr_fut[i1] < 0.45), 1, 0)))

    # ==================== FAMILY D (Composites) ====================
    regime_ok = (sd.atr14[i1] / np.maximum(sd.atr100[i1], EPS)) < 2.0
    anti_trap_up = ~((sd.fut_rvol20[i1] > 3.0) & (sd.z_vd1[i1] < -2.0) & (sd.z_fvd1[i1] < -2.0) & (sd.abs_body[i1] > 0.85 * sd.rng[i1]))
    anti_trap_dn = ~((sd.fut_rvol20[i1] > 3.0) & (sd.z_vd1[i1] > 2.0) & (sd.z_fvd1[i1] > 2.0) & (sd.abs_body[i1] > 0.85 * sd.rng[i1]))

    # D1: Extreme Exhaustion + Absorption + Flow Divergence
    exh_up = (sd.streak_1m[i1] <= -3) | (sd.z_vwap60[i1] <= -1.8)
    exh_dn = (sd.streak_1m[i1] >= 3) | (sd.z_vwap60[i1] >= 1.8)
    pin_or_abs_up = ((sd.lw[i1] >= 2.0 * np.maximum(sd.abs_body[i1], 0.05 * sd.rng[i1])) | ((sd.rvol20[i1] >= 1.8) & (sd.abs_body[i1] <= 0.30 * sd.atr14[i1]) & (sd.tbr_spot[i1] <= 0.38)))
    pin_or_abs_dn = ((sd.uw[i1] >= 2.0 * np.maximum(sd.abs_body[i1], 0.05 * sd.rng[i1])) | ((sd.rvol20[i1] >= 1.8) & (sd.abs_body[i1] <= 0.30 * sd.atr14[i1]) & (sd.tbr_spot[i1] >= 0.62)))
    flow_up = (sd.z_vd1[i1] <= -1.5) | ((sd.z_fvd5[i1] <= -1.2) & (sd.z_vd5[i1] >= -0.2))
    flow_dn = (sd.z_vd1[i1] >= 1.5) | ((sd.z_fvd5[i1] >= 1.2) & (sd.z_vd5[i1] <= 0.2))
    add("D1_EXHAUSTION_ABSORB_COMP", "D1", "Composite D1: Stretch + Pin/Absorption + Flow Divergence + Regime", np.where(exh_up & pin_or_abs_up & flow_up & regime_ok & anti_trap_up, 1, np.where(exh_dn & pin_or_abs_dn & flow_dn & regime_ok & anti_trap_dn, -1, 0)))

    # D2: BB(20) + RSI(2) Close-Back-Inside + Delta Flip
    d2_up = ((sd.pct_b20[i2] < 0.0) | (sd.pct_b20[i3] < 0.0)) & ((sd.rsi2[i2] <= 10.0) | (sd.rsi2[i3] <= 10.0)) & (sd.pct_b20[i1] > 0.0) & (sd.sgn[i1] > 0) & (sd.vd_spot[i1] > 0)
    d2_dn = ((sd.pct_b20[i2] > 1.0) | (sd.pct_b20[i3] > 1.0)) & ((sd.rsi2[i2] >= 90.0) | (sd.rsi2[i3] >= 90.0)) & (sd.pct_b20[i1] < 1.0) & (sd.sgn[i1] < 0) & (sd.vd_spot[i1] < 0)
    add("D2_BB_RSI2_DELTA_FLIP", "D2", "Composite D2: BB(20)+RSI(2) Close-Inside + Spot Delta Flip", np.where(d2_up, 1, np.where(d2_dn, -1, 0)))

    # D3: Anti-Trap Gated Streak/VWAP Fade
    d3_up = (sd.streak_1m[i1] <= -3) & (sd.z_vwap60[i1] <= -1.5) & anti_trap_up & regime_ok
    d3_dn = (sd.streak_1m[i1] >= 3) & (sd.z_vwap60[i1] >= 1.5) & anti_trap_dn & regime_ok
    add("D3_STREAK3_VWAP15_ANTITRAP", "D3", "Composite D3: 1m Streak>=3 + |Z_VWAP60|>=1.5 + Anti-Trap", np.where(d3_up, 1, np.where(d3_dn, -1, 0)))

    # D3b: 5m Exhaustion + 1m Divergence/Reversal Confirmation
    d3b_up = (sd.b5_streak[p1] <= -2) & ((sd.b5_z_vwap12[p1] <= -1.2) | (sd.z_vwap240[i1] <= -1.5)) & ((sd.sgn[i1] > 0) | (sd.lw[i1] >= 1.5 * sd.abs_body[i1])) & anti_trap_up
    d3b_dn = (sd.b5_streak[p1] >= 2) & ((sd.b5_z_vwap12[p1] >= 1.2) | (sd.z_vwap240[i1] >= 1.5)) & ((sd.sgn[i1] < 0) | (sd.uw[i1] >= 1.5 * sd.abs_body[i1])) & anti_trap_dn
    add("D3_5m_EXHAUST_1m_CONFIRM", "D3", "Composite D3b: 5m Streak>=2 + VWAP Stretch + 1m Turn/Wick", np.where(d3b_up, 1, np.where(d3b_dn, -1, 0)))

    # D3c: Spot-Perp Divergence + Multi-Bar Exhaustion
    d3c_up = (sd.z_vwap60[i1] <= -1.5) & (sd.z_fvd5[i1] <= -1.0) & (sd.z_vd5[i1] >= -0.3) & (sd.rsi2[i1] <= 20.0) & anti_trap_up
    d3c_dn = (sd.z_vwap60[i1] >= 1.5) & (sd.z_fvd5[i1] >= 1.0) & (sd.z_vd5[i1] <= 0.3) & (sd.rsi2[i1] >= 80.0) & anti_trap_dn
    add("D3_VWAP_CVD_DIV_RSI2", "D3", "Composite D3c: |Z_VWAP60|>=1.5 + Spot-Perp CVD Div + RSI(2)", np.where(d3c_up, 1, np.where(d3c_dn, -1, 0)))

    out: dict[str, dict[str, Any]] = {}
    for rid, (fam, desc, sig) in results.items():
        metrics = eval_signal_array(sig, sd.round_y_spot, sd.round_y_index)
        out[rid] = {"rule_id": rid, "family": fam, "description": desc, **metrics}
    return out


def build_d4_feature_matrix(sd: SplitData) -> tuple[np.ndarray, list[str]]:
    """Build strictly causal @5:00 feature matrix (<= t-1) for regularized logistic model D4."""
    t = sd.round_t_idx
    p = sd.round_prev5_idx
    i1 = t - 1
    i2 = t - 2
    r_fut_1m = np.log(np.maximum(sd.fc[i1], EPS) / np.maximum(sd.fc[i2], EPS))
    lead_1m_bps = 1e4 * (r_fut_1m - sd.ret1[i1])
    clv_1m = ((sd.c[i1] - sd.l[i1]) - (sd.h[i1] - sd.c[i1])) / sd.rng[i1]
    clv_5m = ((sd.b5_c[p] - sd.b5_l[p]) - (sd.b5_h[p] - sd.b5_c[p])) / sd.b5_rng[p]
    wick_asym_1m = (sd.lw[i1] - sd.uw[i1]) / sd.rng[i1]
    wick_asym_5m = (sd.b5_lw[p] - sd.b5_uw[p]) / sd.b5_rng[p]
    ret_5m_atr = (sd.b5_c[p] - sd.b5_o[p]) / np.maximum(sd.b5_atr14[p], EPS)
    ret_15m_atr = (sd.c[i1] - sd.c[i1 - 15]) / np.maximum(sd.atr14[i1] * math.sqrt(15.0), EPS)

    cols = [
        ("streak_1m", np.clip(sd.streak_1m[i1], -6, 6).astype(np.float64)),
        ("streak_5m", np.clip(sd.b5_streak[p], -5, 5).astype(np.float64)),
        ("z_vwap60", np.clip(sd.z_vwap60[i1], -4.0, 4.0)),
        ("z_vwap240", np.clip(sd.z_vwap240[i1], -4.0, 4.0)),
        ("rsi2_centered", (sd.rsi2[i1] - 50.0) / 50.0),
        ("rsi14_centered", (sd.rsi14[i1] - 50.0) / 50.0),
        ("pct_b20_centered", np.clip(sd.pct_b20[i1] - 0.5, -1.5, 1.5)),
        ("clv_1m", clv_1m),
        ("clv_5m", clv_5m),
        ("wick_asym_1m", wick_asym_1m),
        ("wick_asym_5m", wick_asym_5m),
        ("ret_5m_atr", np.clip(ret_5m_atr, -4.0, 4.0)),
        ("ret_15m_atr", np.clip(ret_15m_atr, -4.0, 4.0)),
        ("z_vd1", np.clip(sd.z_vd1[i1], -4.0, 4.0)),
        ("z_vd5", np.clip(sd.z_vd5[i1], -4.0, 4.0)),
        ("z_fvd1", np.clip(sd.z_fvd1[i1], -4.0, 4.0)),
        ("z_fvd5", np.clip(sd.z_fvd5[i1], -4.0, 4.0)),
        ("cvd_div_5m", np.clip(sd.z_vd5[i1] - sd.z_fvd5[i1], -4.0, 4.0)),
        ("z_bs60", np.clip(sd.z_bs60[i1], -4.0, 4.0)),
        ("z_bm60", np.clip(sd.z_bm60[i1], -4.0, 4.0)),
        ("ig_bps", np.clip(sd.ig[i1], -15.0, 15.0)),
        ("fut_lead_1m_bps", np.clip(lead_1m_bps, -15.0, 15.0)),
    ]
    names = [n for n, _ in cols]
    X = np.column_stack([np.nan_to_num(v, nan=0.0) for _, v in cols])
    return X, names


def evaluate_d4_logistic(train_sd: SplitData, val_sd: SplitData) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit L2 LogisticRegression strictly on Train @5:00 features and evaluate on Train & Val."""
    X_tr, feat_names = build_d4_feature_matrix(train_sd)
    X_va, _ = build_d4_feature_matrix(val_sd)
    y_tr = train_sd.round_y_spot

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    clf = LogisticRegression(C=0.02, max_iter=1000, solver="lbfgs")
    clf.fit(X_tr_s, y_tr)

    p_tr = clf.predict_proba(X_tr_s)[:, 1]
    p_va = clf.predict_proba(X_va_s)[:, 1]

    d4_results: dict[str, Any] = {}
    for thr in (0.52, 0.54, 0.56, 0.58):
        rid = f"D4_LOGIT_CONF_{int(round(thr * 100))}"
        sig_tr = np.where(p_tr >= thr, 1, np.where(p_tr <= (1.0 - thr), -1, 0)).astype(np.int8)
        sig_va = np.where(p_va >= thr, 1, np.where(p_va <= (1.0 - thr), -1, 0)).astype(np.int8)
        d4_results[rid] = {
            "rule_id": rid,
            "family": "D4",
            "description": f"Train-fitted L2 Logistic @5:00 (conf >= {thr:.2f})",
            "train": eval_signal_array(sig_tr, train_sd.round_y_spot, train_sd.round_y_index),
            "val": eval_signal_array(sig_va, val_sd.round_y_spot, val_sd.round_y_index),
        }

    weights_payload = {
        "feature_names": feat_names,
        "scaler_mean": [round(float(x), 8) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 8) for x in scaler.scale_],
        "coef": [round(float(x), 8) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 8),
        "C": 0.02,
    }
    return d4_results, weights_payload


def evaluate_intra_round_counter_trend(sd: SplitData) -> dict[str, dict[str, Any]]:
    """Evaluate counter-trend exhaustion setups at intra-round checkpoints tau in {240, 180, 120, 60}."""
    from app.backtest.simulator import make_mm_quote_proxy
    from app.quant.features import compute_ewma_vol

    out: dict[str, dict[str, Any]] = {}
    for m, tau in ((1, 240), (2, 180), (3, 120), (4, 60)):
        idx = sd.round_t_idx + m - 1  # last finalized 1m bar strictly < now_ms (= t + m*60s)
        idx_prev = idx - 1
        strike = sd.o[sd.round_t_idx]
        disp_atr = (sd.c[idx] - strike) / np.maximum(sd.atr14[idx], EPS)

        setups = {
            f"INTRA_B1_STREAK3_tau{tau}": np.where(
                (sd.streak_1m[idx] <= -3) & (disp_atr <= -0.8), 1,
                np.where((sd.streak_1m[idx] >= 3) & (disp_atr >= 0.8), -1, 0),
            ),
            f"INTRA_B2_RSI2_BB20_tau{tau}": np.where(
                (sd.pct_b20[idx_prev] < 0.0) & (sd.rsi2[idx_prev] <= 10.0) & (sd.pct_b20[idx] > 0.0) & (sd.sgn[idx] > 0) & (disp_atr < 0), 1,
                np.where((sd.pct_b20[idx_prev] > 1.0) & (sd.rsi2[idx_prev] >= 90.0) & (sd.pct_b20[idx] < 1.0) & (sd.sgn[idx] < 0) & (disp_atr > 0), -1, 0),
            ),
            f"INTRA_B3_VWAP_WICK_tau{tau}": np.where(
                (sd.z_vwap60[idx] <= -2.0) & (disp_atr <= -1.0) & (sd.lw[idx] >= 1.5 * sd.abs_body[idx]), 1,
                np.where((sd.z_vwap60[idx] >= 2.0) & (disp_atr >= 1.0) & (sd.uw[idx] >= 1.5 * sd.abs_body[idx]), -1, 0),
            ),
            f"INTRA_B4_CLIMAX_WICK_tau{tau}": np.where(
                (disp_atr <= -1.2) & (sd.rvol20[idx] >= 2.0) & ((sd.lw[idx] / sd.rng[idx]) >= 0.55), 1,
                np.where((disp_atr >= 1.2) & (sd.rvol20[idx] >= 2.0) & ((sd.uw[idx] / sd.rng[idx]) >= 0.55), -1, 0),
            ),
            f"INTRA_C2_CVD_DIV_tau{tau}": np.where(
                (disp_atr <= -0.8) & (sd.z_fvd5[idx] <= -1.2) & (sd.z_vd5[idx] >= 0.0), 1,
                np.where((disp_atr >= 0.8) & (sd.z_fvd5[idx] >= 1.2) & (sd.z_vd5[idx] <= 0.0), -1, 0),
            ),
        }
        for rid, sig in setups.items():
            sig_i8 = sig.astype(np.int8)
            m_res = eval_signal_array(sig_i8, sd.round_y_spot, sd.round_y_index)
            # Compute realistic MM-proxy EV for intra-round contrarian pricing
            active = np.where(sig_i8 != 0)[0]
            mm_asks: list[float] = []
            ev_slip01: list[float] = []
            ev_slip00: list[float] = []
            for k in active:
                t_i = int(idx[k])
                lag_c = sd.c[max(0, t_i - 34) : max(3, t_i - 4)]
                sigma_mm = compute_ewma_vol(lag_c, lam=0.94, sigma_min=0.00025)
                poly = make_mm_quote_proxy(
                    float(sd.c[t_i]),
                    float(strike[k]),
                    tau / 60.0,
                    sigma_mm,
                    int(sd.open_s[sd.round_t_idx[k]]),
                    1.0,
                )
                ask = float(poly.up_best_ask if sig_i8[k] == 1 else poly.down_best_ask)
                fee = compute_taker_fee(ask, FEE_RATE)
                won = 1.0 if ((sig_i8[k] == 1 and sd.round_y_spot[k] == 1) or (sig_i8[k] == -1 and sd.round_y_spot[k] == 0)) else 0.0
                mm_asks.append(ask)
                ev_slip01.append(won - (ask + fee + 0.01))
                ev_slip00.append(won - (ask + fee))
            out[rid] = {
                "rule_id": rid,
                "tau_sec": tau,
                **m_res,
                "mm_proxy": {
                    "avg_ask": round(float(np.mean(mm_asks)), 4) if mm_asks else 0.0,
                    "ev_taker_slip01": round(float(np.mean(ev_slip01)), 5) if ev_slip01 else 0.0,
                    "ev_taker_slip00": round(float(np.mean(ev_slip00)), 5) if ev_slip00 else 0.0,
                },
            }
    return out


FROZEN_RETAIL_RULE_IDS: tuple[str, ...] = (
    "A1_PIN_RAW_5m_a2.0",
    "A1_PIN_RAW_1m_a2.0",
    "A1_PIN_FILTERED_5m",
    "A1_PIN_FILTERED_1m",
    "A1_INVHAM_HANGMAN_5m",
    "A1_INVHAM_HANGMAN_1m",
    "A2_ENGULF_RAW_5m_e1.00",
    "A2_ENGULF_RAW_1m_e1.00",
    "A2_ENGULF_FILTERED_5m",
    "A2_ENGULF_FILTERED_1m",
    "A3_STAR_RAW_5m",
    "A3_STAR_RAW_1m",
    "A4_THREE_INSIDE_RAW_5m",
    "A4_THREE_INSIDE_RAW_1m",
    "A5_3SOLDIERS_CONT_5m",
    "A5_3SOLDIERS_CONT_1m",
    "A5_3SOLDIERS_FADE_1m",
    "A6_MARUBOZU_CONT_5m_k1.5",
    "A6_MARUBOZU_CONT_1m_k1.5",
    "A6_MARUBOZU_BLOWOFF_FADE_5m",
    "A7_INSIDE_BREAKOUT_5m",
    "A7_INSIDE_FAKEOUT_5m",
    "A8_DOUBLE_TOP_BOT_1m",
    "A9_EXHAUSTION_GAP_SHOCK_1m",
)

FROZEN_GENERALIZED_RULE_IDS: tuple[str, ...] = (
    "D4_LOGIT_CONF_58",
    "D4_LOGIT_CONF_56",
    "B3_VWAP240_Z2.0_S2.0_REV",
    "B3_VWAP240_Z2.0_S2.0_RAW",
    "B3_VWAP60_Z2.5_S2.5_RAW",
    "A1_PIN_FILTERED_1m",
    "C1_TAKER_OVERSHOOT_FADE_m3",
    "C3_BASIS_FOLLOW_60",
    "C4_INDEX_SPOT_LEAD_5.0bps",
    "D1_EXHAUSTION_ABSORB_COMP",
    "D3_VWAP_CVD_DIV_RSI2",
    "B1_STREAK_5m_K3_ATR1.5",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_live_module_parity(val_sd: SplitData, val_csv: Path) -> float:
    from app.backtest.data_loader import load_multifeed_csv
    from app.models import KlineBar
    from app.quant.patterns import (
        D4_COEF,
        D4_INTERCEPT,
        D4_SCALER_MEAN,
        D4_SCALER_SCALE,
        detect_post_round_and_counter_patterns,
    )

    X_va, _ = build_d4_feature_matrix(val_sd)
    spot_bars, fut_bars, idx_bars = load_multifeed_csv(val_csv)
    df = pd.read_csv(val_csv)
    mark_bars = [
        KlineBar(
            open_time_ms=int(r.open_time_ms),
            open=float(r.mark_open),
            high=max(float(r.mark_open), float(r.mark_close)),
            low=min(float(r.mark_open), float(r.mark_close)),
            close=float(r.mark_close),
            volume=0.0,
            close_time_ms=int(r.close_time_ms),
            is_closed=True,
        )
        for r in df.itertuples(index=False)
    ]

    max_diff = 0.0
    for k in range(50, min(150, len(val_sd.round_t_idx))):
        t = int(val_sd.round_t_idx[k])
        now_ms = int(spot_bars[t].open_time_ms)
        res = detect_post_round_and_counter_patterns(
            bars_1m=spot_bars[max(0, t - 500) : t + 5],
            fut_bars_1m=fut_bars[max(0, t - 500) : t + 5],
            index_bars_1m=idx_bars[max(0, t - 500) : t + 5],
            mark_bars_1m=mark_bars[max(0, t - 500) : t + 5],
            now_ms=now_ms,
            tau_sec=300.0,
            active_strike=spot_bars[t].open,
            spot_price=spot_bars[t - 1].close,
        )
        z = D4_INTERCEPT + sum(
            w * ((x - m) / s)
            for x, m, s, w in zip(X_va[k], D4_SCALER_MEAN, D4_SCALER_SCALE, D4_COEF)
        )
        p_exp = 1.0 / (1.0 + math.exp(-z))
        max_diff = max(max_diff, abs(res.d4_p_up - p_exp))
    return round(max_diff, 6)


def _format_rule_row_md(rid: str, fam: str, desc: str, tr: dict[str, Any], va: dict[str, Any]) -> str:
    ts = tr["spot"]
    vs = va["spot"]
    vi = va["index"]
    ev51 = vs["ev"]["p_51"]
    ev52 = vs["ev"]["p_52"]
    ev53 = vs["ev"]["p_53"]
    return (
        f"| `{rid}` | {fam} | {desc} | "
        f"{ts['n']} | {ts['wr']*100:.2f}% | [{ts['ci_lo']*100:.1f}%, {ts['ci_hi']*100:.1f}%] | "
        f"{vs['n']} | {vs['wr']*100:.2f}% | [{vs['ci_lo']*100:.1f}%, {vs['ci_hi']*100:.1f}%] | "
        f"{vi['wr']*100:.2f}% | "
        f"{ev51['ev_taker_slip01']:+.4f} / {ev52['ev_taker_slip01']:+.4f} / {ev53['ev_taker_slip01']:+.4f} | "
        f"{ev52['ev_taker_slip00']:+.4f} / {ev52['ev_maker_0fee']:+.4f} |"
    )


def write_discovery_artifacts(
    train_sd: SplitData,
    val_sd: SplitData,
    tr_res: dict[str, dict[str, Any]],
    va_res: dict[str, dict[str, Any]],
    d4_res: dict[str, Any],
    d4_weights: dict[str, Any],
    tr_intra: dict[str, dict[str, Any]],
    va_intra: dict[str, dict[str, Any]],
    parity_max_diff: float,
) -> tuple[Path, Path]:
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    patterns_path = ROOT / "app" / "quant" / "patterns.py"
    patterns_sha256 = _sha256_file(patterns_path)

    # Merge tr_res/va_res with d4_res under unified schema
    merged: dict[str, dict[str, Any]] = {}
    for rid, tr in tr_res.items():
        merged[rid] = {
            "rule_id": rid,
            "family": tr["family"],
            "description": tr["description"],
            "train": {k: v for k, v in tr.items() if k not in ("rule_id", "family", "description")},
            "val": {k: v for k, v in va_res[rid].items() if k not in ("rule_id", "family", "description")},
        }
    for rid, d4 in d4_res.items():
        merged[rid] = d4

    frozen_retail = {rid: merged[rid] for rid in FROZEN_RETAIL_RULE_IDS if rid in merged}
    frozen_generalized = {rid: merged[rid] for rid in FROZEN_GENERALIZED_RULE_IDS if rid in merged}
    frozen_intra = {
        "INTRA_B3_VWAP_WICK_tau180": {
            "rule_id": "INTRA_B3_VWAP_WICK_tau180",
            "family": "INTRA_B3",
            "description": "Intra-round @3:00 (tau=180s) VWAP60 |Z|>=2.0 + |disp|>=1.0 ATR + Rejection Wick >=1.5x body",
            "train": tr_intra["INTRA_B3_VWAP_WICK_tau180"],
            "val": va_intra["INTRA_B3_VWAP_WICK_tau180"],
        }
    }

    freeze_payload = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "discovery_scope": "data/splits/train_1m.csv + data/splits/val_1m.csv ONLY (holdout_sealed untouched)",
        "train_eval_start_epoch": TRAIN_EVAL_START,
        "val_eval_start_epoch": VAL_EVAL_START,
        "train_rounds": int(len(train_sd.round_t_idx)),
        "val_rounds": int(len(val_sd.round_t_idx)),
        "train_base_spot_up_rate": round(float(np.mean(train_sd.round_y_spot)), 4),
        "val_base_spot_up_rate": round(float(np.mean(val_sd.round_y_spot)), 4),
        "train_base_index_up_rate": round(float(np.mean(train_sd.round_y_index)), 4),
        "val_base_index_up_rate": round(float(np.mean(val_sd.round_y_index)), 4),
        "patterns_py_path": "app/quant/patterns.py",
        "patterns_py_sha256": patterns_sha256,
        "parity_check_max_d4_diff": parity_max_diff,
        "fee_schedule": {
            "formula": "0.05 * p * (1 - p)",
            "benchmark_asks": list(BENCHMARK_ASKS),
            "slippage_taker": 0.01,
            "slippage_zero": 0.0,
        },
        "d4_logistic_weights": d4_weights,
        "frozen_retail_rules": frozen_retail,
        "frozen_generalized_rules": frozen_generalized,
        "frozen_intra_round_rules": frozen_intra,
        "all_evaluated_5m_open_rules": merged,
        "all_evaluated_intra_round_rules": {
            rid: {"train": tr_intra[rid], "val": va_intra[rid]} for rid in sorted(tr_intra.keys())
        },
    }
    freeze_path = artifacts_dir / "post_round_patterns_freeze.json"
    freeze_path.write_text(json.dumps(freeze_payload, indent=2), encoding="utf-8")

    # Build Markdown discovery report
    lines: list[str] = [
        "# @5:00 Post-Round & Counter-Trend Empirical Discovery Report (Train & Val ONLY)",
        "",
        f"- **Generated UTC:** `{freeze_payload['frozen_at_utc']}`",
        f"- **Data Isolation:** Strictly `data/splits/train_1m.csv` (`{len(train_sd.round_t_idx)}` rounds, `TRAIN_EVAL_START={TRAIN_EVAL_START}`) and `data/splits/val_1m.csv` (`{len(val_sd.round_t_idx)}` rounds, `VAL_EVAL_START={VAL_EVAL_START}`). **Sealed out-of-time datasets were NEVER opened or referenced.**",
        f"- **Base Rates (UP):** Train Spot `{freeze_payload['train_base_spot_up_rate']*100:.2f}%` / Index `{freeze_payload['train_base_index_up_rate']*100:.2f}%` | Val Spot `{freeze_payload['val_base_spot_up_rate']*100:.2f}%` / Index `{freeze_payload['val_base_index_up_rate']*100:.2f}%`",
        f"- **Causal Module Parity:** `app/quant/patterns.py` SHA256 `{patterns_sha256}` | Max D4 `p_up` diff vs vectorized across 100 Val rounds (with future bars present): `{parity_max_diff:.6f}`",
        "",
        "## 1. Executive Summary",
        "1. **Retail \"98% sure-shot\" standalone candlesticks fail out-of-sample at `@5:00`:** Unfiltered Pin Bar / Hammer / Shooting Star, Bullish/Bearish Engulfing, Morning/Evening Star, Three Inside Up/Down, Three White Soldiers / Black Crows, Marubozu continuation, Inside Bar Breakout/Fakeout, and Double Top/Bottom deliver **42.1%–53.3% WR** across Train and Val—**strictly EV-negative** against Polymarket's `@5:00` taker break-even hurdle (`52.25%–54.25%` without slippage, `53.25%–55.25%` with `$0.01` slippage at `$0.51–$0.53` asks).",
        "2. **What actually works (`@5:00` post-round & filtered setups with `Val N >= 40`):**",
        "   - **Statistical Stretch + Reversal Confirmation (`B3_VWAP240_Z2.0_S2.0_REV`):** Train `58.10%` (`N=253`), Val `59.13%` (`N=115`, Index `60.00%`, `EV@0.52 = +4.88¢` taker w/ slip).",
        "   - **Filtered 1m Pin Bar at BB/VWAP Extreme (`A1_PIN_FILTERED_1m`):** Train `57.55%` (`N=139`), Val `64.42%` (`N=104`, Index `62.50%`, `EV@0.52 = +10.17¢` taker w/ slip) — proving that Pin Bars only acquire edge when filtered by prior trend + BB/VWAP overextension.",
        "   - **Train-Fitted L2 Logistic Composite (`D4_LOGIT_CONF_58` / `56`):** Combines Futures-Spot Basis `Z_BS60` (`+0.134`), 5m wick asymmetry (`-0.077`), `Z_VWAP60/240` (`-0.064/-0.043`), `BB%B`, 5m CLV, and CVD divergence. Achieves `61.15%` Train (`N=816`) and `58.97%` Val (`N=468`, UP `60.2%` / DOWN `58.2%`, `EV@0.52 = +4.73¢` taker w/ slip).",
        "   - **3m Taker Flow Overshoot Fade (`C1_TAKER_OVERSHOOT_FADE_m3`, `arXiv:2608.21888`):** Train `58.68%` (`N=605`), Val `56.85%` (`N=197`, Index `57.36%`).",
        "   - **Futures-Spot Basis Lead-Lag Follow (`C3_BASIS_FOLLOW_60`, Alexander & Heck 2020):** Following perp basis stretch yields `57.21%` Train / `54.37%` Val, whereas *fading* basis loses (`47.48%` Train / `45.12%` Val).",
        "   - **Intra-round Counter-Trend (`INTRA_B3_VWAP_WICK_tau180`):** At `@3:00` when price is stretched `|Z_VWAP60| >= 2.0` and `|disp| >= 1.0 ATR` with a `>=1.5x` rejection wick, raw WR is `19.80%` Train (`N=101`) / `14.49%` Val (`N=69`), but MM-proxy contrarian asks sit at `$0.139` / `$0.108` -> positive cheap-reversal `EV = +4.36¢` (Train) / `+2.25¢` (Val).",
        "",
        "## 2. Top Generalized `@5:00` Rules (`Val N >= 40`, Frozen for M2 Blind Holdout)",
        "| Rule ID | Fam | Description | Train N | Train WR | Train 95% CI | Val N | Val WR | Val 95% CI | Val Idx WR | Taker EV `$0.51 / $0.52 / $0.53` (slip=0.01) | Val `$0.52` NoSlip / Maker |",
        "|---|---|---|---:|---:|---|---:|---:|---|---:|---|---|",
    ]
    for rid in FROZEN_GENERALIZED_RULE_IDS:
        item = merged[rid]
        lines.append(_format_rule_row_md(rid, item["family"], item["description"], item["train"], item["val"]))

    lines.extend([
        "",
        "## 3. Standalone Retail \"98% Sure-Shot\" Candlestick Audit (Family A, Frozen for M2 Blind Audit)",
        "| Rule ID | Fam | Description | Train N | Train WR | Train 95% CI | Val N | Val WR | Val 95% CI | Val Idx WR | Taker EV `$0.51 / $0.52 / $0.53` (slip=0.01) | Val `$0.52` NoSlip / Maker |",
        "|---|---|---|---:|---:|---|---:|---:|---|---:|---|---|",
    ])
    for rid in FROZEN_RETAIL_RULE_IDS:
        item = merged[rid]
        lines.append(_format_rule_row_md(rid, item["family"], item["description"], item["train"], item["val"]))

    lines.extend([
        "",
        "## 4. Intra-Round Counter-Trend Setups (`tau in {240, 180, 120, 60}`) vs Market-Maker Proxy",
        "| Rule ID | tau (s) | Train N | Train WR | Train Avg Ask | Train EV (slip=0.01 / 0.00) | Val N | Val WR | Val Idx WR | Val Avg Ask | Val EV (slip=0.01 / 0.00) |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ])
    for rid in sorted(tr_intra.keys()):
        t_i = tr_intra[rid]
        v_i = va_intra[rid]
        if v_i["spot"]["n"] < 20:
            continue
        lines.append(
            f"| `{rid}` | {t_i['tau_sec']} | {t_i['spot']['n']} | {t_i['spot']['wr']*100:.2f}% | "
            f"${t_i['mm_proxy']['avg_ask']:.3f} | {t_i['mm_proxy']['ev_taker_slip01']:+.4f} / {t_i['mm_proxy']['ev_taker_slip00']:+.4f} | "
            f"{v_i['spot']['n']} | {v_i['spot']['wr']*100:.2f}% | {v_i['index']['wr']*100:.2f}% | "
            f"${v_i['mm_proxy']['avg_ask']:.3f} | {v_i['mm_proxy']['ev_taker_slip01']:+.4f} / {v_i['mm_proxy']['ev_taker_slip00']:+.4f} |"
        )

    lines.extend([
        "",
        "## 5. D4 Regularized Logistic Weights (Fitted Strictly on Train)",
        "| Feature | Coef (Standardized) | Mean | Scale |",
        "|---|---:|---:|---:|",
    ])
    for fname, coef, mu, sc in sorted(
        zip(d4_weights["feature_names"], d4_weights["coef"], d4_weights["scaler_mean"], d4_weights["scaler_scale"]),
        key=lambda x: abs(x[1]),
        reverse=True,
    ):
        lines.append(f"| `{fname}` | {coef:+.5f} | {mu:+.5f} | {sc:.5f} |")
    lines.append(f"\n- Intercept: `{d4_weights['intercept']:+.6f}` (`C={d4_weights['C']}`)")
    lines.extend([
        "",
        "## 6. Handoff to Milestone 2 (Independent Blind Holdout Verification)",
        "- M2 must verify `app/quant/patterns.py` SHA256 against `artifacts/post_round_patterns_freeze.json`.",
        "- M2 must evaluate BOTH `frozen_retail_rules` and `frozen_generalized_rules` (+ `INTRA_B3_VWAP_WICK_tau180`) blindly on the sealed out-of-time evaluation split with 0s/3s latency and real Polymarket CLOB asks.",
        "- Under R4 Holdout Guardrails, auto-signal emission (`enabled=True`) is permitted ONLY for rules achieving verified positive Holdout Net EV after fees and latency.",
    ])

    report_path = artifacts_dir / "discovery_train_val_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return freeze_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover @5:00 post-round & counter-trend patterns on Train & Val ONLY.")
    parser.add_argument("--no-write-artifacts", action="store_true", help="Skip writing freeze JSON and discovery report.")
    args = parser.parse_args()

    train_csv = ROOT / "data" / "splits" / "train_1m.csv"
    val_csv = ROOT / "data" / "splits" / "val_1m.csv"
    print(f"[1/4] Loading Train ({train_csv.name}) & Val ({val_csv.name}) ONLY (holdout_sealed untouched)...")
    train_sd = load_split_data("train", train_csv, TRAIN_EVAL_START)
    val_sd = load_split_data("val", val_csv, VAL_EVAL_START)
    print(f"      Train rounds: {len(train_sd.round_t_idx)} | Val rounds: {len(val_sd.round_t_idx)}")

    print("[2/4] Evaluating Families A-D at @5:00 round open...")
    tr_res = evaluate_all_at_5m_open(train_sd)
    va_res = evaluate_all_at_5m_open(val_sd)
    d4_res, d4_weights = evaluate_d4_logistic(train_sd, val_sd)

    print("[3/4] Evaluating intra-round counter-trend setups (tau=240,180,120,60)...")
    tr_intra = evaluate_intra_round_counter_trend(train_sd)
    va_intra = evaluate_intra_round_counter_trend(val_sd)

    print("[4/4] Verifying parity with app/quant/patterns.py & writing frozen artifacts...")
    parity_diff = _verify_live_module_parity(val_sd, val_csv)
    print(f"      Live module parity max |D4 p_up diff| = {parity_diff:.6f}")

    if not args.no_write_artifacts:
        freeze_path, report_path = write_discovery_artifacts(
            train_sd, val_sd, tr_res, va_res, d4_res, d4_weights, tr_intra, va_intra, parity_diff
        )
        print(f"      Wrote {freeze_path}")
        print(f"      Wrote {report_path}")

    print("\n=== FROZEN GENERALIZED @5:00 RULES ===")
    for rid in FROZEN_GENERALIZED_RULE_IDS:
        tr = d4_res[rid]["train"] if rid in d4_res else tr_res[rid]
        va = d4_res[rid]["val"] if rid in d4_res else va_res[rid]
        print(
            f"  {rid:30s} | TR {tr['spot']['n']:4d} {tr['spot']['wr']*100:5.2f}% | "
            f"VA {va['spot']['n']:4d} {va['spot']['wr']*100:5.2f}% (Idx {va['index']['wr']*100:5.2f}%) | "
            f"EV52(slip01={va['spot']['ev']['p_52']['ev_taker_slip01']:+.4f}, slip00={va['spot']['ev']['p_52']['ev_taker_slip00']:+.4f})"
        )


if __name__ == "__main__":
    main()
