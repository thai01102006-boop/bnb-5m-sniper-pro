from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from app.models import FeatureVector, KlineBar, PolymarketSnapshot, ProbEstimate
from app.quant.features import compute_ewma_vol
from app.quant.patterns import (
    _clean_float,
    _compute_streak,
    _ema,
    _sigmoid,
)
from app.quant.probability import _student_t5_cdf
from app.quant.signals import compute_effective_cost, compute_max_share_price

EPS = 1e-9
MODEL_VERSION = "early-4m30-l2-v1"

_EARLY_4M30_WEIGHTS_CACHE: Optional[tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float]] = None


def _load_early_4m30_weights() -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float]:
    """Load optional BNB-calibrated @4p-3p30s weights, falling back to frozen defaults."""
    global _EARLY_4M30_WEIGHTS_CACHE
    if _EARLY_4M30_WEIGHTS_CACHE is not None:
        return _EARLY_4M30_WEIGHTS_CACHE
    p = Path(__file__).resolve().parent.parent.parent / "artifacts" / "early_4m30_weights.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            mu = tuple(float(x) for x in data.get("scaler_mean", ()))
            sc = tuple(float(x) for x in data.get("scaler_scale", ()))
            coef = tuple(float(x) for x in data.get("coef", ()))
            intercept = float(data.get("intercept", EARLY_4M30_INTERCEPT))
            n_feat = len(EARLY_4M30_FEATURE_NAMES)
            if (
                len(mu) == n_feat
                and len(sc) == n_feat
                and len(coef) == n_feat
                and math.isfinite(intercept)
                and all(math.isfinite(v) for v in (*mu, *sc, *coef))
                and all(v > 0.0 for v in sc)
            ):
                _EARLY_4M30_WEIGHTS_CACHE = (mu, sc, coef, intercept)
                return _EARLY_4M30_WEIGHTS_CACHE
        except Exception:
            pass
    _EARLY_4M30_WEIGHTS_CACHE = (
        EARLY_4M30_SCALER_MEAN,
        EARLY_4M30_SCALER_SCALE,
        EARLY_4M30_COEF,
        EARLY_4M30_INTERCEPT,
    )
    return _EARLY_4M30_WEIGHTS_CACHE


def empirical_bayes_conservative_prob(
    wins: int,
    n: int,
    prior_mean: float = 0.18,
    prior_strength: float = 50.0,
    z_lower: float = 1.0,
) -> float:
    """Beta-Binomial Empirical Bayes shrinkage with conservative lower-confidence bound."""
    w = max(0, int(wins))
    tot = max(0, int(n))
    w = min(w, tot)
    p0 = max(0.01, min(0.99, float(prior_mean)))
    m0 = max(1.0, float(prior_strength))
    alpha = p0 * m0 + float(w)
    beta = (1.0 - p0) * m0 + float(tot - w)
    denom = alpha + beta
    mean = alpha / denom
    sd = math.sqrt((alpha * beta) / (denom * denom * (denom + 1.0)))
    return round(max(0.02, min(0.98, mean - float(z_lower) * sd)), 4)

# Strictly Train-fitted L2 Logistic Regression (C=0.008) on data/splits/train_1m.csv @4:00 (m=1)
EARLY_4M30_FEATURE_NAMES: tuple[str, ...] = (
    "z_dist",
    "z_t5_logit",
    "z_vol_ratio",
    "ret_1m_z",
    "ret_2m_z",
    "ret_3m_z",
    "ret_5m_z",
    "ret_15m_z",
    "ret_prev5_z",
    "clv_1m",
    "clv_prev5",
    "wick_net",
    "body_ratio",
    "z_clv",
    "z_opp_wick",
    "z_ntvi_align",
    "blowoff_signed",
    "z_vwap60",
    "z_vwap240",
    "rsi2_c",
    "rsi14_c",
    "pct_b20_c",
    "streak_1m",
    "streak_5m",
    "mtf",
    "er_15m",
    "spot_ntvi_1m",
    "fut_ntvi_1m",
    "z_vd1",
    "z_fvd1",
    "z_vd5",
    "z_fvd5",
    "z_bs60",
    "ig_bps",
    "fut_lead_1m",
    "idx_lead_1m",
    "idx_minus_spot_z",
    "fut_minus_spot_z",
    "d_basis_1m",
)

EARLY_4M30_SCALER_MEAN: tuple[float, ...] = (
    -0.01856599,
    -0.02796014,
    -0.01611666,
    -0.03712277,
    -0.02493357,
    -0.0219789,
    -0.01933942,
    -0.02687367,
    -0.01944453,
    -0.01741806,
    -0.01580781,
    0.00883155,
    0.68189002,
    -0.01788605,
    -0.00019448,
    -0.00169318,
    -0.00386728,
    -0.05735221,
    -0.07330583,
    -0.02218609,
    -0.0082204,
    -0.01476218,
    -0.04453767,
    -0.06560157,
    -0.11683327,
    0.27221342,
    0.05305111,
    -0.01176865,
    -0.02764896,
    -0.02346015,
    -0.01284491,
    -0.00877766,
    0.01333312,
    -0.19508743,
    0.00219961,
    0.00275168,
    0.0035934,
    0.00405314,
    -0.00680955,
)

EARLY_4M30_SCALER_SCALE: tuple[float, ...] = (
    0.48455488,
    0.73023397,
    0.44886231,
    0.96915424,
    0.91602334,
    0.89727956,
    0.90125423,
    0.88135013,
    0.90013154,
    0.84589769,
    0.72728011,
    0.39254978,
    0.33320396,
    0.43012588,
    0.07333789,
    0.23558724,
    0.16725755,
    1.50398376,
    1.46769489,
    0.65402318,
    0.24208098,
    0.33205147,
    2.3815153,
    2.32043033,
    2.16657418,
    0.2025991,
    0.49375615,
    0.41824787,
    1.01317636,
    1.05965771,
    1.19395632,
    1.20228633,
    1.06878531,
    1.39761927,
    0.18872058,
    0.24565445,
    0.22369999,
    0.16579369,
    0.51568529,
)

EARLY_4M30_COEF: tuple[float, ...] = (
    0.14416132,
    0.14189226,
    0.11716489,
    0.14411907,
    -0.0299719,
    -0.0434792,
    0.01291229,
    -0.06391355,
    0.02525233,
    0.10767226,
    -0.04235336,
    -0.06426404,
    -0.01265699,
    0.12538749,
    0.02054989,
    0.0951507,
    0.00865787,
    -0.04127929,
    -0.05299809,
    0.04653267,
    0.06037321,
    0.0488282,
    0.02138214,
    -0.03256768,
    -0.00418216,
    0.01558676,
    0.02587955,
    0.00741937,
    -0.02341778,
    -0.02210122,
    0.00129319,
    -0.05783849,
    0.035959,
    -0.03487049,
    -0.00723374,
    -0.07008758,
    0.03772041,
    0.05974602,
    -0.00297986,
)

EARLY_4M30_INTERCEPT: float = -0.03409216

# Train/Val empirical stats (frozen before Holdout inspection; R4 remains gated until Holdout pass)
TRAIN_VAL_SETUP_STATS: dict[str, dict[str, Any]] = {
    "SNIPER_4M30_CONT_CLEAN_EDGE": {
        "train_wr": 0.7808,
        "train_n": 365,
        "train_ev_0s": 0.1050,
        "val_wr": 0.7700,
        "val_n": 100,
        "val_ev_0s": 0.0840,
    },
    "SNIPER_4M30_CT_BLOWOFF_WICK": {
        "train_wr": 0.3333,
        "train_n": 51,
        "train_ev_0s": 0.1195,
        "val_wr": 0.3333,
        "val_n": 60,
        "val_ev_0s": 0.1109,
    },
}

# R4 Holdout Eligibility: empty until independent Holdout + Polymarket CLOB verification passes
R4_ELIGIBLE_4M30_STATS: dict[str, dict[str, Any]] = {}


class Early4m30Setup(BaseModel):
    setup_id: str
    name_en: str
    name_vi: str
    family: Literal["CONTINUATION", "COUNTER_TREND"]
    direction: Literal["UP", "DOWN"]
    triggered: bool = False
    structural_match: bool = False
    price_ok: bool = False
    model_prob: float = 0.5
    p_max: Optional[float] = None
    poly_ask: Optional[float] = None
    effective_cost: Optional[float] = None
    expected_value: Optional[float] = None
    edge_vs_ask: Optional[float] = None
    min_edge_required: float = 0.05
    max_share_ask: float = 0.72
    train_wr: float = 0.0
    train_n: int = 0
    train_ev_0s: float = 0.0
    val_wr: float = 0.0
    val_n: int = 0
    val_ev_0s: float = 0.0
    holdout_ev_verified: bool = False
    r4_gated: bool = True
    auto_signal_eligible: bool = False
    explanation_vi: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)


class Early4m30Diagnostics(BaseModel):
    first_bar_closed: bool = False
    z_dist: float = 0.0
    strike_dist_usd: float = 0.0
    strike_gap_usd: float = 0.0
    sigma_1m_bps: float = 0.0
    vol_ratio: float = 1.0
    clv_1m: float = 0.0
    body_ratio: float = 0.0
    uw_ratio: float = 0.0
    lw_ratio: float = 0.0
    opp_wick_ratio: float = 0.0
    ret_1m_z: float = 0.0
    z_vwap60: float = 0.0
    z_vwap240: float = 0.0
    pct_b20: float = 0.5
    rsi2: float = 50.0
    mtf_score: int = 0
    spot_ntvi_1m: float = 0.0
    fut_ntvi_1m: float = 0.0
    ntvi_align: float = 0.0
    idx_minus_spot_z: float = 0.0
    fut_minus_spot_z: float = 0.0
    z_bs60: float = 0.0
    ig_bps: float = 0.0
    subminute_flip_count: int = 0
    subminute_range_bps: float = 0.0
    failure_flags: list[str] = Field(default_factory=list)


class Early4m30ScanResult(BaseModel):
    ts_ms: int
    round_epoch: int
    tau_sec: float
    in_window: bool = False
    p_up_4m30: float = 0.50
    p_down_4m30: float = 0.50
    confidence_4m30: float = 0.50
    direction_4m30: Literal["UP", "DOWN"] = "UP"
    lock_verdict: Literal["CONFIRM", "COUNTER_TREND", "DELAY_VETO", "OUT_OF_WINDOW"] = "OUT_OF_WINDOW"
    should_lock: bool = False
    lock_direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    lock_reason_vi: str = ""
    veto_reasons_vi: list[str] = Field(default_factory=list)
    setups: list[Early4m30Setup] = Field(default_factory=list)
    best_setup: Optional[Early4m30Setup] = None
    recommended_action: Literal["ENTER_UP", "ENTER_DOWN", "WAIT"] = "WAIT"
    recommended_direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    p_max_4m30: Optional[float] = None
    poly_ask_4m30: Optional[float] = None
    poly_edge_4m30: Optional[float] = None
    diagnostics: Early4m30Diagnostics = Field(default_factory=Early4m30Diagnostics)
    model_version: str = MODEL_VERSION
    eval_latency_ms: float = 0.0
    is_valid: bool = True


def _fast_causal_closed_1m(
    bars: Sequence[KlineBar],
    cutoff_ms: int,
    max_bars: int = 480,
    min_open_ms: int = 0,
) -> list[KlineBar]:
    """Fast strictly causal closed 1m bar filter (is_closed and close_time_ms <= cutoff_ms)."""
    if not bars:
        return []
    isfinite = math.isfinite
    out: list[KlineBar] = []
    seen: Optional[set[int]] = None
    is_desc = True
    prev_open = 1 << 62

    # Fast sorted path: check __dict__ directly to minimize Pydantic attribute overhead
    src = bars
    if len(bars) > max_bars + 64 and bars[-1].open_time_ms > bars[0].open_time_ms and bars[-1].open_time_ms <= cutoff_ms:
        src = bars[-(max_bars + 64) :]

    for b in reversed(src):
        d = b.__dict__
        if not d["is_closed"]:
            continue
        ot = d["open_time_ms"]
        if ot >= cutoff_ms or ot < min_open_ms or d["close_time_ms"] > cutoff_ms:
            continue
        bo = d["open"]
        bh = d["high"]
        bl = d["low"]
        bc = d["close"]
        bv = d["volume"]
        btb = d["taker_buy_base_vol"]
        if not (
            bo > 0.0
            and bh >= bl > 0.0
            and bc > 0.0
            and bv >= 0.0
            and btb >= 0.0
            and isfinite(bo + bh + bl + bc + bv + btb)
        ):
            continue
        if ot < prev_open and is_desc:
            prev_open = ot
            out.append(b)
            if len(out) >= max_bars:
                break
        else:
            if seen is None:
                seen = {x.open_time_ms for x in out}
            if ot in seen:
                continue
            seen.add(ot)
            is_desc = False
            out.append(b)
    if is_desc:
        out.reverse()
    else:
        out.sort(key=lambda x: x.open_time_ms)
    return out[-max_bars:] if len(out) > max_bars else out


def _fast_resample_5m_lists(
    ot_l: list[int],
    o_l: list[float],
    h_l: list[float],
    l_l: list[float],
    c_l: list[float],
    before_epoch_ms: int,
) -> list[tuple[int, float, float, float, float]]:
    """Resample complete closed 5m bars strictly ending before before_epoch_ms from Python lists."""
    out: list[tuple[int, float, float, float, float]] = []
    cur_ep = -1
    cnt = 0
    first_ot = 0
    last_ot = 0
    b_o = 0.0
    b_h = 0.0
    b_l = 0.0
    b_c = 0.0
    for ot_v, ov, hv, lv, cv in zip(ot_l, o_l, h_l, l_l, c_l):
        if ot_v >= before_epoch_ms:
            break
        ep_ms = (ot_v // 300_000) * 300_000
        if ep_ms != cur_ep:
            if cnt == 5 and last_ot - first_ot == 240_000:
                out.append((cur_ep, b_o, b_h, b_l, b_c))
            cur_ep = ep_ms
            cnt = 1
            first_ot = ot_v
            last_ot = ot_v
            b_o = ov
            b_h = hv
            b_l = lv
            b_c = cv
        else:
            cnt += 1
            last_ot = ot_v
            if hv > b_h:
                b_h = hv
            if lv < b_l:
                b_l = lv
            b_c = cv
    if cnt == 5 and last_ot - first_ot == 240_000:
        out.append((cur_ep, b_o, b_h, b_l, b_c))
    return out


def _fast_wilder_rsi_last(closes: np.ndarray, period: int) -> float:
    n = len(closes)
    if n <= period:
        return 50.0
    arr = closes.tolist()
    avg_g = 0.0
    avg_l = 0.0
    prev = arr[0]
    for i in range(1, period + 1):
        d = arr[i] - prev
        prev = arr[i]
        if d > 0.0:
            avg_g += d
        else:
            avg_l -= d
    avg_g /= period
    avg_l /= period
    alpha = 1.0 / period
    one_m = 1.0 - alpha
    for i in range(period + 1, n):
        d = arr[i] - prev
        prev = arr[i]
        if d > 0.0:
            avg_g = one_m * avg_g + alpha * d
            avg_l = one_m * avg_l
        else:
            avg_g = one_m * avg_g
            avg_l = one_m * avg_l - alpha * d
    if avg_l <= EPS and avg_g <= EPS:
        return 50.0
    if avg_l <= EPS:
        return 100.0
    return 100.0 - (100.0 / (1.0 + avg_g / avg_l))


def _fast_extract_closed_1m(
    bars: Sequence[KlineBar],
    cutoff_ms: int,
    max_bars: int = 480,
) -> tuple[int, list[int], list[float], list[float], list[float], list[float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass strictly causal filter + array extraction for closed 1m bars."""
    if not bars:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return 0, [], [], [], [], [], empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f

    isfinite = math.isfinite
    src = bars
    if len(bars) > max_bars + 64 and bars[-1].open_time_ms > bars[0].open_time_ms and bars[-1].open_time_ms <= cutoff_ms:
        src = bars[-(max_bars + 64) :]

    # Single reverse pass extracting primitives directly from __dict__
    ot_l: list[int] = []
    o_l: list[float] = []
    h_l: list[float] = []
    l_l: list[float] = []
    c_l: list[float] = []
    v_l: list[float] = []
    tb_l: list[float] = []
    seen: Optional[set[int]] = None
    is_desc = True
    prev_open = 1 << 62

    for b in reversed(src):
        d = b.__dict__
        if not d["is_closed"]:
            continue
        ot = d["open_time_ms"]
        if ot >= cutoff_ms or d["close_time_ms"] > cutoff_ms:
            continue
        bo = d["open"]
        bh = d["high"]
        bl = d["low"]
        bc = d["close"]
        bv = d["volume"]
        btb = d["taker_buy_base_vol"]
        if not (
            bo > 0.0
            and bh >= bl > 0.0
            and bc > 0.0
            and bv >= 0.0
            and btb >= 0.0
            and isfinite(bo + bh + bl + bc + bv + btb)
        ):
            continue
        if ot < prev_open and is_desc:
            prev_open = ot
            ot_l.append(ot)
            o_l.append(bo)
            h_l.append(bh)
            l_l.append(bl)
            c_l.append(bc)
            v_l.append(bv)
            tb_l.append(btb)
            if len(ot_l) >= max_bars:
                break
        else:
            if seen is None:
                seen = set(ot_l)
            if ot in seen:
                continue
            seen.add(ot)
            is_desc = False
            ot_l.append(ot)
            o_l.append(bo)
            h_l.append(bh)
            l_l.append(bl)
            c_l.append(bc)
            v_l.append(bv)
            tb_l.append(btb)

    n = len(ot_l)
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return 0, [], [], [], [], [], empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f

    if is_desc:
        ot_l.reverse()
        o_l.reverse()
        h_l.reverse()
        l_l.reverse()
        c_l.reverse()
        v_l.reverse()
        tb_l.reverse()
    else:
        order = sorted(range(n), key=ot_l.__getitem__)[-max_bars:]
        ot_l = [ot_l[i] for i in order]
        o_l = [o_l[i] for i in order]
        h_l = [h_l[i] for i in order]
        l_l = [l_l[i] for i in order]
        c_l = [c_l[i] for i in order]
        v_l = [v_l[i] for i in order]
        tb_l = [tb_l[i] for i in order]
        n = len(ot_l)

    return (
        n,
        ot_l[-240:],
        o_l[-240:],
        h_l[-240:],
        l_l[-240:],
        c_l[-240:],
        np.asarray(ot_l[-240:], dtype=np.int64),
        np.asarray(o_l[-240:], dtype=np.float64),
        np.asarray(h_l, dtype=np.float64),
        np.asarray(l_l, dtype=np.float64),
        np.asarray(c_l, dtype=np.float64),
        np.asarray(v_l, dtype=np.float64),
        np.asarray(tb_l[-70:], dtype=np.float64),
    )


def _align_tail_arrays(
    ot_tail: np.ndarray,
    other_bars: Sequence[KlineBar],
    cutoff_ms: int,
    min_open_ms: int,
    fallback_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    n_s = len(ot_tail)
    if not other_bars:
        return fallback_c, np.zeros(n_s, dtype=np.float64), np.zeros(n_s, dtype=np.float64), False
    f_raw = _fast_causal_closed_1m(other_bars, cutoff_ms=cutoff_ms, max_bars=70, min_open_ms=min_open_ms)
    if not f_raw:
        return fallback_c, np.zeros(n_s, dtype=np.float64), np.zeros(n_s, dtype=np.float64), False
    if len(f_raw) == n_s and f_raw[0].__dict__["open_time_ms"] == int(ot_tail[0]) and f_raw[-1].__dict__["open_time_ms"] == int(ot_tail[-1]):
        c_out = np.empty(n_s, dtype=np.float64)
        v_out = np.empty(n_s, dtype=np.float64)
        tb_out = np.empty(n_s, dtype=np.float64)
        for i, ob in enumerate(f_raw):
            d = ob.__dict__
            c_out[i] = d["close"]
            bv = d["volume"]
            btb = d["taker_buy_base_vol"]
            v_out[i] = bv if bv > 0.0 else 0.0
            tb_out[i] = btb if btb > 0.0 else 0.0
        return c_out, v_out, tb_out, n_s >= 15
    by_t = {b.__dict__["open_time_ms"]: b.__dict__ for b in f_raw}
    c_out = np.empty(n_s, dtype=np.float64)
    v_out = np.empty(n_s, dtype=np.float64)
    tb_out = np.empty(n_s, dtype=np.float64)
    cnt_20 = 0
    start_20 = max(0, n_s - 20)
    for i, ot_val in enumerate(ot_tail.tolist()):
        d = by_t.get(ot_val)
        if d is not None:
            c_out[i] = d["close"]
            v_out[i] = d["volume"] if d["volume"] > 0.0 else 0.0
            tb_out[i] = d["taker_buy_base_vol"] if d["taker_buy_base_vol"] > 0.0 else 0.0
            if i >= start_20:
                cnt_20 += 1
        else:
            c_out[i] = float(fallback_c[i])
            v_out[i] = 0.0
            tb_out[i] = 0.0
    return c_out, v_out, tb_out, cnt_20 >= 15


def _last_vwap_z(c: np.ndarray, h: np.ndarray, l: np.ndarray, v: np.ndarray, w: int) -> float:
    """Exact causal last-element rolling VWAP Z-score matching _rolling_vwap_and_z(c, h, l, v, w)[-1]."""
    n = len(c)
    if n < 2 * w - 1 or w <= 0:
        if n < w or w <= 0:
            return 0.0
    # Compute rolling VWAP over tail [n - 2*w + 1 : n] (needs 2*w - 1 bars for w diff values)
    start = max(0, n - (2 * w - 1))
    cs_v = np.empty(n - start + 1, dtype=np.float64)
    cs_tpv = np.empty(n - start + 1, dtype=np.float64)
    cs_v[0] = 0.0
    cs_tpv[0] = 0.0
    v_sub = np.maximum(v[start:], 0.0)
    tp_sub = (h[start:] + l[start:] + c[start:]) / 3.0
    np.cumsum(v_sub, out=cs_v[1:])
    np.cumsum(tp_sub * v_sub, out=cs_tpv[1:])
    m = len(v_sub)
    if m < w:
        return 0.0
    v_sum = cs_v[w:] - cs_v[:-w]
    tpv_sum = cs_tpv[w:] - cs_tpv[:-w]
    if float(v_sum[-1]) <= EPS:
        return 0.0
    vol_ok = v_sum > EPS
    vwap = np.where(vol_ok, tpv_sum / np.where(vol_ok, v_sum, 1.0), c[start + w - 1 :])
    diff = c[start + w - 1 :] - vwap
    if len(diff) < w:
        return 0.0
    tail_diff = diff[-w:]
    sd = float(np.std(tail_diff, ddof=0))
    if not math.isfinite(sd) or sd <= EPS:
        return 0.0
    return float(tail_diff[-1] / sd)


def _last_roll_sum_z_prev(arr: np.ndarray, w: int, z_win: int = 60) -> float:
    """Exact causal last-element rolling sum Z-score matching _roll_sum_z_prev(arr, w, z_win)[-1]."""
    n = len(arr)
    if n < w + z_win or w <= 0 or z_win <= 0:
        return 0.0
    tail = arr[-(w + z_win) :]
    cs = np.empty(len(tail) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(tail, out=cs[1:])
    sums = cs[w:] - cs[:-w]
    if len(sums) <= z_win:
        return 0.0
    prev = sums[-(z_win + 1) : -1]
    mu = float(np.mean(prev))
    sd = max(float(np.std(prev, ddof=0)), EPS)
    return float((sums[-1] - mu) / sd)


def _timeframe_trend_np(closes: np.ndarray) -> int:
    if len(closes) < 14:
        return 0
    ema5 = _ema(closes, 5)
    ema13 = _ema(closes, 13)
    d_ema5 = float(ema5[-1] - ema5[-2])
    c_val = float(closes[-1])
    if ema5[-1] > ema13[-1] and c_val > ema5[-1] and d_ema5 > 0.0:
        return 1
    if ema5[-1] < ema13[-1] and c_val < ema5[-1] and d_ema5 < 0.0:
        return -1
    return 0


def _norm_ret_last(closes: np.ndarray, k: int, sigma_1m: float) -> float:
    if len(closes) <= k or sigma_1m <= 0.0:
        return 0.0
    c_now = max(float(closes[-1]), EPS)
    c_prev = max(float(closes[-1 - k]), EPS)
    val = math.log(c_now / c_prev) / (max(sigma_1m, 0.00025) * math.sqrt(float(k)))
    return max(-5.0, min(5.0, val))


def _bar_ntvi_tail(v: np.ndarray, tb: np.ndarray, win: int) -> float:
    if len(v) == 0:
        return 0.0
    v_tail = v[-win:]
    tb_tail = tb[-win:]
    tot_v = float(np.sum(np.maximum(0.0, v_tail)))
    if tot_v <= 1e-8:
        return 0.0
    tot_tb = float(np.sum(tb_tail))
    delta = 2.0 * tot_tb - tot_v
    return max(-1.0, min(1.0, delta / tot_v))


def _poly_quote_for_dir(
    poly: Optional[PolymarketSnapshot],
    direction: Literal["UP", "DOWN"],
) -> tuple[Optional[float], float]:
    if poly is None or poly.status != "ACTIVE":
        return None, 0.0
    ask = poly.up_best_ask if direction == "UP" else poly.down_best_ask
    bid = poly.up_best_bid if direction == "UP" else poly.down_best_bid
    if ask is None or not math.isfinite(ask) or ask <= 0.0 or ask >= 1.0:
        return None, 0.0
    spread = max(0.0, float(ask) - float(bid)) if (bid is not None and math.isfinite(bid)) else 0.02
    return float(ask), spread


def evaluate_early_4m30(
    bars_1m: Sequence[KlineBar],
    now_ms: int,
    tau_sec: float,
    active_strike: float,
    spot_price: float = 0.0,
    fut_bars_1m: Optional[Sequence[KlineBar]] = None,
    index_bars_1m: Optional[Sequence[KlineBar]] = None,
    feat: Optional[FeatureVector] = None,
    probs: Optional[ProbEstimate] = None,
    poly: Optional[PolymarketSnapshot] = None,
    subminute_ticks: Optional[Sequence[tuple[int, float]]] = None,
    poly_strike: Optional[float] = None,
    fee_rate: float = 0.05,
    slippage: float = 0.01,
    strike_gap_max_usd: float = 0.50,
    eligible_rules: Optional[Sequence[str]] = None,
    settlement_venue: str = "BINANCE_SPOT",
) -> Early4m30ScanResult:
    """Strictly causal @4p-3p30s (210 <= tau <= 240s) calibration, lock filter, and sniper setup scanner."""
    t0 = time.perf_counter()
    now_ms_i = int(now_ms)
    tau_v = _clean_float(tau_sec, 0.0, 2)
    round_epoch = ((now_ms_i // 1000) // 300) * 300
    round_start_ms = round_epoch * 1000
    in_window = 210.0 <= tau_v <= 240.0

    # Strict causality: ONLY closed bars finalized <= now_ms_i. Never touch unclosed or future bars.
    n_k1, ot_l, o_l, h_l, l_l, c_l, ot_arr, o, h, l, c, v, tb = _fast_extract_closed_1m(bars_1m, cutoff_ms=now_ms_i, max_bars=480)
    if n_k1 < 30:
        return Early4m30ScanResult(
            ts_ms=now_ms_i,
            round_epoch=round_epoch,
            tau_sec=tau_v,
            in_window=in_window,
            lock_verdict="OUT_OF_WINDOW" if not in_window else "DELAY_VETO",
            lock_reason_vi="Chưa đủ tối thiểu 30 nến 1m đã đóng để đánh giá @4p–3p30s.",
            eval_latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            is_valid=False,
        )

    last_open_ms = int(ot_arr[-1])
    first_bar_closed = last_open_ms >= round_start_ms

    # Tail window for futures/index aligned strictly <= now_ms_i (only last 70 bars needed for 60m basis/NTVI)
    ot_tail = ot_arr[-70:]
    cutoff_open = int(ot_tail[0])
    n_tail = len(ot_tail)
    o_tail = o[-n_tail:]
    tb_tail = tb[-n_tail:]
    c_tail = c[-n_tail:]
    v_tail = v[-n_tail:]
    vd_spot = 2.0 * tb_tail - v_tail

    fc, fv_arr, ftb_arr, has_fut = _align_tail_arrays(ot_tail, fut_bars_1m or (), now_ms_i, cutoff_open, c_tail)
    ic, _, _, has_idx = _align_tail_arrays(ot_tail, index_bars_1m or (), now_ms_i, cutoff_open, c_tail)
    vd_fut = 2.0 * ftb_arr - fv_arr

    # 1m candle geometry on latest closed 1m bar (bar 0 of the round during @4p-3p30)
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

    # Spot & strike state (sub-minute live spot if provided, else last closed bar close)
    spot_px = _clean_float(spot_price, 0.0)
    if spot_px <= 0.0:
        spot_px = float(c[-1])
    strike_px = _clean_float(active_strike, 0.0)
    if strike_px <= 0.0:
        strike_px = float(o_tail[-1])

    # Volatility & regime parity with FeatureExtractor
    sigma_1m = compute_ewma_vol(c[-61:], lam=0.94, sigma_min=0.00025)
    lag_c = c[-35:-5] if len(c) >= 35 else (c[:-2] if len(c) >= 5 else c)
    sigma_lagged = compute_ewma_vol(lag_c, lam=0.94, sigma_min=0.00025)
    vol_ratio = sigma_1m / max(sigma_lagged, EPS)

    tau_min = max(tau_v / 60.0, 0.25) if in_window else max(tau_v / 60.0, 0.25)
    if feat is not None and feat.is_valid and feat.ts_ms <= now_ms_i and math.isfinite(feat.z_dist):
        z_dist = float(feat.z_dist)
        er_15m = _clean_float(feat.er_15m, 0.0)
    else:
        z_dist = math.log(max(spot_px, EPS) / max(strike_px, EPS)) / (sigma_1m * math.sqrt(tau_min))
        if len(c) >= 16:
            net_15 = abs(float(c[-1] - c[-16]))
            path_15 = float(np.sum(np.abs(np.diff(c[-16:]))))
            er_15m = net_15 / max(path_15, EPS)
        else:
            er_15m = 0.0

    z_dist = _clean_float(z_dist, 0.0)
    p_t5 = _student_t5_cdf(z_dist)
    z_t5_logit = math.log(max(1e-6, min(1.0 - 1e-6, p_t5)) / (1.0 - max(1e-6, min(1.0 - 1e-6, p_t5))))
    z_vol_ratio = z_dist / max(0.5, min(2.0, vol_ratio))

    # Multi-horizon normalized returns
    ret_1m_z = _norm_ret_last(c, 1, sigma_1m)
    ret_2m_z = _norm_ret_last(c, 2, sigma_1m)
    ret_3m_z = _norm_ret_last(c, 3, sigma_1m)
    ret_5m_z = _norm_ret_last(c, 5, sigma_1m)
    ret_15m_z = _norm_ret_last(c, 15, sigma_1m)

    # Prior closed 5m bars strictly before current round_start_ms (last 240 bars suffice for 15m/5m MTF + streak)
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

    # VWAP Z-scores, RSI, BB%B, Streak, MTF (sliced to minimal required windows for <1ms speed)
    z_vwap60 = _clean_float(_last_vwap_z(c, h, l, v, 60), 0.0)
    z_vwap240 = _clean_float(_last_vwap_z(c, h, l, v, 240), 0.0)

    c_rsi = c[-100:]
    rsi2_val = _fast_wilder_rsi_last(c_rsi, 2)
    rsi14_val = _fast_wilder_rsi_last(c_rsi, 14)
    rsi2_c = (rsi2_val - 50.0) / 50.0
    rsi14_c = (rsi14_val - 50.0) / 50.0

    mu20 = float(np.mean(c[-20:])) if len(c) >= 20 else float(c[-1])
    sd20 = float(np.std(c[-20:], ddof=0)) if len(c) >= 20 else 0.0
    if math.isfinite(mu20) and math.isfinite(sd20) and sd20 > EPS:
        pct_b20 = float((c[-1] - (mu20 - 2.0 * sd20)) / (4.0 * sd20))
    else:
        pct_b20 = 0.5
    pct_b20_c = pct_b20 - 0.5

    sgn1 = np.where(c[-40:] > o_tail[-40:], 1, np.where(c[-40:] < o_tail[-40:], -1, 0)).astype(np.int32)
    streak_1m = int(_compute_streak(sgn1)[-1])

    mtf_1m = _timeframe_trend_np(c[-40:])
    if len(k5_closed) >= 14:
        mtf_5m = _timeframe_trend_np(np.asarray([x[4] for x in k5_closed], dtype=np.float64))
    else:
        mtf_5m = 0
    # Derive closed 15m bars strictly before current 15m bucket
    cur_15m_ms = (now_ms_i // 900_000) * 900_000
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

    # Taker flow & cross-venue basis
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

    if has_idx and len(c_tail) >= 15:
        log_diff_idx = np.log(np.maximum(ic[-60:], EPS) / np.maximum(c_tail[-60:], EPS))
        idx_minus_spot_z = max(-4.0, min(4.0, (float(log_diff_idx[-1]) - float(np.median(log_diff_idx))) / max(sigma_1m, 0.00025)))
    else:
        idx_minus_spot_z = 0.0

    if has_fut and len(c_tail) >= 15:
        log_diff_fut = np.log(np.maximum(fc[-60:], EPS) / np.maximum(c_tail[-60:], EPS))
        fut_minus_spot_z = max(-4.0, min(4.0, (float(log_diff_fut[-1]) - float(np.median(log_diff_fut))) / max(sigma_1m, 0.00025)))
    else:
        fut_minus_spot_z = 0.0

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

    feat_vec = (
        z_dist,
        z_t5_logit,
        z_vol_ratio,
        ret_1m_z,
        ret_2m_z,
        ret_3m_z,
        ret_5m_z,
        ret_15m_z,
        ret_prev5_z,
        clv_1m,
        clv_prev5,
        wick_net,
        body_ratio,
        z_clv,
        z_opp_wick,
        z_ntvi_align,
        blowoff_signed,
        z_vwap60,
        z_vwap240,
        rsi2_c,
        rsi14_c,
        pct_b20_c,
        float(streak_1m),
        float(streak_5m),
        float(mtf_score),
        er_15m,
        spot_ntvi_1m,
        fut_ntvi_1m,
        z_vd1,
        z_fvd1,
        z_vd5,
        z_fvd5,
        z_bs60,
        ig_bps,
        fut_lead_1m,
        idx_lead_1m,
        idx_minus_spot_z,
        fut_minus_spot_z,
        d_basis_1m,
    )

    mu_vec, sc_vec, coef_vec, intercept_v = _load_early_4m30_weights()
    logit = intercept_v
    for fname, val, mu, sc, w in zip(
        EARLY_4M30_FEATURE_NAMES,
        feat_vec,
        mu_vec,
        sc_vec,
        coef_vec,
    ):
        v_clean = _clean_float(val, 0.0)
        if fname == "ig_bps":
            v_clean = max(-15.0, min(15.0, v_clean))
        elif fname in ("streak_1m", "streak_5m"):
            v_clean = max(-10.0, min(10.0, v_clean))
        else:
            v_clean = max(-4.5, min(4.5, v_clean))
        logit += ((v_clean - mu) / max(sc, EPS)) * w

    p_up_4m30 = max(0.005, min(0.995, _sigmoid(logit)))
    p_down_4m30 = max(0.005, min(0.995, 1.0 - p_up_4m30))
    direction_4m30: Literal["UP", "DOWN"] = "UP" if p_up_4m30 >= 0.50 else "DOWN"
    conf_4m30 = p_up_4m30 if direction_4m30 == "UP" else p_down_4m30

    # Sub-minute whipsaw inspection strictly <= now_ms_i (60s..90s live ticks)
    subminute_flip_count = 0
    subminute_range_bps = 0.0
    if subminute_ticks:
        valid_ticks = [
            (int(ts), float(px))
            for ts, px in subminute_ticks
            if (round_start_ms + 58_000) <= int(ts) <= now_ms_i and math.isfinite(px) and px > 0.0
        ]
        if len(valid_ticks) >= 2:
            valid_ticks.sort(key=lambda x: x[0])
            pxs = [px for _, px in valid_ticks]
            subminute_range_bps = ((max(pxs) - min(pxs)) / max(strike_px, EPS)) * 10_000.0
            last_side = 0
            flip_deadband_usd = max(0.01, strike_px * 0.00002)
            for px in pxs:
                diff_px = px - strike_px
                if abs(diff_px) < flip_deadband_usd:
                    continue
                side = 1 if diff_px > 0 else -1
                if last_side != 0 and side != last_side:
                    subminute_flip_count += 1
                last_side = side

    # Spot vs Polymarket/Chainlink strike basis gap
    ptb_px = poly_strike if (poly_strike is not None and poly_strike > 0.0) else (
        poly.gamma_price_to_beat if (poly is not None and poly.gamma_price_to_beat and poly.gamma_price_to_beat > 0.0) else None
    )
    strike_gap_usd = abs(strike_px - float(ptb_px)) if ptb_px is not None else 0.0
    strike_dist_usd = abs(spot_px - strike_px)

    check_poly_gap = settlement_venue == "POLYMARKET"

    # Failure-mode flags
    failure_flags: list[str] = []
    if abs(z_dist) < 0.25:
        failure_flags.append("CHOP_NEAR_STRIKE")
    if strike_dist_usd < 0.15:
        failure_flags.append("TIGHT_USD_DISTANCE")
    if opp_wick_ratio >= 0.35:
        failure_flags.append("BLOWOFF_WICK_1M")
    if ntvi_align <= -0.25:
        failure_flags.append("NTVI_DIVERGENCE")
    if check_poly_gap and strike_gap_usd > strike_gap_max_usd:
        failure_flags.append("STRIKE_BASIS_GAP_HIGH")
    if subminute_flip_count >= 2:
        failure_flags.append("SUBMINUTE_STRIKE_WHIPSAW")

    eligible_set = set(eligible_rules) if eligible_rules is not None else set(R4_ELIGIBLE_4M30_STATS.keys())

    # ------------------------------------------------------------------
    # Selective @4p-3p30 Sniper Setups (Continuation & Extreme Counter-Trend)
    # ------------------------------------------------------------------
    setups: list[Early4m30Setup] = []

    # 1) Clean Non-Exhausted Continuation Setup: SNIPER_4M30_CONT_CLEAN_EDGE
    cont_dir: Literal["UP", "DOWN"] = direction_4m30
    cont_sign = 1.0 if cont_dir == "UP" else -1.0
    cont_prob = p_up_4m30 if cont_dir == "UP" else p_down_4m30
    cont_clv = clv_1m * cont_sign
    cont_wick_opp = uw_ratio if cont_dir == "UP" else lw_ratio
    cont_zw60 = z_vwap60 * cont_sign
    cont_struct = (
        in_window
        and first_bar_closed
        and cont_prob >= 0.70
        and (z_dist * cont_sign) >= 0.25
        and cont_clv >= 0.20
        and cont_wick_opp <= 0.28
        and cont_zw60 <= 2.0
        and ntvi_align >= -0.10
        and ((not check_poly_gap) or strike_gap_usd <= strike_gap_max_usd)
    )
    cont_p_max = compute_max_share_price(
        model_prob=cont_prob,
        min_ev=0.05,
        p_mode_cap=0.72,
        fee_rate=fee_rate,
        slippage=slippage,
        min_roi=0.0,
    )
    cont_ask, cont_spr = _poly_quote_for_dir(poly, cont_dir)
    cont_eff = None
    cont_ev = None
    cont_edge = None
    cont_price_ok = False
    if cont_ask is not None:
        _, _, cont_eff = compute_effective_cost(cont_ask, fee_rate=fee_rate, slippage=slippage)
        cont_ev = round(cont_prob - cont_eff, 4)
        cont_edge = round(cont_prob - cont_eff, 4)
        cont_price_ok = (
            cont_p_max is not None
            and cont_ask <= cont_p_max + 1e-9
            and cont_ask <= 0.72 + 1e-9
            and (cont_prob - cont_eff) >= 0.05 - 1e-9
            and cont_spr <= 0.08 + 1e-9
        )
    cont_triggered = bool(cont_struct and cont_price_ok)
    cont_eligible = "SNIPER_4M30_CONT_CLEAN_EDGE" in eligible_set
    cont_stats = TRAIN_VAL_SETUP_STATS["SNIPER_4M30_CONT_CLEAN_EDGE"]
    if cont_struct or cont_prob >= 0.66:
        setups.append(
            Early4m30Setup(
                setup_id="SNIPER_4M30_CONT_CLEAN_EDGE",
                name_en=f"Clean Non-Exhausted Continuation ({cont_dir})",
                name_vi=f"Tiếp Diễn Sạch @4p–3p30 ({cont_dir})",
                family="CONTINUATION",
                direction=cont_dir,
                triggered=cont_triggered,
                structural_match=cont_struct,
                price_ok=cont_price_ok,
                model_prob=round(cont_prob, 4),
                p_max=cont_p_max,
                poly_ask=round(cont_ask, 4) if cont_ask is not None else None,
                effective_cost=round(cont_eff, 4) if cont_eff is not None else None,
                expected_value=cont_ev,
                edge_vs_ask=cont_edge,
                min_edge_required=0.05,
                max_share_ask=0.72,
                train_wr=cont_stats["train_wr"],
                train_n=cont_stats["train_n"],
                train_ev_0s=cont_stats["train_ev_0s"],
                val_wr=cont_stats["val_wr"],
                val_n=cont_stats["val_n"],
                val_ev_0s=cont_stats["val_ev_0s"],
                holdout_ev_verified=cont_eligible,
                r4_gated=not cont_eligible,
                auto_signal_eligible=cont_eligible,
                explanation_vi=(
                    f"@4p–3p30 {cont_dir}: P={cont_prob*100:.1f}%, z={z_dist:+.2f}σ, CLV={clv_1m:+.2f}, "
                    f"râu cản={cont_wick_opp*100:.0f}%, NTVI_align={ntvi_align:+.2f}, P_max=${cont_p_max or 0.0:.2f}."
                ),
                metrics={
                    "p_dir": round(cont_prob, 4),
                    "z_dist": round(z_dist, 4),
                    "clv_1m": round(clv_1m, 4),
                    "opp_wick_ratio": round(cont_wick_opp, 4),
                    "ntvi_align": round(ntvi_align, 4),
                },
            )
        )

    # 2) Extreme 1st-Minute Overextension Counter-Trend Setup: SNIPER_4M30_CT_BLOWOFF_WICK
    ct_dn = (
        in_window
        and first_bar_closed
        and z_dist >= 0.40
        and (z_vwap60 >= 1.40 or pct_b20 >= 0.92)
        and uw_ratio >= 0.38
    )
    ct_up = (
        in_window
        and first_bar_closed
        and z_dist <= -0.40
        and (z_vwap60 <= -1.40 or pct_b20 <= 0.08)
        and lw_ratio >= 0.38
    )
    if ct_dn or ct_up:
        ct_dir: Literal["UP", "DOWN"] = "DOWN" if ct_dn else "UP"
        ct_stats = TRAIN_VAL_SETUP_STATS["SNIPER_4M30_CT_BLOWOFF_WICK"]
        t_n = int(ct_stats.get("train_n", 51))
        v_n = int(ct_stats.get("val_n", 60))
        t_w = round(float(ct_stats.get("train_wr", 0.3333)) * t_n)
        v_w = round(float(ct_stats.get("val_wr", 0.3333)) * v_n)
        ct_prob = empirical_bayes_conservative_prob(
            wins=t_w + v_w,
            n=t_n + v_n,
            prior_mean=0.18,
            prior_strength=50.0,
            z_lower=1.0,
        )
        ct_p_max = (
            compute_max_share_price(
                model_prob=ct_prob,
                min_ev=0.015,
                p_mode_cap=0.25,
                fee_rate=fee_rate,
                slippage=slippage,
                min_roi=0.0,
            )
            or 0.21
        )
        ct_ask, ct_spr = _poly_quote_for_dir(poly, ct_dir)
        ct_eff = None
        ct_ev = None
        ct_edge = None
        ct_price_ok = False
        if ct_ask is not None:
            _, _, ct_eff = compute_effective_cost(ct_ask, fee_rate=fee_rate, slippage=slippage)
            ct_ev = round(ct_prob - ct_eff, 4)
            ct_edge = round(ct_prob - ct_eff, 4)
            ct_price_ok = (
                0.02 <= ct_ask <= float(ct_p_max) + 1e-9
                and (ct_prob - ct_eff) >= 0.015 - 1e-9
                and ct_spr <= 0.08 + 1e-9
            )
        ct_triggered = bool(ct_price_ok)
        ct_eligible = "SNIPER_4M30_CT_BLOWOFF_WICK" in eligible_set
        wick_pct = (uw_ratio if ct_dn else lw_ratio) * 100.0
        setups.append(
            Early4m30Setup(
                setup_id="SNIPER_4M30_CT_BLOWOFF_WICK",
                name_en=f"1st-Min Blowoff Wick Counter-Trend ({ct_dir})",
                name_vi=f"Đảo Chiều Rút Râu Quá Giãn Phút 1 ({ct_dir})",
                family="COUNTER_TREND",
                direction=ct_dir,
                triggered=ct_triggered,
                structural_match=True,
                price_ok=ct_price_ok,
                model_prob=ct_prob,
                p_max=ct_p_max,
                poly_ask=round(ct_ask, 4) if ct_ask is not None else None,
                effective_cost=round(ct_eff, 4) if ct_eff is not None else None,
                expected_value=ct_ev,
                edge_vs_ask=ct_edge,
                min_edge_required=0.015,
                max_share_ask=float(ct_p_max),
                train_wr=ct_stats["train_wr"],
                train_n=ct_stats["train_n"],
                train_ev_0s=ct_stats["train_ev_0s"],
                val_wr=ct_stats["val_wr"],
                val_n=ct_stats["val_n"],
                val_ev_0s=ct_stats["val_ev_0s"],
                holdout_ev_verified=ct_eligible,
                r4_gated=not ct_eligible,
                auto_signal_eligible=ct_eligible,
                explanation_vi=(
                    f"@4p–3p30 Ngược Xu Thế {ct_dir}: Phút 1 kéo quá giãn (z={z_dist:+.2f}σ, "
                    f"Z_VWAP60={z_vwap60:+.2f}, BB%B={pct_b20:.2f}) kèm râu xả {wick_pct:.0f}% -> "
                    f"XS bảo thủ EB={ct_prob*100:.1f}% (mua vé rẻ <= ${ct_p_max:.2f})."
                ),
                metrics={
                    "z_dist": round(z_dist, 4),
                    "z_vwap60": round(z_vwap60, 4),
                    "pct_b20": round(pct_b20, 4),
                    "rejection_wick_ratio": round(uw_ratio if ct_dn else lw_ratio, 4),
                },
            )
        )

    # Pick best setup (triggered first, else structural match)
    triggered_setups = [s for s in setups if s.triggered]
    struct_setups = [s for s in setups if s.structural_match]
    best_setup: Optional[Early4m30Setup] = (
        triggered_setups[0] if triggered_setups else (struct_setups[0] if struct_setups else None)
    )

    # ------------------------------------------------------------------
    # Optimal Anti-Whipsaw Lock Filter (@4p-3p30s)
    # ------------------------------------------------------------------
    veto_reasons_vi: list[str] = []
    if not in_window:
        lock_verdict: Literal["CONFIRM", "COUNTER_TREND", "DELAY_VETO", "OUT_OF_WINDOW"] = "OUT_OF_WINDOW"
        should_lock = False
        lock_direction: Literal["UP", "DOWN", "NONE"] = "NONE"
        lock_reason_vi = f"Ngoài cửa sổ @4p–3p30s (tau={tau_v:.1f}s)."
    elif not first_bar_closed:
        lock_verdict = "DELAY_VETO"
        should_lock = False
        lock_direction = "NONE"
        veto_reasons_vi.append("Nến 1 phút đầu phiên chưa đóng hoàn chỉnh.")
        lock_reason_vi = "Chờ đóng nến 1 phút đầu phiên để xác nhận."
    else:
        if conf_4m30 < 0.70:
            veto_reasons_vi.append(f"Độ tin cậy {conf_4m30*100:.1f}% < 70% (vùng nhiễu).")
        if abs(z_dist) < 0.25:
            veto_reasons_vi.append(f"Chop sát Strike (|z|={abs(z_dist):.2f}σ < 0.25σ).")
        if strike_dist_usd < 0.15:
            veto_reasons_vi.append(f"Khoảng cách tới Strike quá sát (${strike_dist_usd:.2f} < $0.15).")
        is_low_vol_chop = (sigma_1m * 10_000.0 < 4.5) or (
            feat is not None and getattr(feat, "market_regime", "normal") == "low_vol_chop"
        )
        if is_low_vol_chop and abs(z_dist) < 0.75:
            veto_reasons_vi.append(
                f"Thị trường biên hẹp low_vol_chop (σ={sigma_1m*10000:.1f}bps, |z|={abs(z_dist):.2f}σ < 0.75σ)."
            )
        if probs is not None and probs.ai_dir in ("UP", "DOWN") and probs.ai_dir != direction_4m30:
            veto_reasons_vi.append(
                f"Xung đột hướng giữa Early-4m30 ({direction_4m30}) và ProbabilityModel ({probs.ai_dir})."
            )
        if opp_wick_ratio >= 0.35:
            veto_reasons_vi.append(f"Râu xả ngược phút 1 lớn ({opp_wick_ratio*100:.0f}% >= 35%).")
        if ntvi_align <= -0.25:
            veto_reasons_vi.append(f"Phân kỳ dòng tiền Taker NTVI ({ntvi_align:+.2f} <= -0.25).")
        if check_poly_gap and strike_gap_usd > strike_gap_max_usd and conf_4m30 < 0.75:
            veto_reasons_vi.append(f"Lệch Strike Binance-Polymarket lớn (${strike_gap_usd:.2f} > ${strike_gap_max_usd:.2f}).")
        if subminute_flip_count >= 2 and abs(z_dist) < 1.5:
            veto_reasons_vi.append(f"Giá lắc qua Strike {subminute_flip_count} lần trong phút 2 (whipsaw).")

        if ct_dn or ct_up:
            ct_obj = next((s for s in setups if s.setup_id == "SNIPER_4M30_CT_BLOWOFF_WICK"), None)
            lock_verdict = "COUNTER_TREND"
            should_lock = False
            lock_direction = "NONE"
            lock_reason_vi = (
                ct_obj.explanation_vi
                if ct_obj is not None
                else "Cảnh báo bẫy râu xả phút 1 cực trị — không đuổi theo xu hướng."
            )
            if not veto_reasons_vi:
                veto_reasons_vi.append("Cảnh báo đảo chiều râu xả quá giãn phút 1.")
        elif not veto_reasons_vi:
            lock_verdict = "CONFIRM"
            should_lock = True
            lock_direction = direction_4m30
            lock_reason_vi = (
                f"Đạt chuẩn Anti-Whipsaw @4p–3p30s ({direction_4m30} {conf_4m30*100:.1f}%): "
                f"|z|={abs(z_dist):.2f}σ, CLV={clv_1m:+.2f}, râu cản {opp_wick_ratio*100:.0f}%."
            )
        else:
            lock_verdict = "DELAY_VETO"
            should_lock = False
            lock_direction = "NONE"
            lock_reason_vi = "Trì hoãn khóa @4p–3p30s: " + " | ".join(veto_reasons_vi[:3])

    rec_action: Literal["ENTER_UP", "ENTER_DOWN", "WAIT"] = "WAIT"
    rec_dir: Literal["UP", "DOWN", "NONE"] = "NONE"
    if best_setup is not None and best_setup.triggered and best_setup.auto_signal_eligible:
        rec_dir = best_setup.direction
        rec_action = "ENTER_UP" if rec_dir == "UP" else "ENTER_DOWN"

    # Top-level P_max & Poly edge summary for direction_4m30 (or active best_setup)
    if best_setup is not None:
        p_max_4m30 = best_setup.p_max
        poly_ask_4m30 = best_setup.poly_ask
        poly_edge_4m30 = best_setup.edge_vs_ask
    else:
        p_max_4m30 = cont_p_max
        poly_ask_4m30 = round(cont_ask, 4) if cont_ask is not None else None
        poly_edge_4m30 = cont_edge

    diagnostics = Early4m30Diagnostics(
        first_bar_closed=first_bar_closed,
        z_dist=_clean_float(z_dist, 0.0, 4),
        strike_dist_usd=_clean_float(strike_dist_usd, 0.0, 2),
        strike_gap_usd=_clean_float(strike_gap_usd, 0.0, 2),
        sigma_1m_bps=_clean_float(sigma_1m * 10_000.0, 8.0, 2),
        vol_ratio=_clean_float(vol_ratio, 1.0, 3),
        clv_1m=_clean_float(clv_1m, 0.0, 4),
        body_ratio=_clean_float(body_ratio, 0.0, 4),
        uw_ratio=_clean_float(uw_ratio, 0.0, 4),
        lw_ratio=_clean_float(lw_ratio, 0.0, 4),
        opp_wick_ratio=_clean_float(opp_wick_ratio, 0.0, 4),
        ret_1m_z=_clean_float(ret_1m_z, 0.0, 4),
        z_vwap60=_clean_float(z_vwap60, 0.0, 4),
        z_vwap240=_clean_float(z_vwap240, 0.0, 4),
        pct_b20=_clean_float(pct_b20, 0.5, 4),
        rsi2=_clean_float(rsi2_val, 50.0, 2),
        mtf_score=int(mtf_score),
        spot_ntvi_1m=_clean_float(spot_ntvi_1m, 0.0, 4),
        fut_ntvi_1m=_clean_float(fut_ntvi_1m, 0.0, 4),
        ntvi_align=_clean_float(ntvi_align, 0.0, 4),
        idx_minus_spot_z=_clean_float(idx_minus_spot_z, 0.0, 4),
        fut_minus_spot_z=_clean_float(fut_minus_spot_z, 0.0, 4),
        z_bs60=_clean_float(z_bs60, 0.0, 4),
        ig_bps=_clean_float(ig_bps, 0.0, 3),
        subminute_flip_count=subminute_flip_count,
        subminute_range_bps=_clean_float(subminute_range_bps, 0.0, 2),
        failure_flags=failure_flags,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return Early4m30ScanResult(
        ts_ms=now_ms_i,
        round_epoch=round_epoch,
        tau_sec=tau_v,
        in_window=in_window,
        p_up_4m30=_clean_float(p_up_4m30, 0.5, 4),
        p_down_4m30=_clean_float(p_down_4m30, 0.5, 4),
        confidence_4m30=_clean_float(conf_4m30, 0.5, 4),
        direction_4m30=direction_4m30,
        lock_verdict=lock_verdict,
        should_lock=should_lock,
        lock_direction=lock_direction,
        lock_reason_vi=lock_reason_vi,
        veto_reasons_vi=veto_reasons_vi,
        setups=setups,
        best_setup=best_setup,
        recommended_action=rec_action,
        recommended_direction=rec_dir,
        p_max_4m30=p_max_4m30,
        poly_ask_4m30=poly_ask_4m30,
        poly_edge_4m30=poly_edge_4m30,
        diagnostics=diagnostics,
        model_version=MODEL_VERSION,
        eval_latency_ms=elapsed_ms,
        is_valid=True,
    )
