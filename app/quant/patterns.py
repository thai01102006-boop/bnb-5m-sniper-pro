from __future__ import annotations

import math
from typing import Any, Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from app.models import FeatureVector, KlineBar

EPS = 1e-9

# Strictly Train-fitted L2 Logistic Regression (C=0.02) on data/splits/train_1m.csv @5:00
D4_FEATURE_NAMES: tuple[str, ...] = (
    "streak_1m",
    "streak_5m",
    "z_vwap60",
    "z_vwap240",
    "rsi2_centered",
    "rsi14_centered",
    "pct_b20_centered",
    "clv_1m",
    "clv_5m",
    "wick_asym_1m",
    "wick_asym_5m",
    "ret_5m_atr",
    "ret_15m_atr",
    "z_vd1",
    "z_vd5",
    "z_fvd1",
    "z_fvd5",
    "cvd_div_5m",
    "z_bs60",
    "z_bm60",
    "ig_bps",
    "fut_lead_1m_bps",
)

D4_SCALER_MEAN: tuple[float, ...] = (
    -0.00473003,
    -0.06630968,
    -0.04182271,
    -0.06452817,
    -0.00738309,
    -0.00532752,
    -0.00777507,
    -0.00745493,
    -0.01587239,
    -0.00536396,
    -0.00182225,
    -0.01388904,
    -0.02358038,
    0.00049856,
    -0.01146118,
    0.00338528,
    -0.00634697,
    -0.00818191,
    0.00090994,
    0.00226811,
    -0.22373315,
    -0.00216341,
)

D4_SCALER_SCALE: tuple[float, ...] = (
    2.2937112,
    2.20452927,
    1.48623091,
    1.45193885,
    0.64263042,
    0.24056847,
    0.32496675,
    0.84969783,
    0.72727978,
    0.38904172,
    0.38724137,
    0.76811326,
    0.96186649,
    1.03341542,
    1.18344631,
    0.95399129,
    1.16742515,
    1.22126444,
    1.0782808,
    1.04338355,
    1.35829645,
    0.6858323,
)

D4_COEF: tuple[float, ...] = (
    0.02745999,
    -0.01943497,
    -0.06409976,
    -0.04319741,
    0.02429863,
    0.05898712,
    -0.04972877,
    -0.00102121,
    0.05334287,
    0.02620785,
    -0.07686798,
    -0.0479413,
    0.00576916,
    -0.01223886,
    0.00623738,
    -0.01308647,
    -0.02110517,
    0.00879482,
    0.13398993,
    -0.0477133,
    0.00242402,
    0.01500676,
)

D4_INTERCEPT: float = -0.02820699


class DetectedPattern(BaseModel):
    id: str
    name_en: str
    name_vi: str
    category: Literal["RETAIL_CANDLE", "COUNTER_TREND", "ORDERFLOW", "COMPOSITE"]
    direction: Literal["UP", "DOWN"]
    timeframe: Literal["5m", "1m", "MULTI"]
    strength: float
    retail_claim: str = ""
    empirical_note_vi: str = ""
    explanation_vi: str = ""
    holdout_ev_verified: bool = False
    r4_gated: bool = True
    auto_signal_eligible: bool = False
    metrics: dict[str, float] = Field(default_factory=dict)


class CounterTrendState(BaseModel):
    active: bool = False
    direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    streak_1m: int = 0
    streak_5m: int = 0
    rsi2: float = 50.0
    bb_pct_b: float = 0.5
    z_vwap: float = 0.0
    cvd_divergence: float = 0.0
    absorption_score: float = 0.0
    summary_vi: str = ""


class PostRoundRecommendation(BaseModel):
    direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    confidence: float = 0.50
    status: Literal["RECOMMEND_UP", "RECOMMEND_DOWN", "WATCH", "WAIT"] = "WAIT"
    action_label_vi: str = "ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)"
    rule_id: str = "NONE"
    rule_name_vi: str = "Chưa có tín hiệu @5:00 đạt chuẩn"
    triggers_vi: list[str] = Field(default_factory=list)
    counter_factors_vi: list[str] = Field(default_factory=list)
    holdout_ev_verified: bool = False
    r4_gated: bool = True
    auto_signal_eligible: bool = False
    holdout_wr: Optional[float] = None
    holdout_ci_low: Optional[float] = None
    holdout_ci_high: Optional[float] = None
    holdout_ev_post_fee: Optional[float] = None
    holdout_sample_n: Optional[int] = None
    holdout_caveat_vi: str = ""
    explanation_vi: str = ""


class AIIntervention(BaseModel):
    bias_dir: Literal["UP", "DOWN", "NONE"] = "NONE"
    confidence_delta: float = 0.0
    veto_reason_vi: str = ""
    confirm_reason_vi: str = ""


class PatternScanResult(BaseModel):
    ts_ms: int
    round_epoch: int
    tau_sec: float
    patterns: list[DetectedPattern] = Field(default_factory=list)
    post_round_rec: PostRoundRecommendation = Field(default_factory=PostRoundRecommendation)
    counter_trend_state: CounterTrendState = Field(default_factory=CounterTrendState)
    ai_intervention: AIIntervention = Field(default_factory=AIIntervention)
    d4_p_up: float = 0.50
    eligible_rule_ids: list[str] = Field(default_factory=list)
    intra_eligible: bool = False
    is_valid: bool = True


# M2 Independent Sealed Holdout Verdicts (frozen — NEVER tune on holdout)
R4_ELIGIBLE_RULE_STATS: dict[str, dict[str, Any]] = {
    "B3_VWAP240_Z2.0_S2.0_REV": {
        "holdout_wr": 0.5751,
        "holdout_ci_low": 0.511,
        "holdout_ci_high": 0.637,
        "holdout_ev_post_fee": 0.0326,
        "holdout_sample_n": 233,
        "poly_3s_wr": 0.750,
        "poly_3s_n": 44,
        "poly_3s_ev": 0.2071,
        "caveat_vi": "Holdout A Spot WR 57.51% (N=233, EV +3.26¢), Index 59.23% (+4.98¢), Poly CLOB +3s 75.0% (N=44, EV +20.71¢).",
    },
    "D4_LOGIT_CONF_56": {
        "holdout_wr": 0.5785,
        "holdout_ci_low": 0.554,
        "holdout_ci_high": 0.603,
        "holdout_ev_post_fee": 0.0360,
        "holdout_sample_n": 1528,
        "poly_3s_wr": 0.556,
        "poly_3s_n": 266,
        "poly_3s_ev": 0.0219,
        "caveat_vi": "Holdout A Spot gộp (>=56%) WR 57.85% (N=1,528, EV +3.60¢), Holdout B 69.57% (16/23), Poly CLOB +3s 55.6% (N=266, EV +2.19¢). Lớp con >=58% (D4_LOGIT_CONF_58) chỉ giữ để chẩn đoán, không chạy độc lập.",
    },
    "INTRA_B3_VWAP_WICK_tau180": {
        "holdout_wr": 0.3125,
        "holdout_ci_low": 0.212,
        "holdout_ci_high": 0.434,
        "holdout_ev_post_fee": 0.1341,
        "holdout_sample_n": 64,
        "poly_3s_wr": 0.300,
        "poly_3s_n": 10,
        "poly_3s_ev": 0.1989,
        "caveat_vi": "Cỡ mẫu Poly CLOB còn nhỏ (N=10, 3/10 thắng, CI [10.8%, 60.3%]; Holdout B 0/1; Holdout A Index 21.88% vs Spot 31.25%) — chỉ hợp lệ khi giá share <= $0.28 và quản trị size nhỏ.",
    },
}


# ---------------------------------------------------------------------------
# Pure Causal Math & Indicator Primitives (Zero Lookahead)
# ---------------------------------------------------------------------------

def _clean_float(val: float, default: float = 0.0, ndigits: Optional[int] = None) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return round(f, ndigits) if ndigits is not None else f


def _sigmoid(x: float) -> float:
    if not math.isfinite(x):
        return 0.5
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-x))


def _causal_closed_1m(bars: Sequence[KlineBar], cutoff_ms: int, strict_open_before_ms: Optional[int] = None) -> list[KlineBar]:
    """Return sorted closed 1m bars strictly finalized <= cutoff_ms (and open < strict_open_before_ms)."""
    seen: dict[int, KlineBar] = {}
    for b in bars:
        if not b.is_closed:
            continue
        if b.open_time_ms >= cutoff_ms:
            continue
        if strict_open_before_ms is not None and b.open_time_ms >= strict_open_before_ms:
            continue
        if b.close_time_ms > cutoff_ms:
            continue
        if not (
            math.isfinite(b.open)
            and math.isfinite(b.high)
            and math.isfinite(b.low)
            and math.isfinite(b.close)
            and math.isfinite(b.volume)
            and math.isfinite(b.taker_buy_base_vol)
        ):
            continue
        if not (b.open > 0.0 and b.high >= b.low > 0.0 and b.close > 0.0 and b.volume >= 0.0):
            continue
        seen[b.open_time_ms] = b
    return [seen[k] for k in sorted(seen.keys())]


def _resample_closed_5m(bars_1m: Sequence[KlineBar], before_epoch_ms: int) -> list[KlineBar]:
    """Deterministically resample complete 5m bars strictly ending before before_epoch_ms."""
    buckets: dict[int, list[KlineBar]] = {}
    for b in bars_1m:
        if b.open_time_ms >= before_epoch_ms:
            continue
        ep_ms = (b.open_time_ms // 300_000) * 300_000
        buckets.setdefault(ep_ms, []).append(b)
    out: list[KlineBar] = []
    for ep_ms in sorted(buckets.keys()):
        grp = sorted(buckets[ep_ms], key=lambda x: x.open_time_ms)
        if len(grp) < 5:
            continue
        if grp[-1].open_time_ms - grp[0].open_time_ms != 240_000:
            continue
        out.append(
            KlineBar(
                open_time_ms=ep_ms,
                open=grp[0].open,
                high=max(x.high for x in grp),
                low=min(x.low for x in grp),
                close=grp[-1].close,
                volume=sum(x.volume for x in grp),
                close_time_ms=ep_ms + 299_999,
                taker_buy_base_vol=sum(x.taker_buy_base_vol for x in grp),
                is_closed=True,
            )
        )
    return out


def _rolling_mean_excl(arr: np.ndarray, w: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= w or w <= 0:
        return out
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    out[w:] = (cs[w:-1] - cs[:-w - 1]) / w
    return out


def _rolling_mean_incl(arr: np.ndarray, w: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < w or w <= 0:
        return out
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    out[w - 1 :] = (cs[w:] - cs[:-w]) / w
    return out


def _rolling_std_incl(arr: np.ndarray, w: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < w or w <= 0:
        return out
    wins = np.lib.stride_tricks.sliding_window_view(arr, w)
    out[w - 1 :] = np.std(wins, axis=1, ddof=0)
    return out


def _rolling_vwap_and_z(
    c: np.ndarray, h: np.ndarray, l: np.ndarray, v: np.ndarray, w: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal rolling VWAP and Z-score, clamping zero-volume windows safely to z=0.0."""
    n = len(c)
    if n < w or w <= 0:
        return np.copy(c), np.zeros(n, dtype=np.float64)
    tp = (h + l + c) / 3.0
    v_pos = np.maximum(v, 0.0)
    tp_v = tp * v_pos
    v_mean = _rolling_mean_incl(v_pos, w)
    tpv_mean = _rolling_mean_incl(tp_v, w)
    vol_ok = np.isfinite(v_mean) & (v_mean > EPS)
    vwap = np.where(np.isfinite(v_mean), np.where(vol_ok, tpv_mean / np.where(vol_ok, v_mean, 1.0), c), np.nan)
    diff = c - vwap
    diff_sd = _rolling_std_incl(diff, w)
    sd_ok = np.isfinite(diff_sd) & (diff_sd > EPS)
    z_vwap = np.where(
        vol_ok & sd_ok,
        diff / np.where(sd_ok, diff_sd, 1.0),
        0.0,
    )
    return vwap, z_vwap


def _roll_sum_z_prev(arr: np.ndarray, w: int, z_win: int = 60) -> np.ndarray:
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n < w + z_win or w <= 0 or z_win <= 0:
        return out
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    valid_sums = cs[w:] - cs[:-w]
    if len(valid_sums) <= z_win:
        return out
    wins = np.lib.stride_tricks.sliding_window_view(valid_sums[:-1], z_win)
    mu = np.mean(wins, axis=1)
    sd = np.maximum(np.std(wins, axis=1, ddof=0), EPS)
    out[w - 1 + z_win :] = (valid_sums[z_win:] - mu) / sd
    return out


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
    atr = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return atr
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    if n > 1:
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
        )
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
    up = high[1:] - high[:-1]
    dn = low[:-1] - low[1:]
    pdm[1:] = np.where((up > dn) & (up > 0.0), up, 0.0)
    ndm[1:] = np.where((dn > up) & (dn > 0.0), dn, 0.0)
    tr[1:] = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
    )
    atr = np.zeros(n, dtype=np.float64)
    sp = np.zeros(n, dtype=np.float64)
    sn = np.zeros(n, dtype=np.float64)
    atr[period] = float(np.sum(tr[1 : period + 1]))
    sp[period] = float(np.sum(pdm[1 : period + 1]))
    sn[period] = float(np.sum(ndm[1 : period + 1]))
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


def _compute_streak(sgn: np.ndarray) -> np.ndarray:
    out = np.zeros(len(sgn), dtype=np.int32)
    for i in range(len(sgn)):
        if sgn[i] > 0:
            out[i] = (out[i - 1] + 1) if (i > 0 and out[i - 1] > 0) else 1
        elif sgn[i] < 0:
            out[i] = (out[i - 1] - 1) if (i > 0 and out[i - 1] < 0) else -1
        else:
            out[i] = 0
    return out


def _align_series(ref_bars: Sequence[KlineBar], target_bars: Sequence[KlineBar]) -> list[KlineBar]:
    by_open = {b.open_time_ms: b for b in target_bars}
    aligned: list[KlineBar] = []
    for rb in ref_bars:
        tb = by_open.get(rb.open_time_ms)
        aligned.append(tb if tb is not None else rb)
    return aligned


def _build_bar_arrays(bars: Sequence[KlineBar]) -> dict[str, np.ndarray]:
    o = np.asarray([b.open for b in bars], dtype=np.float64)
    h = np.asarray([b.high for b in bars], dtype=np.float64)
    l = np.asarray([b.low for b in bars], dtype=np.float64)
    c = np.asarray([b.close for b in bars], dtype=np.float64)
    v = np.asarray([b.volume for b in bars], dtype=np.float64)
    tb = np.asarray([b.taker_buy_base_vol for b in bars], dtype=np.float64)
    rng = np.maximum(h - l, EPS)
    body = c - o
    abs_body = np.abs(body)
    uw = np.maximum(0.0, h - np.maximum(o, c))
    lw = np.maximum(0.0, np.minimum(o, c) - l)
    sgn = np.where(body > 0.0, 1, np.where(body < 0.0, -1, 0))
    ret1 = np.zeros_like(c)
    if len(c) > 1:
        ret1[1:] = np.log(np.maximum(c[1:], EPS) / np.maximum(c[:-1], EPS))
    tbr = np.clip(tb / np.maximum(v, EPS), 0.0, 1.0)
    vd = 2.0 * tb - v
    return {
        "o": o, "h": h, "l": l, "c": c, "v": v, "tb": tb,
        "rng": rng, "body": body, "abs_body": abs_body,
        "uw": uw, "lw": lw, "sgn": sgn, "ret1": ret1,
        "tbr": tbr, "vd": vd,
    }


def _d4_predict_from_features(feat_vals: Sequence[float]) -> float:
    z = D4_INTERCEPT
    for val, mu, sc, w in zip(feat_vals, D4_SCALER_MEAN, D4_SCALER_SCALE, D4_COEF):
        v = 0.0 if (not math.isfinite(val)) else float(val)
        z += w * ((v - mu) / max(sc, EPS))
    return _sigmoid(z)


def _compute_double_top_bottom_at_end(s1: dict[str, np.ndarray], atr_val: float) -> int:
    n = len(s1["c"])
    if n < 20 or not math.isfinite(atr_val) or atr_val <= EPS:
        return 0
    lows = s1["l"][-20:]
    highs = s1["h"][-20:]
    c_end = float(s1["c"][-1])
    sgn_end = int(s1["sgn"][-1])
    idx_b = int(np.argmin(lows[-3:])) + 17
    if idx_b >= 5:
        lb = float(lows[idx_b])
        earlier = lows[: idx_b - 3]
        idx_a = int(np.argmin(earlier))
        la = float(earlier[idx_a])
        mid_high = float(np.max(highs[idx_a : idx_b + 1]))
        if abs(la - lb) <= 0.30 * atr_val and (mid_high - max(la, lb)) >= 0.80 * atr_val:
            if c_end > lb + 0.15 * atr_val and sgn_end > 0:
                return 1
    idx_b = int(np.argmax(highs[-3:])) + 17
    if idx_b >= 5:
        hb = float(highs[idx_b])
        earlier = highs[: idx_b - 3]
        idx_a = int(np.argmax(earlier))
        ha = float(earlier[idx_a])
        mid_low = float(np.min(lows[idx_a : idx_b + 1]))
        if abs(ha - hb) <= 0.30 * atr_val and (min(ha, hb) - mid_low) >= 0.80 * atr_val:
            if c_end < hb - 0.15 * atr_val and sgn_end < 0:
                return -1
    return 0


def _append_pattern(
    patterns: list[DetectedPattern],
    pid: str,
    name_en: str,
    name_vi: str,
    category: Literal["RETAIL_CANDLE", "COUNTER_TREND", "ORDERFLOW", "COMPOSITE"],
    direction: Literal["UP", "DOWN"],
    timeframe: Literal["5m", "1m", "MULTI"],
    strength: float,
    retail_claim: str,
    empirical_note_vi: str,
    explanation_vi: str,
    metrics: dict[str, float],
) -> None:
    clean_strength = _clean_float(strength, 0.0)
    is_eligible = pid in R4_ELIGIBLE_RULE_STATS
    patterns.append(
        DetectedPattern(
            id=pid,
            name_en=name_en,
            name_vi=name_vi,
            category=category,
            direction=direction,
            timeframe=timeframe,
            strength=round(max(0.0, min(1.0, clean_strength)), 3),
            retail_claim=retail_claim,
            empirical_note_vi=empirical_note_vi,
            explanation_vi=explanation_vi,
            holdout_ev_verified=is_eligible,
            r4_gated=not is_eligible,
            auto_signal_eligible=is_eligible,
            metrics={k: _clean_float(v, 0.0, 4) for k, v in metrics.items()},
        )
    )


def detect_post_round_and_counter_patterns(
    bars_1m: Sequence[KlineBar],
    fut_bars_1m: Optional[Sequence[KlineBar]] = None,
    index_bars_1m: Optional[Sequence[KlineBar]] = None,
    mark_bars_1m: Optional[Sequence[KlineBar]] = None,
    now_ms: int = 0,
    tau_sec: float = 300.0,
    active_strike: float = 0.0,
    spot_price: float = 0.0,
    feat: Optional[FeatureVector] = None,
) -> PatternScanResult:
    """Strictly causal @5:00 post-round & intra-round candlestick / counter-trend / orderflow scanner.

    Causality contract:
    - Uses ONLY finalized 1m bars strictly `< now_ms` (`close_time_ms <= now_ms`, `is_closed=True`).
    - For `@5:00` post-round bar-close patterns & D4 composite score, uses ONLY finalized bars
      strictly preceding the current 5m round epoch `round_start_ms = (now_ms // 300_000) * 300_000`
      (`open_time_ms < round_start_ms`).
    - For intra-round counter-trend state (`CounterTrendState`), uses closed 1m bars `<= now_ms`.
    """
    tau_sec_v = _clean_float(tau_sec, 0.0)
    active_strike_v = _clean_float(active_strike, 0.0)
    if active_strike_v <= 0.0:
        active_strike_v = 0.0
    spot_price_v = _clean_float(spot_price, 0.0)
    if spot_price_v <= 0.0:
        spot_price_v = 0.0

    round_epoch = (now_ms // 300_000) * 300
    round_start_ms = round_epoch * 1000

    # Strictly causal closed 1m bars up to now_ms
    k1_now = _causal_closed_1m(bars_1m, cutoff_ms=now_ms)
    # Strictly finalized 1m bars before current 5m round open (used for @5:00 post-round rules)
    k1_pre = _causal_closed_1m(bars_1m, cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)

    if len(k1_pre) < 60 or len(k1_now) < 60:
        return PatternScanResult(
            ts_ms=now_ms,
            round_epoch=round_epoch,
            tau_sec=round(tau_sec_v, 2),
            post_round_rec=PostRoundRecommendation(
                status="WAIT",
                rule_id="INSUFFICIENT_HISTORY",
                rule_name_vi="Chưa đủ dữ liệu nến lịch sử để quét @5:00",
                counter_factors_vi=[f"Chỉ có {len(k1_pre)} nến 1m trước phiên (cần >= 60 nến)."],
                explanation_vi=(
                    f"Chưa đủ lịch sử nến 1m khép kín trước giờ mở phiên ({len(k1_pre)}/60 nến) -> "
                    "tạm giữ WAIT để tránh tín hiệu nhiễu."
                ),
            ),
            counter_trend_state=CounterTrendState(
                summary_vi="Chưa đủ dữ liệu nến khép kín để đánh giá trạng thái chạy ngược xu thế."
            ),
            is_valid=False,
        )

    # Keep trailing 480 bars for fast indicator warmup (240 VWAP + 60 CVD z-score + 100 ATR)
    k1_pre_tail = k1_pre[-480:]
    k5_pre = _resample_closed_5m(k1_pre, before_epoch_ms=round_start_ms)
    if len(k5_pre) < 25:
        return PatternScanResult(
            ts_ms=now_ms,
            round_epoch=round_epoch,
            tau_sec=round(tau_sec_v, 2),
            post_round_rec=PostRoundRecommendation(
                status="WAIT",
                rule_id="INSUFFICIENT_5M_HISTORY",
                rule_name_vi="Chưa đủ dữ liệu nến 5m trước phiên",
                counter_factors_vi=[f"Chỉ có {len(k5_pre)} nến 5m (cần >= 25 nến)."],
                explanation_vi=f"Cần tối thiểu 25 nến 5m khép kín (hiện có {len(k5_pre)}) -> Giữ WAIT.",
            ),
            counter_trend_state=CounterTrendState(summary_vi="Chưa đủ lịch sử nến 5m."),
            is_valid=False,
        )

    def _f(arr: np.ndarray, idx: int, default: float = 0.0) -> float:
        val = float(arr[idx])
        return val if math.isfinite(val) else default

    s1 = _build_bar_arrays(k1_pre_tail)
    atr14 = _wilder_atr(s1["h"], s1["l"], s1["c"], 14)
    raw_atr1 = _f(atr14, -1, 0.0)
    roll_vol60 = float(np.sum(s1["v"][-60:]))

    if raw_atr1 <= EPS or roll_vol60 <= EPS:
        s_now_dead = _build_bar_arrays(k1_now[-60:])
        st1_now_dead = int(_compute_streak(s_now_dead["sgn"])[-1])
        return PatternScanResult(
            ts_ms=now_ms,
            round_epoch=round_epoch,
            tau_sec=round(tau_sec_v, 2),
            patterns=[],
            post_round_rec=PostRoundRecommendation(
                direction="NONE",
                confidence=0.5,
                status="WAIT",
                rule_id="DEAD_OR_ZERO_VOL_FEED",
                rule_name_vi="Feed đóng băng hoặc khối lượng bằng 0",
                triggers_vi=[],
                counter_factors_vi=[
                    "Biên độ ATR14 <= 1e-9 hoặc tổng khối lượng 60 phút <= 1e-9 (Z_VWAP60=+0.00) -> giữ WAIT."
                ],
                holdout_ev_verified=False,
                r4_gated=True,
                explanation_vi=(
                    "Dữ liệu nến không có biến động hoặc khối lượng giao dịch bằng 0 "
                    "(Z_VWAP60=+0.00, Z_VWAP240=+0.00) -> tạm giữ WAIT."
                ),
            ),
            counter_trend_state=CounterTrendState(
                active=False,
                direction="NONE",
                streak_1m=st1_now_dead,
                streak_5m=0,
                rsi2=50.0,
                bb_pct_b=0.5,
                z_vwap=0.0,
                cvd_divergence=0.0,
                absorption_score=0.0,
                summary_vi="Feed không có biến động hoặc volume bằng 0 (Z_VWAP=0.00) -> không kích hoạt ngược xu thế.",
            ),
            ai_intervention=AIIntervention(bias_dir="NONE", confidence_delta=0.0),
            d4_p_up=0.5,
            is_valid=True,
        )

    # Align futures, index, mark strictly before round_start_ms (fallback to spot if absent)
    f1_raw = _causal_closed_1m(fut_bars_1m or [], cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    i1_raw = _causal_closed_1m(index_bars_1m or [], cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    m1_raw = _causal_closed_1m(mark_bars_1m or [], cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)

    has_fut = len(f1_raw) >= 60
    has_idx = len(i1_raw) >= 60
    has_mark = len(m1_raw) >= 60

    f1_pre = _align_series(k1_pre_tail, f1_raw) if has_fut else k1_pre_tail
    i1_pre = _align_series(k1_pre_tail, i1_raw) if has_idx else k1_pre_tail
    m1_pre = _align_series(k1_pre_tail, m1_raw) if has_mark else f1_pre

    sf1 = _build_bar_arrays(f1_pre) if has_fut else s1
    si1 = _build_bar_arrays(i1_pre) if has_idx else s1
    sm1 = _build_bar_arrays(m1_pre) if (has_mark or has_fut) else s1

    # 1m indicators strictly up to t-1 (index -1 of s1)
    atr100 = _wilder_atr(s1["h"], s1["l"], s1["c"], 100)
    rsi2 = _wilder_rsi(s1["c"], 2)
    rsi14 = _wilder_rsi(s1["c"], 14)
    ema20 = _ema(s1["c"], 20)
    bb_mu = _rolling_mean_incl(s1["c"], 20)
    bb_sd = _rolling_std_incl(s1["c"], 20)
    pct_b20 = (s1["c"] - (bb_mu - 2.0 * bb_sd)) / np.maximum(4.0 * bb_sd, EPS)
    pct_b25 = (s1["c"] - (bb_mu - 2.5 * bb_sd)) / np.maximum(5.0 * bb_sd, EPS)
    rvol20 = s1["v"] / np.maximum(_rolling_mean_excl(s1["v"], 20), EPS)
    fut_rvol20 = (sf1["v"] / np.maximum(_rolling_mean_excl(sf1["v"], 20), EPS)) if has_fut else np.ones(len(s1["v"]), dtype=np.float64)
    streak_1m = _compute_streak(s1["sgn"])

    _, z_vwap60 = _rolling_vwap_and_z(s1["c"], s1["h"], s1["l"], s1["v"], 60)
    _, z_vwap240 = _rolling_vwap_and_z(s1["c"], s1["h"], s1["l"], s1["v"], 240)

    z_vd1 = _roll_sum_z_prev(s1["vd"], 1, 60)
    z_vd5 = _roll_sum_z_prev(s1["vd"], 5, 60)
    z_fvd1 = _roll_sum_z_prev(sf1["vd"], 1, 60) if has_fut else np.zeros(len(s1["vd"]), dtype=np.float64)
    z_fvd5 = _roll_sum_z_prev(sf1["vd"], 5, 60) if has_fut else np.zeros(len(s1["vd"]), dtype=np.float64)

    if has_fut:
        bs = 1e4 * (sf1["c"] - s1["c"]) / np.maximum(s1["c"], EPS)
        z_bs60 = (bs - _rolling_mean_incl(bs, 60)) / np.maximum(_rolling_std_incl(bs, 60), EPS)
    else:
        z_bs60 = np.zeros(len(s1["c"]), dtype=np.float64)

    if has_mark and has_idx:
        bm = 1e4 * (sm1["c"] - si1["c"]) / np.maximum(si1["c"], EPS)
        z_bm60 = (bm - _rolling_mean_incl(bm, 60)) / np.maximum(_rolling_std_incl(bm, 60), EPS)
    else:
        z_bm60 = np.zeros(len(s1["c"]), dtype=np.float64)

    ig = (1e4 * (si1["c"] - s1["c"]) / np.maximum(s1["c"], EPS)) if has_idx else np.zeros(len(s1["c"]), dtype=np.float64)
    sd20_ret = _rolling_std_incl(s1["ret1"], 20)

    # 5m indicators strictly up to M_{-1} (index -1 of s5)
    k5_tail = k5_pre[-120:]
    s5 = _build_bar_arrays(k5_tail)
    b5_atr14 = _wilder_atr(s5["h"], s5["l"], s5["c"], 14)
    b5_streak = _compute_streak(s5["sgn"])
    _, b5_z_vwap12 = _rolling_vwap_and_z(s5["c"], s5["h"], s5["l"], s5["v"], 12)

    # Shorthand scalars at t-1 (1m) and M_{-1} (5m)
    i1, i2, i3 = -1, -2, -3
    p1, p2, p3 = -1, -2, -3

    atr1 = max(raw_atr1, EPS)
    atr100_v = max(_f(atr100, i1, atr1), EPS)
    atr5 = max(_f(b5_atr14, p1, atr1 * 2.2), EPS)
    zw60 = _f(z_vwap60, i1, 0.0)
    zw240 = _f(z_vwap240, i1, 0.0)
    ema_stretch = (float(s1["c"][i1]) - _f(ema20, i1, float(s1["c"][i1]))) / atr1
    pctb1 = _f(pct_b20, i1, 0.5)
    pctb1_25 = _f(pct_b25, i1, 0.5)
    rvol1 = _f(rvol20, i1, 1.0)
    frvol1 = _f(fut_rvol20, i1, 1.0)
    st1 = int(streak_1m[i1])
    st5 = int(b5_streak[p1])

    # D4 Logistic @5:00 Prediction (strictly <= t-1)
    r_fut_1m = math.log(max(float(sf1["c"][i1]), EPS) / max(float(sf1["c"][i2]), EPS)) if has_fut else 0.0
    lead_1m_bps = 1e4 * (r_fut_1m - float(s1["ret1"][i1])) if has_fut else 0.0
    clv_1m_v = ((float(s1["c"][i1]) - float(s1["l"][i1])) - (float(s1["h"][i1]) - float(s1["c"][i1]))) / float(s1["rng"][i1])
    clv_5m_v = ((float(s5["c"][p1]) - float(s5["l"][p1])) - (float(s5["h"][p1]) - float(s5["c"][p1]))) / float(s5["rng"][p1])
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

    d4_vec = [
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
    ]
    d4_p_up = _d4_predict_from_features(d4_vec)

    patterns: list[DetectedPattern] = []

    # ------------------------------------------------------------------
    # 1. FAMILY A — Retail "98% Sure-Shot" Candlesticks (5m & 1m @5:00)
    # ------------------------------------------------------------------
    # A1: Pin Bar / Hammer / Shooting Star (5m raw + 1m raw & filtered)
    b5_lw1, b5_uw1, b5_abs1, b5_rng1 = float(s5["lw"][p1]), float(s5["uw"][p1]), float(s5["abs_body"][p1]), float(s5["rng"][p1])
    if b5_lw1 >= 2.0 * max(b5_abs1, 0.05 * b5_rng1) and b5_uw1 <= 0.20 * b5_rng1 and b5_abs1 <= 0.35 * b5_rng1 and b5_rng1 >= 0.5 * atr5:
        _append_pattern(
            patterns, "A1_PIN_RAW_5m_a2.0", "Pin Bar / Hammer (5m Raw)", "Nến Búa / Pin Bar Tăng (5m Thô)",
            "RETAIL_CANDLE", "UP", "5m", 0.35, "Quảng cáo 85–95% chắc ăn",
            "Kiểm chứng Train/Val: Pin Bar thô 5m chỉ đạt ~47.5–49.6% WR (lỗ phí Polymarket nếu không lọc cực trị).",
            f"Nến 5m vừa đóng có râu dưới {b5_lw1/max(b5_abs1,1.0):.1f}x thân nến, thân nhỏ ({b5_abs1/b5_rng1*100:.0f}% biên độ).",
            {"wick_ratio": b5_lw1 / max(b5_abs1, 0.1), "body_pct": b5_abs1 / b5_rng1},
        )
    elif b5_uw1 >= 2.0 * max(b5_abs1, 0.05 * b5_rng1) and b5_lw1 <= 0.20 * b5_rng1 and b5_abs1 <= 0.35 * b5_rng1 and b5_rng1 >= 0.5 * atr5:
        _append_pattern(
            patterns, "A1_PIN_RAW_5m_a2.0", "Pin Bar / Shooting Star (5m Raw)", "Nến Sao Băng / Pin Bar Giảm (5m Thô)",
            "RETAIL_CANDLE", "DOWN", "5m", 0.35, "Quảng cáo 85–95% chắc ăn",
            "Kiểm chứng Train/Val: Pin Bar thô 5m chỉ đạt ~47.5–49.6% WR (lỗ phí Polymarket nếu không lọc cực trị).",
            f"Nến 5m vừa đóng có râu trên {b5_uw1/max(b5_abs1,1.0):.1f}x thân nến, thân nhỏ ({b5_abs1/b5_rng1*100:.0f}% biên độ).",
            {"wick_ratio": b5_uw1 / max(b5_abs1, 0.1), "body_pct": b5_abs1 / b5_rng1},
        )

    lw1, uw1, abs1, rng1 = float(s1["lw"][i1]), float(s1["uw"][i1]), float(s1["abs_body"][i1]), float(s1["rng"][i1])
    prior_dn_1m = (float(s1["c"][i2]) - float(s1["c"][-7])) < -1.0 * atr1
    prior_up_1m = (float(s1["c"][i2]) - float(s1["c"][-7])) > 1.0 * atr1
    pin1_bull = lw1 >= 2.0 * max(abs1, 0.05 * rng1) and uw1 <= 0.20 * rng1 and abs1 <= 0.35 * rng1 and rng1 >= 0.5 * atr1
    pin1_bear = uw1 >= 2.0 * max(abs1, 0.05 * rng1) and lw1 <= 0.20 * rng1 and abs1 <= 0.35 * rng1 and rng1 >= 0.5 * atr1
    if pin1_bull:
        if rng1 >= 0.6 * atr1 and prior_dn_1m and (pctb1 < 0.15 or zw60 <= -1.5):
            _append_pattern(
                patterns, "A1_PIN_FILTERED_1m", "Filtered Hammer Pin Bar (1m)", "Nến Búa Pin Bar Có Lọc BB/VWAP (1m)",
                "RETAIL_CANDLE", "UP", "1m", 0.78, "Cần lọc S&R / BB / VWAP",
                "Thực nghiệm Train/Val: Khi lọc thêm giảm trước đó + quá bán BB/VWAP, tỷ lệ thắng tăng lên 57.6%–64.4%.",
                f"Râu dưới 1m dài {lw1/max(abs1,0.5):.1f}x thân tại vùng quá giãn (BB%B={pctb1:.2f}, Z_VWAP60={zw60:+.2f}).",
                {"wick_ratio": lw1 / max(abs1, 0.5), "pct_b": pctb1, "z_vwap60": zw60},
            )
        else:
            _append_pattern(
                patterns, "A1_PIN_RAW_1m_a2.0", "Pin Bar / Hammer (1m Raw)", "Nến Búa / Pin Bar Tăng (1m Thô)",
                "RETAIL_CANDLE", "UP", "1m", 0.35, "Đồn thổi 85–95% chắc ăn",
                "Thực nghiệm Train/Val: Pin Bar 1m thô chưa lọc chỉ đạt ~49.3%–52.8% WR.",
                f"Nến 1m cuối phiên có râu dưới {lw1/max(abs1,0.5):.1f}x thân nhưng chưa đạt ngưỡng quá giãn BB/VWAP.",
                {"wick_ratio": lw1 / max(abs1, 0.5), "z_vwap60": zw60},
            )
    elif pin1_bear:
        if rng1 >= 0.6 * atr1 and prior_up_1m and (pctb1 > 0.85 or zw60 >= 1.5):
            _append_pattern(
                patterns, "A1_PIN_FILTERED_1m", "Filtered Shooting Star (1m)", "Nến Sao Băng Có Lọc BB/VWAP (1m)",
                "RETAIL_CANDLE", "DOWN", "1m", 0.78, "Cần lọc S&R / BB / VWAP",
                "Thực nghiệm Train/Val: Khi lọc thêm tăng trước đó + quá mua BB/VWAP, tỷ lệ thắng đạt 57.6%–64.4%.",
                f"Râu trên 1m dài {uw1/max(abs1,0.5):.1f}x thân tại vùng quá mua (BB%B={pctb1:.2f}, Z_VWAP60={zw60:+.2f}).",
                {"wick_ratio": uw1 / max(abs1, 0.5), "pct_b": pctb1, "z_vwap60": zw60},
            )
        else:
            _append_pattern(
                patterns, "A1_PIN_RAW_1m_a2.0", "Pin Bar / Shooting Star (1m Raw)", "Nến Sao Băng / Pin Bar Giảm (1m Thô)",
                "RETAIL_CANDLE", "DOWN", "1m", 0.35, "Đồn thổi 85–95% chắc ăn",
                "Thực nghiệm Train/Val: Pin Bar 1m thô chưa lọc chỉ đạt ~49.3%–52.8% WR.",
                f"Nến 1m cuối phiên có râu trên {uw1/max(abs1,0.5):.1f}x thân nhưng chưa đạt ngưỡng quá giãn BB/VWAP.",
                {"wick_ratio": uw1 / max(abs1, 0.5), "z_vwap60": zw60},
            )

    # A2: Bullish / Bearish Engulfing (5m & 1m)
    if s5["body"][p2] < 0 and s5["body"][p1] > 0 and s5["o"][p1] <= s5["c"][p2] + 0.05 * atr5 and s5["c"][p1] >= s5["o"][p2] and s5["abs_body"][p1] >= s5["abs_body"][p2] >= 0.2 * atr5:
        _append_pattern(
            patterns, "A2_ENGULF_RAW_5m_e1.00", "Bullish Engulfing (5m)", "Nến Nhấn Chìm Tăng (5m)",
            "RETAIL_CANDLE", "UP", "5m", 0.40, "Đồn thổi đảo chiều chắc ăn",
            "Kiểm chứng Train/Val: Engulfing 5m thô chỉ đạt ~49.2%–51.0% WR (EV âm sau phí).",
            "Nến 5m đóng cửa vừa nuốt trọn thân nến đỏ liền trước.", {"body_ratio_prev": float(s5["abs_body"][p1] / max(s5["abs_body"][p2], EPS))},
        )
    elif s5["body"][p2] > 0 and s5["body"][p1] < 0 and s5["o"][p1] >= s5["c"][p2] - 0.05 * atr5 and s5["c"][p1] <= s5["o"][p2] and s5["abs_body"][p1] >= s5["abs_body"][p2] >= 0.2 * atr5:
        _append_pattern(
            patterns, "A2_ENGULF_RAW_5m_e1.00", "Bearish Engulfing (5m)", "Nến Nhấn Chìm Giảm (5m)",
            "RETAIL_CANDLE", "DOWN", "5m", 0.40, "Đồn thổi đảo chiều chắc ăn",
            "Kiểm chứng Train/Val: Engulfing 5m thô chỉ đạt ~49.2%–51.0% WR (EV âm sau phí).",
            "Nến 5m đóng cửa vừa nuốt trọn thân nến xanh liền trước.", {"body_ratio_prev": float(s5["abs_body"][p1] / max(s5["abs_body"][p2], EPS))},
        )

    if s1["body"][i2] < 0 and s1["body"][i1] > 0 and s1["o"][i1] <= s1["c"][i2] + 0.05 * atr1 and s1["c"][i1] >= s1["o"][i2] and s1["abs_body"][i1] >= s1["abs_body"][i2] >= 0.2 * atr1:
        _append_pattern(
            patterns, "A2_ENGULF_RAW_1m_e1.00", "Bullish Engulfing (1m)", "Nến Nhấn Chìm Tăng (1m)",
            "RETAIL_CANDLE", "UP", "1m", 0.40, "Đồn thổi 80–90%",
            "Kiểm chứng Train/Val: Engulfing 1m thô đạt ~48.7%–52.2% WR (chưa thắng phí).",
            "Nến 1m cuối phiên nuốt trọn thân nến giảm trước đó.", {"body_ratio_prev": float(s1["abs_body"][i1] / max(s1["abs_body"][i2], EPS))},
        )
    elif s1["body"][i2] > 0 and s1["body"][i1] < 0 and s1["o"][i1] >= s1["c"][i2] - 0.05 * atr1 and s1["c"][i1] <= s1["o"][i2] and s1["abs_body"][i1] >= s1["abs_body"][i2] >= 0.2 * atr1:
        _append_pattern(
            patterns, "A2_ENGULF_RAW_1m_e1.00", "Bearish Engulfing (1m)", "Nến Nhấn Chìm Giảm (1m)",
            "RETAIL_CANDLE", "DOWN", "1m", 0.40, "Đồn thổi 80–90%",
            "Kiểm chứng Train/Val: Engulfing 1m thô đạt ~48.7%–52.2% WR (chưa thắng phí).",
            "Nến 1m cuối phiên nuốt trọn thân nến tăng trước đó.", {"body_ratio_prev": float(s1["abs_body"][i1] / max(s1["abs_body"][i2], EPS))},
        )

    # A3: Morning / Evening Star (5m)
    if s5["body"][p3] < 0 and s5["abs_body"][p3] >= 0.55 * s5["rng"][p3] and s5["rng"][p3] >= 0.8 * atr5 and s5["abs_body"][p2] <= 0.30 * s5["rng"][p3] and s5["body"][p1] > 0 and s5["c"][p1] >= s5["o"][p3] - 0.5 * s5["abs_body"][p3]:
        _append_pattern(
            patterns, "A3_STAR_RAW_5m", "Morning Star (5m)", "Sao Mai Đảo Chiều Tăng (5m)",
            "RETAIL_CANDLE", "UP", "5m", 0.35, "Đồn thổi đảo chiều 3 nến chắc ăn",
            "Kiểm chứng Train/Val: Morning/Evening Star 5m thô đạt ~44.7%–51.8% WR.",
            "Cụm 3 nến 5m: Giảm mạnh -> Doji/nhỏ -> Xanh hồi >50% thân nến đầu.", {},
        )
    elif s5["body"][p3] > 0 and s5["abs_body"][p3] >= 0.55 * s5["rng"][p3] and s5["rng"][p3] >= 0.8 * atr5 and s5["abs_body"][p2] <= 0.30 * s5["rng"][p3] and s5["body"][p1] < 0 and s5["c"][p1] <= s5["o"][p3] + 0.5 * s5["abs_body"][p3]:
        _append_pattern(
            patterns, "A3_STAR_RAW_5m", "Evening Star (5m)", "Sao Hôm Đảo Chiều Giảm (5m)",
            "RETAIL_CANDLE", "DOWN", "5m", 0.35, "Đồn thổi đảo chiều 3 nến chắc ăn",
            "Kiểm chứng Train/Val: Morning/Evening Star 5m thô đạt ~44.7%–51.8% WR.",
            "Cụm 3 nến 5m: Tăng mạnh -> Doji/nhỏ -> Đỏ xả >50% thân nến đầu.", {},
        )

    # A5: Three White Soldiers / Black Crows (1m)
    tws1 = (
        s1["body"][i3] > 0 and s1["body"][i2] > 0 and s1["body"][i1] > 0
        and s1["abs_body"][i3] >= 0.55 * s1["rng"][i3] and s1["abs_body"][i2] >= 0.55 * s1["rng"][i2] and s1["abs_body"][i1] >= 0.55 * s1["rng"][i1]
        and s1["c"][i1] > s1["c"][i2] > s1["c"][i3] and s1["uw"][i1] <= 0.25 * s1["rng"][i1]
    )
    tbc1 = (
        s1["body"][i3] < 0 and s1["body"][i2] < 0 and s1["body"][i1] < 0
        and s1["abs_body"][i3] >= 0.55 * s1["rng"][i3] and s1["abs_body"][i2] >= 0.55 * s1["rng"][i2] and s1["abs_body"][i1] >= 0.55 * s1["rng"][i1]
        and s1["c"][i1] < s1["c"][i2] < s1["c"][i3] and s1["lw"][i1] <= 0.25 * s1["rng"][i1]
    )
    if tws1:
        _append_pattern(
            patterns, "A5_3SOLDIERS_FADE_1m", "Three White Soldiers (1m)", "Ba Chàng Lính Trắng (1m — Cảnh báo kiệt sức)",
            "RETAIL_CANDLE", "DOWN", "1m", 0.45, "Retail đánh theo đà, ngược lại dễ hụt hơi",
            "Kiểm chứng Train/Val: Đánh tiếp diễn 3WS 1m chỉ đạt ~47.1%–48.4% WR; đánh ngược lại nhỉnh hơn (~51.6%–52.9%) nhưng cần thêm Z_VWAP.",
            "3 nến xanh 1m liên tiếp thân đặc đang có dấu hiệu chạy quá đà ngắn hạn.", {},
        )
    elif tbc1:
        _append_pattern(
            patterns, "A5_3SOLDIERS_FADE_1m", "Three Black Crows (1m)", "Ba Con Quạ Đen (1m — Cảnh báo kiệt sức)",
            "RETAIL_CANDLE", "UP", "1m", 0.45, "Retail đánh theo đà, ngược lại dễ bật hồi",
            "Kiểm chứng Train/Val: Đánh tiếp diễn 3BC 1m chỉ đạt ~47.1%–48.4% WR; đánh ngược lại nhỉnh hơn (~51.6%–52.9%).",
            "3 nến đỏ 1m liên tiếp thân đặc cuối phiên.", {},
        )

    # A6: Marubozu (5m)
    if s5["abs_body"][p1] >= 0.85 * s5["rng"][p1] and s5["rng"][p1] >= 1.5 * atr5:
        b5_zw = _f(b5_z_vwap12, p1, 0.0)
        if s5["rng"][p1] >= 2.0 * atr5 and abs(b5_zw) >= 2.0:
            fade_dir: Literal["UP", "DOWN"] = "DOWN" if s5["body"][p1] > 0 else "UP"
            _append_pattern(
                patterns, "A6_MARUBOZU_BLOWOFF_FADE_5m", "Marubozu Blow-off Fade (5m)", "Nến Marubozu Chạy Nước Rút (5m — Đánh Hồi)",
                "RETAIL_CANDLE", fade_dir, "5m", 0.62, "Nến thân đặc cực đại >=2*ATR5 + |Z_VWAP|>=2",
                "Thực nghiệm Train/Val: Marubozu cực đại quá giãn Z_VWAP cho tỷ lệ hồi ~56.8%–57.5%.",
                f"Nến 5m thân đặc {s5['rng'][p1]/atr5:.1f}x ATR5 tại Z_VWAP5={b5_zw:+.2f} dễ tạo nhịp chốt lời đầu phiên mới.",
                {"rng_atr5": float(s5["rng"][p1] / atr5), "z_vwap5": b5_zw},
            )
        else:
            cont_dir: Literal["UP", "DOWN"] = "UP" if s5["body"][p1] > 0 else "DOWN"
            _append_pattern(
                patterns, "A6_MARUBOZU_CONT_5m_k1.5", "Marubozu Continuation (5m)", "Nến Marubozu Thân Đặc (5m)",
                "RETAIL_CANDLE", cont_dir, "5m", 0.35, "Đồn thổi tiếp diễn mạnh",
                "Kiểm chứng Train/Val: Theo đà Marubozu 5m chỉ đạt ~42.1%–50.3% WR (dễ bị bull/bear trap đầu phiên).",
                f"Nến 5m thân đặc không râu (biên độ {s5['rng'][p1]/atr5:.1f}x ATR5).", {"rng_atr5": float(s5["rng"][p1] / atr5)},
            )

    # A7: Inside Bar Breakout / Fakeout (5m)
    if s5["h"][p2] <= s5["h"][p3] and s5["l"][p2] >= s5["l"][p3]:
        if s5["c"][p1] > s5["h"][p3]:
            _append_pattern(
                patterns, "A7_INSIDE_BREAKOUT_5m", "Inside Bar Breakout UP (5m)", "Phá Vỡ Inside Bar Lên (5m)",
                "RETAIL_CANDLE", "UP", "5m", 0.35, "Phá vỡ nén giá",
                "Kiểm chứng Train/Val: Inside Bar Breakout 5m đạt ~48.1%–49.6% WR (nhiễu cao).",
                "Nến 5m vừa đóng phá vượt đỉnh nến mẹ trước Inside Bar.", {},
            )
        elif s5["c"][p1] < s5["l"][p3]:
            _append_pattern(
                patterns, "A7_INSIDE_BREAKOUT_5m", "Inside Bar Breakout DOWN (5m)", "Phá Vỡ Inside Bar Xuống (5m)",
                "RETAIL_CANDLE", "DOWN", "5m", 0.35, "Phá vỡ nén giá",
                "Kiểm chứng Train/Val: Inside Bar Breakout 5m đạt ~48.1%–49.6% WR (nhiễu cao).",
                "Nến 5m vừa đóng phá thủng đáy nến mẹ trước Inside Bar.", {},
            )
        elif s5["l"][p1] < s5["l"][p3] and s5["c"][p1] > s5["l"][p3]:
            _append_pattern(
                patterns, "A7_INSIDE_FAKEOUT_5m", "Inside Bar Fakeout UP (5m)", "Bẫy Quét Đáy Inside Bar (5m)",
                "RETAIL_CANDLE", "UP", "5m", 0.40, "Bẫy thanh khoản",
                "Kiểm chứng Train/Val: Fakeout 5m đạt ~47.2%–51.4% WR.",
                "Giá quét thủng đáy nến mẹ rồi rút chân đóng cửa bên trong.", {},
            )
        elif s5["h"][p1] > s5["h"][p3] and s5["c"][p1] < s5["h"][p3]:
            _append_pattern(
                patterns, "A7_INSIDE_FAKEOUT_5m", "Inside Bar Fakeout DOWN (5m)", "Bẫy Quét Đỉnh Inside Bar (5m)",
                "RETAIL_CANDLE", "DOWN", "5m", 0.40, "Bẫy thanh khoản",
                "Kiểm chứng Train/Val: Fakeout 5m đạt ~47.2%–51.4% WR.",
                "Giá quét vượt đỉnh nến mẹ rồi rút đầu đóng cửa bên trong.", {},
            )

    # A8: Double Top / Double Bottom (1m)
    dt_dir = _compute_double_top_bottom_at_end(s1, atr1)
    if dt_dir != 0:
        _append_pattern(
            patterns, "A8_DOUBLE_TOP_BOT_1m", f"Double {'Bottom' if dt_dir == 1 else 'Top'} (1m)",
            f"Mô Hình Hai {'Đáy' if dt_dir == 1 else 'Đỉnh'} (1m)",
            "RETAIL_CANDLE", "UP" if dt_dir == 1 else "DOWN", "1m", 0.40, "Đồn thổi 2 đỉnh/2 đáy",
            "Kiểm chứng Train/Val: Mô hình 2 đỉnh/2 đáy 1m chỉ đạt ~50.3%–53.1% WR.",
            "Hai nhịp test đỉnh/đáy trong 20 phút gần nhất cách nhau <=0.3*ATR.", {},
        )

    # A9: Exhaustion Gap / Shock (1m)
    gap_atr = (float(s1["o"][i1]) - float(s1["c"][i2])) / atr1
    sd20_r = max(_f(sd20_ret, i1, 0.0005), EPS)
    shock_z = abs(float(s1["ret1"][i1])) / sd20_r
    a9_bull = ((gap_atr <= -0.30) or (s1["ret1"][i1] < 0 and shock_z >= 3.0)) and lw1 >= 0.35 * rng1
    a9_bear = ((gap_atr >= 0.30) or (s1["ret1"][i1] > 0 and shock_z >= 3.0)) and uw1 >= 0.35 * rng1
    if a9_bull or a9_bear:
        sh_dir: Literal["UP", "DOWN"] = "UP" if a9_bull else "DOWN"
        _append_pattern(
            patterns, "A9_EXHAUSTION_GAP_SHOCK_1m", "Exhaustion Gap / Shock + Rejection Wick (1m)",
            "Cú Sốc Kiệt Sức 3-Sigma / Gap + Rút Chân (1m)",
            "RETAIL_CANDLE", sh_dir, "1m", 0.55, "Nến giật bất thường cuối phiên",
            "Biến động 1m vượt 3 độ lệch chuẩn hoặc gap >=0.3 ATR kèm râu từ chối >=35% biên độ.",
            f"Cú giật 1m đạt {shock_z:.1f} sigma (gap={gap_atr:+.2f} ATR) kèm râu từ chối mạnh.",
            {"shock_sigma": shock_z, "gap_atr": gap_atr},
        )

    # ------------------------------------------------------------------
    # 2. FAMILY B — Counter-Trend Exhaustion ("Nến chạy ngược xu thế")
    # ------------------------------------------------------------------
    # B1: 5m Streak Fade K>=3 & 1.5*ATR5
    if abs(st5) >= 3 and abs(float(s5["c"][p1]) - float(s5["c"][p1 - 3])) >= 1.5 * atr5:
        b1_dir: Literal["UP", "DOWN"] = "UP" if st5 <= -3 else "DOWN"
        _append_pattern(
            patterns, "B1_STREAK_5m_K3_ATR1.5", f"5m Streak K={abs(st5)} Exhaustion Fade",
            f"Chuỗi {abs(st5)} Nến 5m Cùng Màu Kiệt Sức (>=1.5 ATR5)",
            "COUNTER_TREND", b1_dir, "5m", 0.65, "Nến chạy ngược xu thế dài hạn 5m",
            "Thực nghiệm Train/Val: Chuỗi >=3 nến 5m giãn >=1.5 ATR5 cho tỷ lệ đảo chiều 53.8%–56.2%.",
            f"Đã có {abs(st5)} nến 5m liên tiếp cùng chiều với biên độ vượt 1.5x ATR5 -> rủi ro nhịp hồi kỹ thuật.",
            {"streak_5m": float(st5)},
        )

    # B2: RSI(2) + BB(2.5) Close-Back-Inside
    rsi2_prev = min(_f(rsi2, i2, 50.0), _f(rsi2, i3, 50.0)) if s1["sgn"][i1] > 0 else max(_f(rsi2, i2, 50.0), _f(rsi2, i3, 50.0))
    if ((_f(pct_b25, i2, 0.5) < 0.0) or (_f(pct_b25, i3, 0.5) < 0.0)) and rsi2_prev <= 15.0 and pctb1_25 > 0.0 and s1["sgn"][i1] > 0:
        _append_pattern(
            patterns, "B2_RSI2_BB2.5_r15_1m", "Connors RSI(2) + BB(2.5) Close-Inside UP",
            "Đảo Chiều Connors RSI(2) + Đóng Cửa Vào Dải BB(2.5) Tăng",
            "COUNTER_TREND", "UP", "1m", 0.65, "Connors Mean Reversion",
            "Thực nghiệm: Sau khi thủng dải BB(20, 2.5σ) với RSI(2)<=15, nến xanh đóng vào trong BB báo hiệu hồi phục.",
            f"RSI(2) chạm đáy {rsi2_prev:.1f}, nến 1m vừa đóng xanh quay lại vào trong BB(2.5).",
            {"rsi2_prev": rsi2_prev, "pct_b25": pctb1_25},
        )
    elif ((_f(pct_b25, i2, 0.5) > 1.0) or (_f(pct_b25, i3, 0.5) > 1.0)) and rsi2_prev >= 85.0 and pctb1_25 < 1.0 and s1["sgn"][i1] < 0:
        _append_pattern(
            patterns, "B2_RSI2_BB2.5_r15_1m", "Connors RSI(2) + BB(2.5) Close-Inside DOWN",
            "Đảo Chiều Connors RSI(2) + Đóng Cửa Vào Dải BB(2.5) Giảm",
            "COUNTER_TREND", "DOWN", "1m", 0.65, "Connors Mean Reversion",
            "Thực nghiệm: Sau khi vượt dải trên BB(20, 2.5σ) với RSI(2)>=85, nến đỏ đóng vào trong BB báo hiệu điều chỉnh.",
            f"RSI(2) chạm đỉnh {rsi2_prev:.1f}, nến 1m vừa đóng đỏ quay lại vào trong BB(2.5).",
            {"rsi2_prev": rsi2_prev, "pct_b25": pctb1_25},
        )

    # B3: VWAP-240 Z-Score + EMA20/ATR Stretch (+ Reversal Bar/Wick)
    b3_rev_up = zw240 <= -2.0 and ema_stretch <= -2.0 and (s1["sgn"][i1] > 0 or lw1 > 1.5 * abs1)
    b3_rev_dn = zw240 >= 2.0 and ema_stretch >= 2.0 and (s1["sgn"][i1] < 0 or uw1 > 1.5 * abs1)
    b3_raw_up = zw240 <= -2.0 and ema_stretch <= -2.0
    b3_raw_dn = zw240 >= 2.0 and ema_stretch >= 2.0
    if b3_rev_up or b3_rev_dn:
        d_b3: Literal["UP", "DOWN"] = "UP" if b3_rev_up else "DOWN"
        _append_pattern(
            patterns, "B3_VWAP240_Z2.0_S2.0_REV", f"VWAP-240 + ATR Stretch + Reversal Bar ({d_b3})",
            f"Quá Giãn VWAP(240) & EMA20 + Nến Xác Nhận Đảo Chiều ({d_b3})",
            "COUNTER_TREND", d_b3, "1m", 0.85, "Nến chạy ngược xu thế mạnh nhất @5:00",
            "Thực nghiệm Train/Val: Đạt 58.1% (Train, N=253) và 59.1% (Val, N=115; Index 60.0%), Net EV dương ở giá $0.51–$0.53.",
            f"Giá lệch cực đại Z_VWAP240={zw240:+.2f}, cách EMA20 {ema_stretch:+.2f} ATR và đã xuất hiện nến/râu đảo chiều.",
            {"z_vwap240": zw240, "ema_stretch_atr": ema_stretch},
        )
    elif b3_raw_up or b3_raw_dn:
        d_b3r: Literal["UP", "DOWN"] = "UP" if b3_raw_up else "DOWN"
        _append_pattern(
            patterns, "B3_VWAP240_Z2.0_S2.0_RAW", f"VWAP-240 + ATR Stretch ({d_b3r})",
            f"Quá Giãn VWAP(240) >=2.0σ & EMA20 >=2.0 ATR ({d_b3r})",
            "COUNTER_TREND", d_b3r, "1m", 0.72, "Căng giãn thống kê @5:00",
            "Thực nghiệm Train/Val: Đạt 56.3% (Train, N=707) và 57.8% (Val, N=308), Net EV dương ở $0.51–$0.52.",
            f"Giá lệch Z_VWAP240={zw240:+.2f} và cách EMA20 {ema_stretch:+.2f} ATR -> vùng hồi quy trung bình.",
            {"z_vwap240": zw240, "ema_stretch_atr": ema_stretch},
        )

    if abs(zw60) >= 2.5 and abs(ema_stretch) >= 2.5:
        d_b3_60: Literal["UP", "DOWN"] = "UP" if zw60 <= -2.5 else "DOWN"
        _append_pattern(
            patterns, "B3_VWAP60_Z2.5_S2.5_RAW", f"VWAP-60 Extreme Stretch ({d_b3_60})",
            f"Quá Giãn Ngắn Hạn VWAP(60) >=2.5σ ({d_b3_60})",
            "COUNTER_TREND", d_b3_60, "1m", 0.72, "Căng giãn 1 giờ @5:00",
            "Thực nghiệm Train/Val: Đạt 57.7% (Train, N=617) và 57.9% (Val, N=242).",
            f"Z_VWAP60={zw60:+.2f} và độ lệch EMA20={ema_stretch:+.2f} ATR đạt mức cực đoan.",
            {"z_vwap60": zw60, "ema_stretch_atr": ema_stretch},
        )

    # B4 & B5: Volume Climax / Absorption
    prior10 = float(s1["c"][i2]) - float(s1["c"][-11])
    if prior10 < -2.0 * atr1 and rvol1 >= 2.0 and (lw1 / rng1) >= 0.55:
        _append_pattern(
            patterns, "B4_CLIMAX_L10_t2.0_v2.0_w55", "Selling Climax + Rejection Wick (UP)",
            "Cao Trào Bán Tháo + Rút Chân Hấp Thụ (UP)",
            "COUNTER_TREND", "UP", "1m", 0.65, "Volume Climax + Wick",
            f"RVOL={rvol1:.1f}x sau nhịp giảm >2 ATR kèm râu dưới {lw1/rng1*100:.0f}% biên độ.",
            f"Khối lượng đột biến {rvol1:.1f}x kèm râu dưới dài hấp thụ lực bán.", {"rvol": rvol1, "lw_pct": lw1 / rng1},
        )
    elif prior10 > 2.0 * atr1 and rvol1 >= 2.0 and (uw1 / rng1) >= 0.55:
        _append_pattern(
            patterns, "B4_CLIMAX_L10_t2.0_v2.0_w55", "Buying Climax + Rejection Wick (DOWN)",
            "Cao Trào Mua Đuổi + Rút Đầu Xả Hàng (DOWN)",
            "COUNTER_TREND", "DOWN", "1m", 0.65, "Volume Climax + Wick",
            f"RVOL={rvol1:.1f}x sau nhịp tăng >2 ATR kèm râu trên {uw1/rng1*100:.0f}% biên độ.",
            f"Khối lượng đột biến {rvol1:.1f}x kèm râu trên dài từ chối giá cao.", {"rvol": rvol1, "uw_pct": uw1 / rng1},
        )

    small_body = abs1 <= 0.25 * atr1 or abs1 <= 0.25 * rng1
    tbr1 = float(s1["tbr"][i1])
    prior5_diff = float(s1["c"][i2]) - float(s1["c"][-6])
    prior_dn_b5 = prior5_diff < -0.5 * atr1
    prior_up_b5 = prior5_diff > 0.5 * atr1
    abs_score = 0.0
    if rvol1 >= 2.0 and small_body and ((tbr1 <= 0.35 and prior_dn_b5) or (tbr1 >= 0.65 and prior_up_b5)):
        abs_dir: Literal["UP", "DOWN"] = "UP" if (tbr1 <= 0.35 and prior_dn_b5) else "DOWN"
        abs_score = min(1.0, (rvol1 / 3.0) * (1.0 - abs1 / max(rng1, EPS)))
        _append_pattern(
            patterns, "B5_ABSORB_1m_v2.0_t35", f"Passive Absorption ({abs_dir})",
            f"Hấp Thụ Lệnh Chờ Bất Thường ({abs_dir})",
            "ORDERFLOW", abs_dir, "1m", 0.60, "Taker áp đảo nhưng thân nến bị kìm",
            "Lực taker bán/mua mạnh nhưng giá không đẩy xa được -> dấu hiệu tường lệnh limit đỡ giá.",
            f"RVOL={rvol1:.1f}x, TakerBuy={tbr1*100:.0f}% nhưng thân nến chỉ {abs1/rng1*100:.0f}% biên độ.",
            {"rvol": rvol1, "tbr": tbr1, "absorption_score": abs_score},
        )

    # ------------------------------------------------------------------
    # 3. FAMILY C — Orderflow & Microstructure (@5:00)
    # ------------------------------------------------------------------
    # C1: Taker Flow Overshoot Fade 3m (arXiv:2608.21888)
    tbr3 = float(np.sum(s1["tb"][-3:]) / max(float(np.sum(s1["v"][-3:])), EPS))
    disp3 = (float(s1["c"][i1]) - float(s1["c"][-4])) / atr1
    z_vd3_arr = _roll_sum_z_prev(s1["vd"], 3, 60)
    zvd3_v = _f(z_vd3_arr, i1, 0.0)
    if tbr3 > 0.62 and zvd3_v > 1.8 and disp3 > 1.2:
        _append_pattern(
            patterns, "C1_TAKER_OVERSHOOT_FADE_m3", "Taker Flow Overshoot Fade 3m (DOWN)",
            "Fading Lực Mua Taker Quá Đà 3m (DOWN)",
            "ORDERFLOW", "DOWN", "1m", 0.78, "arXiv:2608.21888 Mean Reversion",
            "Thực nghiệm Train/Val: Đạt 58.7% (Train, N=605) và 56.9% (Val, N=197; Index 57.4%).",
            f"3 phút cuối Taker Buy={tbr3*100:.1f}% (Z_VD3={zvd3_v:+.2f}), giá vọt +{disp3:.1f} ATR -> dễ hồi trả cung.",
            {"tbr_3m": tbr3, "z_vd3": zvd3_v, "disp3_atr": disp3},
        )
    elif tbr3 < 0.38 and zvd3_v < -1.8 and disp3 < -1.2:
        _append_pattern(
            patterns, "C1_TAKER_OVERSHOOT_FADE_m3", "Taker Flow Overshoot Fade 3m (UP)",
            "Fading Lực Bán Taker Quá Đà 3m (UP)",
            "ORDERFLOW", "UP", "1m", 0.78, "arXiv:2608.21888 Mean Reversion",
            "Thực nghiệm Train/Val: Đạt 58.7% (Train, N=605) và 56.9% (Val, N=197; Index 57.4%).",
            f"3 phút cuối Taker Buy={tbr3*100:.1f}% (Z_VD3={zvd3_v:+.2f}), giá tụt {disp3:.1f} ATR -> dễ hồi phục.",
            {"tbr_3m": tbr3, "z_vd3": zvd3_v, "disp3_atr": disp3},
        )

    # C2: Spot vs Perp CVD Divergence 5m
    disp5 = (float(s1["c"][i1]) - float(s1["c"][-6])) / atr1
    if has_fut and disp5 > 1.0 and zfvd5_v >= 1.5 and (zvd5_v <= 0.0 or (zfvd5_v - zvd5_v) >= 1.5):
        _append_pattern(
            patterns, "C2_CVD_DIV_PERP_FADE_w5", "Perp FOMO vs Spot CVD Divergence (DOWN)",
            "Phân Kỳ CVD: Futures FOMO Nhưng Spot Không Xác Nhận (DOWN)",
            "ORDERFLOW", "DOWN", "MULTI", 0.68, "Perp-driven FOMO divergence",
            "Thực nghiệm Train/Val: Đạt 53.5% (Train, N=594) và 57.4% (Val, N=284).",
            f"Futures CVD Z={zfvd5_v:+.2f} kéo giá tăng nhưng Spot CVD Z={zvd5_v:+.2f} yếu/âm.",
            {"z_fvd5": zfvd5_v, "z_vd5": zvd5_v},
        )
    elif has_fut and disp5 < -1.0 and zfvd5_v <= -1.5 and (zvd5_v >= 0.0 or (zvd5_v - zfvd5_v) >= 1.5):
        _append_pattern(
            patterns, "C2_CVD_DIV_PERP_FADE_w5", "Perp Panic vs Spot CVD Divergence (UP)",
            "Phân Kỳ CVD: Futures Bán Tháo Nhưng Spot Đỡ Giá (UP)",
            "ORDERFLOW", "UP", "MULTI", 0.68, "Perp panic vs Spot support",
            "Thực nghiệm Train/Val: Đạt 53.5% (Train, N=594) và 57.4% (Val, N=284).",
            f"Futures CVD Z={zfvd5_v:+.2f} xả mạnh nhưng Spot CVD Z={zvd5_v:+.2f} không xác nhận bán.",
            {"z_fvd5": zfvd5_v, "z_vd5": zvd5_v},
        )

    # C3: Futures-Spot Basis 60m Lead-Lag Follow (empirical finding: follow > fade)
    if has_fut and abs(zbs60_v) >= 2.0:
        c3_dir: Literal["UP", "DOWN"] = "UP" if zbs60_v >= 2.0 else "DOWN"
        _append_pattern(
            patterns, "C3_BASIS_FOLLOW_60", f"Perp-Spot Basis Lead-Lag Follow ({c3_dir})",
            f"Dẫn Sóng Basis Futures-Spot |Z|>=2.0 ({c3_dir})",
            "ORDERFLOW", c3_dir, "MULTI", 0.65, "Alexander & Heck (2020) Price Discovery",
            "Thực nghiệm Train/Val: Đánh theo hướng Basis Futures giãn mạnh đạt 57.2% (Train, N=659) & 54.4% (Val, N=366); đánh ngược Basis chỉ đạt ~45–47%.",
            f"Basis Futures-Spot lệch chuẩn Z_BS60={zbs60_v:+.2f}, báo hiệu dòng tiền Futures đang dẫn hướng.",
            {"z_bs60": zbs60_v},
        )

    # C4: Cross-Exchange Index-Spot Lead >= 5.0 bps
    if has_idx and abs(ig_v) >= 5.0:
        c4_dir: Literal["UP", "DOWN"] = "UP" if ig_v >= 5.0 else "DOWN"
        _append_pattern(
            patterns, "C4_INDEX_SPOT_LEAD_5.0bps", f"Cross-Exchange Index Lead ({c4_dir})",
            f"Chênh Lệch Chỉ Số Index-Spot >={abs(ig_v):.1f} bps ({c4_dir})",
            "ORDERFLOW", c4_dir, "MULTI", 0.62, "Cross-Venue Catch-Up",
            "Thực nghiệm Train/Val: Đạt 56.3% (Train, N=96) và 56.2% (Val, N=242).",
            f"Chỉ số đa sàn đang {'cao hơn' if ig_v > 0 else 'thấp hơn'} Binance Spot {abs(ig_v):.1f} bps.",
            {"ig_bps": ig_v},
        )

    # ------------------------------------------------------------------
    # 4. FAMILY D — Composite Rules & D4 Logistic @5:00
    # ------------------------------------------------------------------
    regime_ok = (atr1 / atr100_v) < 2.0
    anti_trap_up = not (frvol1 > 3.0 and zvd1_v < -2.0 and zfvd1_v < -2.0 and abs1 > 0.85 * rng1)
    anti_trap_dn = not (frvol1 > 3.0 and zvd1_v > 2.0 and zfvd1_v > 2.0 and abs1 > 0.85 * rng1)

    d1_up = (
        (st1 <= -3 or zw60 <= -1.8)
        and (lw1 >= 2.0 * max(abs1, 0.05 * rng1) or (rvol1 >= 1.8 and abs1 <= 0.30 * atr1 and tbr1 <= 0.38))
        and (zvd1_v <= -1.5 or (zfvd5_v <= -1.2 and zvd5_v >= -0.2))
        and regime_ok and anti_trap_up
    )
    d1_dn = (
        (st1 >= 3 or zw60 >= 1.8)
        and (uw1 >= 2.0 * max(abs1, 0.05 * rng1) or (rvol1 >= 1.8 and abs1 <= 0.30 * atr1 and tbr1 >= 0.62))
        and (zvd1_v >= 1.5 or (zfvd5_v >= 1.2 and zvd5_v <= 0.2))
        and regime_ok and anti_trap_dn
    )
    if d1_up or d1_dn:
        d1_dir: Literal["UP", "DOWN"] = "UP" if d1_up else "DOWN"
        _append_pattern(
            patterns, "D1_EXHAUSTION_ABSORB_COMP", f"Composite D1 Exhaustion + Absorption ({d1_dir})",
            f"Tổ Hợp D1: Kiệt Sức + Hấp Thụ + Phân Kỳ Dòng Tiền ({d1_dir})",
            "COMPOSITE", d1_dir, "MULTI", 0.84, "Đa nhân tố @5:00",
            "Thực nghiệm Train/Val: Đạt 57.8% (Train, N=64) và 58.1% (Val, N=43).",
            f"Hội tụ đồng thời quá giãn/chuỗi nến + râu hấp thụ + phân kỳ taker ở chế độ biến động ổn định.",
            {"z_vwap60": zw60, "rvol": rvol1, "z_vd1": zvd1_v},
        )

    d3c_up = zw60 <= -1.5 and zfvd5_v <= -1.0 and zvd5_v >= -0.3 and _f(rsi2, i1, 50.0) <= 20.0 and anti_trap_up
    d3c_dn = zw60 >= 1.5 and zfvd5_v >= 1.0 and zvd5_v <= 0.3 and _f(rsi2, i1, 50.0) >= 80.0 and anti_trap_dn
    if d3c_up or d3c_dn:
        d3_dir: Literal["UP", "DOWN"] = "UP" if d3c_up else "DOWN"
        _append_pattern(
            patterns, "D3_VWAP_CVD_DIV_RSI2", f"Composite D3 VWAP + CVD Div + RSI(2) ({d3_dir})",
            f"Tổ Hợp D3: Quá Giãn VWAP + Phân Kỳ CVD + RSI(2) ({d3_dir})",
            "COMPOSITE", d3_dir, "MULTI", 0.76, "Đa nhân tố @5:00",
            "Thực nghiệm Train/Val: Đạt 58.8% (Train, N=131) và 56.1% (Val, N=98; Index 57.1%).",
            f"Z_VWAP60={zw60:+.2f}, RSI(2)={_f(rsi2, i1):.1f}, Perp CVD lệch Spot.",
            {"z_vwap60": zw60, "rsi2": _f(rsi2, i1), "cvd_div_5m": cvd_div_5m_v},
        )

    d4_conf = max(d4_p_up, 1.0 - d4_p_up)
    d4_dir: Literal["UP", "DOWN"] = "UP" if d4_p_up >= 0.50 else "DOWN"
    if d4_conf >= 0.56:
        sub_tier_note = (
            " | Lớp con >=58% (D4_LOGIT_CONF_58) đang hoạt động để chẩn đoán bổ trợ."
            if d4_conf >= 0.58
            else " | Lát cắt [56%–58%) đạt Holdout A 56.69% & Poly +3s 56.89%."
        )
        _append_pattern(
            patterns, "D4_LOGIT_CONF_56", f"D4 Logistic Composite ({d4_dir} {d4_conf*100:.1f}%)",
            f"Mô Hình Tổng Hợp D4 Logistic >=56% (@5:00 -> {d4_dir} {d4_conf*100:.1f}%)",
            "COMPOSITE", d4_dir, "MULTI", min(0.95, 0.65 + (d4_conf - 0.56) * 5.0),
            "Train-fitted L2 Logistic (C=0.02)",
            f"Kiểm chứng Holdout M2 (gộp >=56%): Holdout A Spot 57.85% [55.4%, 60.3%] (N=1,528, EV +3.60¢), Holdout B 69.57% (16/23), Poly +3s 55.6% (N=266, EV +2.19¢){sub_tier_note}",
            f"Xác suất @5:00 P(UP)={d4_p_up*100:.1f}% tổng hợp từ Z_BS60={zbs60_v:+.2f}, Z_VWAP60={zw60:+.2f}, Z_VWAP240={zw240:+.2f}, râu/CLV 5m.",
            {"d4_p_up": d4_p_up, "d4_conf": d4_conf, "z_bs60": zbs60_v, "z_vwap60": zw60},
        )
        if d4_conf >= 0.58:
            _append_pattern(
                patterns, "D4_LOGIT_CONF_58", f"D4 Logistic Sub-Tier >=58% ({d4_dir} {d4_conf*100:.1f}%)",
                f"Phân Tầng Phụ D4 >=58% (Chỉ Chẩn Đoán -> {d4_dir} {d4_conf*100:.1f}%)",
                "COMPOSITE", d4_dir, "MULTI", min(0.95, 0.72 + (d4_conf - 0.58) * 4.0),
                "D4 >= 0.58 sub-tier",
                "Holdout M2: Holdout A Spot 59.61% (N=609), nhưng Poly FirstQuote<=56¢ đạt 43.1% (EV -3.31¢) -> R4 khóa đứng độc lập; tín hiệu hợp lệ đi qua quy tắc gộp D4_LOGIT_CONF_56.",
                f"Lớp con D4_LOGIT_CONF_58 ghi nhận độ tin cậy {d4_conf*100:.1f}% (>=58%), giữ vai trò xác nhận phụ cho D4_LOGIT_CONF_56.",
                {"d4_p_up": d4_p_up, "d4_conf": d4_conf, "z_bs60": zbs60_v, "z_vwap60": zw60},
            )

    # ------------------------------------------------------------------
    # 5. INTRA-ROUND COUNTER-TREND STATE (Causal <= now_ms)
    # ------------------------------------------------------------------
    k1_now_tail = k1_now[-120:]
    s_now = _build_bar_arrays(k1_now_tail)
    raw_atr_now = _f(_wilder_atr(s_now["h"], s_now["l"], s_now["c"], 14), -1, 0.0)
    roll_vol60_now = float(np.sum(s_now["v"][-60:]))
    atr_now = max(raw_atr_now if raw_atr_now > EPS else atr1, EPS)
    rsi2_now = _f(_wilder_rsi(s_now["c"], 2), -1, 50.0)
    mu_now = _rolling_mean_incl(s_now["c"], 20)
    sd_now = _rolling_std_incl(s_now["c"], 20)
    if math.isfinite(mu_now[-1]) and math.isfinite(sd_now[-1]) and float(sd_now[-1]) > EPS:
        pctb_now = float((s_now["c"][-1] - (mu_now[-1] - 2.0 * sd_now[-1])) / (4.0 * sd_now[-1]))
    else:
        pctb_now = 0.5
    _, z_vwap60_now_arr = _rolling_vwap_and_z(s_now["c"], s_now["h"], s_now["l"], s_now["v"], 60)
    zw60_now = _f(z_vwap60_now_arr, -1, 0.0)
    st1_now = int(_compute_streak(s_now["sgn"])[-1])

    live_px = spot_price_v if spot_price_v > 0 else float(s_now["c"][-1])
    strike_px = active_strike_v if active_strike_v > 0 else float(s1["c"][i1])
    disp_strike_atr = (live_px - strike_px) / atr_now

    # Intra-round B3 VWAP+Wick setup (M2 Holdout verified at @3:00 with small-sample caveat)
    lw_now = float(s_now["lw"][-1])
    uw_now = float(s_now["uw"][-1])
    abs_now = float(s_now["abs_body"][-1])
    intra_ct_dir: Literal["UP", "DOWN", "NONE"] = "NONE"
    intra_window_ok = (140.0 <= tau_sec_v <= 210.0) and (raw_atr_now > EPS) and (roll_vol60_now > EPS)
    if intra_window_ok and zw60_now <= -2.0 and disp_strike_atr <= -1.0 and lw_now >= 1.5 * abs_now:
        intra_ct_dir = "UP"
        _append_pattern(
            patterns, "INTRA_B3_VWAP_WICK_tau180", "Intra-Round VWAP+Wick Counter-Trend (UP)",
            "Nến Chạy Ngược Xu Thế Trong Phiên: Quá Giãn VWAP + Rút Chân (UP)",
            "COUNTER_TREND", "UP", "1m", 0.72, "Cheap Reversal Setup",
            "Holdout M2 @3:00: Holdout A 31.25% (20/64, MM EV +13.41¢), Poly +3s <=28¢ 30.0% (3/10, EV +19.89¢ vs hòa vốn 10.1%). Lưu ý: cỡ mẫu Poly nhỏ (N=10), Holdout B 0/1.",
            f"Giá giảm {disp_strike_atr:+.1f} ATR dưới Strike, Z_VWAP60={zw60_now:+.2f} kèm râu dưới rút chân {lw_now/max(abs_now,0.5):.1f}x thân.",
            {"z_vwap60": zw60_now, "disp_atr": disp_strike_atr, "tau_sec": tau_sec_v},
        )
    elif intra_window_ok and zw60_now >= 2.0 and disp_strike_atr >= 1.0 and uw_now >= 1.5 * abs_now:
        intra_ct_dir = "DOWN"
        _append_pattern(
            patterns, "INTRA_B3_VWAP_WICK_tau180", "Intra-Round VWAP+Wick Counter-Trend (DOWN)",
            "Nến Chạy Ngược Xu Thế Trong Phiên: Quá Giãn VWAP + Rút Đầu (DOWN)",
            "COUNTER_TREND", "DOWN", "1m", 0.72, "Cheap Reversal Setup",
            "Holdout M2 @3:00: Holdout A 31.25% (20/64, MM EV +13.41¢), Poly +3s <=28¢ 30.0% (3/10, EV +19.89¢ vs hòa vốn 10.1%). Lưu ý: cỡ mẫu Poly nhỏ (N=10), Holdout B 0/1.",
            f"Giá tăng {disp_strike_atr:+.1f} ATR trên Strike, Z_VWAP60={zw60_now:+.2f} kèm râu trên xả {uw_now/max(abs_now,0.5):.1f}x thân.",
            {"z_vwap60": zw60_now, "disp_atr": disp_strike_atr, "tau_sec": tau_sec_v},
        )

    ct_active = bool(
        intra_ct_dir != "NONE"
        or abs(st1_now) >= 3
        or abs(zw60_now) >= 1.8
        or abs(zw240) >= 1.8
        or rsi2_now <= 10.0
        or rsi2_now >= 90.0
    )
    if intra_ct_dir != "NONE":
        ct_dir: Literal["UP", "DOWN", "NONE"] = intra_ct_dir
    elif st1_now <= -3 or zw60_now <= -1.8 or rsi2_now <= 10.0:
        ct_dir = "UP"
    elif st1_now >= 3 or zw60_now >= 1.8 or rsi2_now >= 90.0:
        ct_dir = "DOWN"
    else:
        ct_dir = "NONE"

    ct_summary = (
        f"KÍCH HOẠT NGƯỢC XU THẾ -> {ct_dir}: Streak 1m={st1_now:+d}, 5m={st5:+d}, RSI(2)={rsi2_now:.1f}, "
        f"BB%B={pctb_now:.2f}, Z_VWAP60={zw60_now:+.2f}, CVD_div={cvd_div_5m_v:+.2f}."
        if ct_active
        else f"Bình thường (chưa có cực trị đảo chiều): Streak 1m={st1_now:+d}, RSI(2)={rsi2_now:.1f}, Z_VWAP60={zw60_now:+.2f}."
    )
    counter_trend_state = CounterTrendState(
        active=ct_active,
        direction=ct_dir,
        streak_1m=st1_now,
        streak_5m=st5,
        rsi2=_clean_float(rsi2_now, 50.0, 2),
        bb_pct_b=_clean_float(pctb_now, 0.5, 4),
        z_vwap=_clean_float(zw60_now, 0.0, 3),
        cvd_divergence=_clean_float(cvd_div_5m_v, 0.0, 3),
        absorption_score=_clean_float(abs_score, 0.0, 3),
        summary_vi=ct_summary,
    )

    # ------------------------------------------------------------------
    # 6. POST-ROUND @5:00 RECOMMENDATION (M2 R4-Verified Rules ONLY)
    # ------------------------------------------------------------------
    # Strict M2 R4 Holdout eligibility: ONLY B3_VWAP240_Z2.0_S2.0_REV and D4_LOGIT_CONF_56
    # can drive @5:00 auto-recommendations. All Family A & remaining 9 generalized rules are
    # kept strictly R4-gated (diagnostic only) and NEVER drive post_round_rec.
    eligible_priority_order = (
        "B3_VWAP240_Z2.0_S2.0_REV",
        "D4_LOGIT_CONF_56",
    )
    by_id = {p.id: p for p in patterns}
    chosen: Optional[DetectedPattern] = None
    for pid in eligible_priority_order:
        if pid in by_id:
            chosen = by_id[pid]
            break

    triggers_vi: list[str] = []
    counter_factors_vi: list[str] = []
    if not regime_ok:
        counter_factors_vi.append(f"Biến động tăng đột biến (ATR14/ATR100={atr1/atr100_v:.2f} >= 2.0).")
    if not anti_trap_up or not anti_trap_dn:
        counter_factors_vi.append("Cảnh báo bẫy Anti-Trap: Volume Futures >3x kèm Marubozu đồng pha CVD.")

    if chosen is not None:
        rec_dir: Literal["UP", "DOWN", "NONE"] = chosen.direction
        stats = R4_ELIGIBLE_RULE_STATS[chosen.id]
        base_conf = float(stats["holdout_wr"])
        if chosen.id == "D4_LOGIT_CONF_56":
            base_conf = max(0.56, d4_conf)
        elif chosen.id == "B3_VWAP240_Z2.0_S2.0_REV" and "D4_LOGIT_CONF_56" in by_id:
            d4_pat = by_id["D4_LOGIT_CONF_56"]
            if d4_pat.direction == rec_dir:
                base_conf = max(0.59, d4_conf)
                triggers_vi.append(
                    f"[HỘI TỤ M2] B3_VWAP240_Z2.0_S2.0_REV + D4_LOGIT_CONF_56 cùng hướng {rec_dir} "
                    f"(Holdout A Spot đồng thuận 62.50% trên 104 phiên)."
                )
        for p in patterns:
            if p.direction == rec_dir:
                tag = "ĐẠT CHUẨN M2" if p.auto_signal_eligible else "Bổ trợ chẩn đoán"
                triggers_vi.append(f"[{p.id} • {tag}] {p.name_vi}: {p.explanation_vi}")
            elif p.direction != rec_dir:
                counter_factors_vi.append(f"Tín hiệu đối nghịch [{p.id}] {p.name_vi} -> {p.direction}.")

        rec_status: Literal["RECOMMEND_UP", "RECOMMEND_DOWN", "WATCH", "WAIT"] = (
            "RECOMMEND_UP" if rec_dir == "UP" else "RECOMMEND_DOWN"
        )
        if rec_dir == "UP":
            action_label_vi = "VÀO TĂNG ĐẦU PHIÊN"
        elif chosen.category == "COUNTER_TREND" or counter_trend_state.active:
            action_label_vi = "VÀO GIẢM ĐẦU PHIÊN (NGƯỢC XU THẾ)"
        else:
            action_label_vi = "VÀO GIẢM ĐẦU PHIÊN (NGƯỢC XU THẾ)" if d4_dir == "DOWN" and zw60 >= 1.5 else "VÀO GIẢM ĐẦU PHIÊN"

        rec_expl = (
            f"@5:00 {action_label_vi} theo [{chosen.id}] ({chosen.name_vi}) — "
            f"Holdout WR {stats['holdout_wr']*100:.2f}% (CI 95% [{stats['holdout_ci_low']*100:.1f}%, {stats['holdout_ci_high']*100:.1f}%], "
            f"EV sau phí {stats['holdout_ev_post_fee']:+.4f}/share @$0.52, N={stats['holdout_sample_n']}; "
            f"Poly +3s {stats['poly_3s_wr']*100:.1f}% N={stats['poly_3s_n']}, EV {stats['poly_3s_ev']:+.4f}). "
            f"Lý do: {chosen.explanation_vi}"
        )
        post_round_rec = PostRoundRecommendation(
            direction=rec_dir,
            confidence=round(base_conf, 4),
            status=rec_status,
            action_label_vi=action_label_vi,
            rule_id=chosen.id,
            rule_name_vi=chosen.name_vi,
            triggers_vi=triggers_vi[:6],
            counter_factors_vi=counter_factors_vi[:5],
            holdout_ev_verified=True,
            r4_gated=False,
            auto_signal_eligible=True,
            holdout_wr=stats["holdout_wr"],
            holdout_ci_low=stats["holdout_ci_low"],
            holdout_ci_high=stats["holdout_ci_high"],
            holdout_ev_post_fee=stats["holdout_ev_post_fee"],
            holdout_sample_n=stats["holdout_sample_n"],
            holdout_caveat_vi=stats["caveat_vi"],
            explanation_vi=rec_expl,
        )
    else:
        gated_patterns = [p for p in patterns if p.r4_gated and p.id != "INTRA_B3_VWAP_WICK_tau180"]
        if gated_patterns:
            counter_factors_vi.append(
                f"Các mẫu hình hiện có bị khóa theo R4 ({', '.join(p.id for p in gated_patterns[:4])}) — "
                "kiểm chứng độc lập Holdout/Polymarket CLOB cho thấy âm hoặc chưa ổn định EV sau phí nên KHÔNG kích hoạt lệnh tự động."
            )
        counter_factors_vi.append(
            f"Z_VWAP240={zw240:+.2f} (cần |Z|>=2.0 & EMA20_stretch>=2.0 ATR kèm nến đảo/rút chân), "
            f"D4_P(UP)={d4_p_up*100:.1f}% (cần >=56% hoặc <=44%)."
        )
        post_round_rec = PostRoundRecommendation(
            direction="NONE",
            confidence=round(d4_conf, 4),
            status="WAIT",
            action_label_vi="ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)",
            rule_id="NONE",
            rule_name_vi="Chưa có mô hình @5:00 đạt chuẩn R4 Holdout",
            triggers_vi=[],
            counter_factors_vi=counter_factors_vi[:5],
            holdout_ev_verified=False,
            r4_gated=True,
            auto_signal_eligible=False,
            holdout_caveat_vi="R4 chặn toàn bộ Family A & 9 mô hình chưa đạt EV dương trên Poly CLOB thực.",
            explanation_vi=(
                f"ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU): Z_VWAP240={zw240:+.2f}, Z_VWAP60={zw60:+.2f}, "
                f"D4_P(UP)={d4_p_up*100:.1f}%. Không có quy tắc chuẩn M2 (B3_VWAP240_Z2.0_S2.0_REV hoặc D4_LOGIT_CONF_56) kích hoạt -> Giữ WAIT."
            ),
        )

    # ------------------------------------------------------------------
    # 7. AI INTERVENTION ADJUSTMENT (Confirmation / Veto Diagnostics)
    # ------------------------------------------------------------------
    bias_dir: Literal["UP", "DOWN", "NONE"] = post_round_rec.direction if post_round_rec.direction != "NONE" else (
        intra_ct_dir if intra_ct_dir != "NONE" else "NONE"
    )
    conf_delta = 0.0
    veto_reason_vi = ""
    confirm_reason_vi = ""

    if intra_ct_dir != "NONE" and post_round_rec.direction == "NONE":
        conf_delta = +0.025
        confirm_reason_vi = (
            f"Kích hoạt kèo ngược xu thế @3:00 (INTRA_B3_VWAP_WICK_tau180 -> {bias_dir})."
        )
    elif feat is not None and feat.is_valid and math.isfinite(feat.z_dist):
        chart_dir: Literal["UP", "DOWN"] = "UP" if feat.z_dist >= 0 else "DOWN"
        if bias_dir != "NONE" and bias_dir != chart_dir and abs(feat.z_dist) < 0.75:
            conf_delta = -0.04
            veto_reason_vi = (
                f"Cảnh báo đảo chiều từ bộ quét nến/dòng tiền ({post_round_rec.rule_id} -> {bias_dir}) "
                f"đang đi ngược hướng chart yếu (z_dist={feat.z_dist:+.2f})."
            )
        elif bias_dir != "NONE" and bias_dir == chart_dir:
            conf_delta = +0.025
            confirm_reason_vi = (
                f"Đồng thuận giữa chart ({chart_dir}) và tín hiệu định lượng ({post_round_rec.rule_id})."
            )
    elif bias_dir != "NONE":
        conf_delta = +0.02
        confirm_reason_vi = f"Tín hiệu định lượng @5:00 đạt chuẩn M2 kích hoạt: {post_round_rec.rule_name_vi} -> {bias_dir}."

    ai_intervention = AIIntervention(
        bias_dir=bias_dir,
        confidence_delta=_clean_float(conf_delta, 0.0, 4),
        veto_reason_vi=veto_reason_vi,
        confirm_reason_vi=confirm_reason_vi,
    )

    eligible_rule_ids = sorted({p.id for p in patterns if p.auto_signal_eligible})

    return PatternScanResult(
        ts_ms=now_ms,
        round_epoch=round_epoch,
        tau_sec=_clean_float(tau_sec_v, 0.0, 2),
        patterns=patterns,
        post_round_rec=post_round_rec,
        counter_trend_state=counter_trend_state,
        ai_intervention=ai_intervention,
        d4_p_up=_clean_float(d4_p_up, 0.5, 4),
        eligible_rule_ids=eligible_rule_ids,
        intra_eligible=intra_ct_dir != "NONE",
        is_valid=True,
    )
