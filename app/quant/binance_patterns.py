from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np

from app.models import FeatureVector, KlineBar, PreOpenSignal
from app.quant.patterns import (
    EPS,
    R4_ELIGIBLE_RULE_STATS,
    CounterTrendState,
    DetectedPattern,
    PatternScanResult,
    PostRoundRecommendation,
    _align_series,
    _build_bar_arrays,
    _causal_closed_1m,
    _compute_streak,
    _d4_predict_from_features,
    _resample_closed_5m,
    _roll_sum_z_prev,
    _rolling_mean_excl,
    _rolling_mean_incl,
    _rolling_std_incl,
    _rolling_vwap_and_z,
    _sigmoid,
    _wilder_atr,
    _wilder_rsi,
    detect_post_round_and_counter_patterns,
)


def _f(arr: np.ndarray, idx: int = -1, default: float = 0.0) -> float:
    if len(arr) == 0:
        return default
    v = float(arr[idx])
    return v if math.isfinite(v) else default

# Empirical Holdout A audit stats (Spot + Index, N=8589 rounds) for diagnostics only.
# R4 dual-venue rule requires ci_lo > break_even_wr AND ev_post_fee > 0 on BOTH Binance Spot & Binance Index (N >= 30).
BINANCE_HOLDOUT_A_AUDIT_STATS: dict[str, dict[str, Any]] = {
    "B3_VWAP240_Z2.0_S2.0_REV": {
        "holdout_wr_spot": 0.5751,
        "holdout_ci_low_spot": 0.5109,
        "holdout_ev_spot": 0.0326,
        "holdout_wr_index": 0.5923,
        "holdout_ci_low_index": 0.5282,
        "holdout_ev_index": 0.0498,
        "holdout_sample_n": 233,
        "dual_venue_r4_eligible": False,
        "caveat_vi": "Holdout A (N=233): Spot/Index EV dương nhưng CI_lo < break-even 54.25% -> giữ R4 khóa chẩn đoán.",
    },
    "D4_LOGIT_CONF_56": {
        "holdout_wr_spot": 0.5785,
        "holdout_ci_low_spot": 0.5536,
        "holdout_ev_spot": 0.0361,
        "holdout_wr_index": 0.5550,
        "holdout_ci_low_index": 0.5299,
        "holdout_ev_index": 0.0125,
        "holdout_sample_n": 1528,
        "dual_venue_r4_eligible": False,
        "caveat_vi": "Holdout A (N=1528): Spot đạt CI_lo > 54.25%, nhưng Index CI_lo 52.99% < 54.25% -> giữ R4 khóa.",
    },
    "D4_LOGIT_CONF_58": {
        "holdout_wr_spot": 0.5954,
        "holdout_ci_low_spot": 0.5559,
        "holdout_ev_spot": 0.0529,
        "holdout_wr_index": 0.5477,
        "holdout_ci_low_index": 0.5080,
        "holdout_ev_index": 0.0052,
        "holdout_sample_n": 608,
        "dual_venue_r4_eligible": False,
        "caveat_vi": "Holdout A (N=608): Spot 59.54% (CI_lo 55.59%), nhưng Index 54.77% (CI_lo 50.80%) -> giữ R4 khóa.",
    },
    "D5_BINANCE_SELECTIVE": {
        "holdout_wr_spot": 0.5390,
        "holdout_ci_low_spot": 0.4921,
        "holdout_ev_spot": -0.0145,
        "holdout_wr_index": 0.5459,
        "holdout_ci_low_index": 0.4989,
        "holdout_ev_index": -0.0076,
        "holdout_sample_n": 436,
        "dual_venue_r4_eligible": False,
        "caveat_vi": "BNB Holdout (N=436, thr>=55%): Spot 53.90% / Index 54.59%, EV âm -> giữ R4 khóa chẩn đoán.",
    },
    "INTRA_B3_VWAP_WICK_tau180": {
        "holdout_wr_spot": 0.3167,
        "holdout_ci_low_spot": 0.2131,
        "holdout_ev_spot": 0.0166,
        "holdout_wr_index": 0.2333,
        "holdout_ci_low_index": 0.1444,
        "holdout_ev_index": -0.0667,
        "holdout_sample_n": 60,
        "dual_venue_r4_eligible": False,
        "caveat_vi": "Holdout A @3:00 (N=60, cascade guard, ask $0.28): Index EV -0.0667 -> giữ R4 khóa chẩn đoán.",
    },
}

# Strict Binance dual-venue verified R4 stats: ONLY rules passing CI_lo > BE and EV > 0 on BOTH Spot & Index.
R4_BINANCE_ELIGIBLE_RULE_STATS: dict[str, dict[str, Any]] = {}

_D5_WEIGHTS_CACHE: Optional[dict[str, Any]] = None


def _load_d5_weights() -> Optional[dict[str, Any]]:
    global _D5_WEIGHTS_CACHE
    if _D5_WEIGHTS_CACHE is not None:
        return _D5_WEIGHTS_CACHE
    p = Path(__file__).resolve().parent.parent.parent / "artifacts" / "binance_d5_weights.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("coef") and data.get("scaler_mean"):
            _D5_WEIGHTS_CACHE = data
            return _D5_WEIGHTS_CACHE
    except Exception:
        return None
    return None


def _d5_predict_from_features(feat_vals: Sequence[float]) -> Optional[tuple[float, float]]:
    w_cfg = _load_d5_weights()
    if not w_cfg:
        return None
    z = float(w_cfg.get("intercept", 0.0))
    for val, mu, sc, w in zip(
        feat_vals,
        w_cfg["scaler_mean"],
        w_cfg["scaler_scale"],
        w_cfg["coef"],
    ):
        v = 0.0 if (not math.isfinite(val)) else float(val)
        xs = max(-4.5, min(4.5, (v - float(mu)) / max(float(sc), EPS)))
        z += float(w) * xs
    thr = float(w_cfg.get("confidence_threshold", 0.57))
    return _sigmoid(z), thr


def _compute_d5_signal(
    bars_1m: Sequence[KlineBar],
    fut_bars_1m: Optional[Sequence[KlineBar]],
    index_bars_1m: Optional[Sequence[KlineBar]],
    mark_bars_1m: Optional[Sequence[KlineBar]],
    now_ms: int,
) -> Optional[dict[str, Any]]:
    """Causal pre-round D5 Binance Selective @5:00 inference using bars < round_start_ms."""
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

    f1_raw = _causal_closed_1m(fut_bars_1m or [], cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    i1_raw = _causal_closed_1m(index_bars_1m or [], cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
    m1_raw = _causal_closed_1m(mark_bars_1m or [], cutoff_ms=now_ms, strict_open_before_ms=round_start_ms)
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
    d5_vec = list(d4_vec) + [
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
    d5_res = _d5_predict_from_features(d5_vec)
    if d5_res is None:
        return None
    d5_p_up, d5_thr = d5_res
    return {
        "d5_p_up": d5_p_up,
        "d5_conf": max(d5_p_up, 1.0 - d5_p_up),
        "d5_thr": d5_thr,
        "is_cascade_pre": is_cascade_pre,
        "er_15m": er15_pre,
        "d_basis_1m": d_basis_1m_v,
        "vwap_rej_60": vwap_rej_60_pre,
        "zw60": zw60,
        "zw240": zw240,
        "d4_p_up": _d4_predict_from_features(d4_vec),
    }


def detect_binance_post_round_and_counter_patterns(
    bars_1m: Sequence[KlineBar],
    fut_bars_1m: Optional[Sequence[KlineBar]] = None,
    index_bars_1m: Optional[Sequence[KlineBar]] = None,
    mark_bars_1m: Optional[Sequence[KlineBar]] = None,
    now_ms: int = 0,
    tau_sec: float = 300.0,
    active_strike: float = 0.0,
    spot_price: float = 0.0,
    feat: Optional[FeatureVector] = None,
    settlement_venue: Literal["BINANCE_SPOT", "BINANCE_INDEX", "POLYMARKET"] = "BINANCE_SPOT",
) -> PatternScanResult:
    """Binance-native wrapper around frozen causal scanner adding D5_BINANCE_SELECTIVE,
    verified Binance R4 eligibility (Spot & Index), and cascade protection on @3:00 CT."""
    base = detect_post_round_and_counter_patterns(
        bars_1m=bars_1m,
        fut_bars_1m=fut_bars_1m,
        index_bars_1m=index_bars_1m,
        mark_bars_1m=mark_bars_1m,
        now_ms=now_ms,
        tau_sec=tau_sec,
        active_strike=active_strike,
        spot_price=spot_price,
        feat=feat,
    )
    if not base.is_valid:
        return base

    patterns = list(base.patterns)
    is_cascade_now = feat is not None and getattr(feat, "market_regime", "normal") == "cascade"
    if is_cascade_now:
        patterns = [p for p in patterns if p.id != "INTRA_B3_VWAP_WICK_tau180"]
        if base.intra_eligible:
            base.counter_trend_state = CounterTrendState(
                active=False,
                direction="NONE",
                streak_1m=base.counter_trend_state.streak_1m,
                streak_5m=base.counter_trend_state.streak_5m,
                rsi2=base.counter_trend_state.rsi2,
                bb_pct_b=base.counter_trend_state.bb_pct_b,
                z_vwap=base.counter_trend_state.z_vwap,
                cvd_divergence=base.counter_trend_state.cvd_divergence,
                absorption_score=base.counter_trend_state.absorption_score,
                summary_vi="Chặn @3:00 Counter-Trend do regime thác thanh lý (cascade).",
            )
            base.intra_eligible = False

    if settlement_venue == "POLYMARKET":
        base.patterns = patterns
        base.eligible_rule_ids = sorted({p.id for p in patterns if p.auto_signal_eligible})
        return base

    # Compute D5 Binance Selective @5:00 signal
    d5_info = _compute_d5_signal(
        bars_1m=bars_1m,
        fut_bars_1m=fut_bars_1m,
        index_bars_1m=index_bars_1m,
        mark_bars_1m=mark_bars_1m,
        now_ms=now_ms,
    )
    if d5_info is not None:
        d5_p_up = float(d5_info["d5_p_up"])
        d5_conf = float(d5_info["d5_conf"])
        d5_thr = float(d5_info["d5_thr"])
        d5_dir: Literal["UP", "DOWN"] = "UP" if d5_p_up >= 0.50 else "DOWN"
        if (not bool(d5_info["is_cascade_pre"])) and d5_conf >= d5_thr:
            is_el = "D5_BINANCE_SELECTIVE" in R4_BINANCE_ELIGIBLE_RULE_STATS
            patterns.append(
                DetectedPattern(
                    id="D5_BINANCE_SELECTIVE",
                    name_en=f"Binance Selective D5 @5:00 ({d5_dir} {d5_conf*100:.1f}%)",
                    name_vi=f"Mũi Nhọn Binance D5 Chọn Lọc >= {d5_thr*100:.0f}% (@5:00 -> {d5_dir} {d5_conf*100:.1f}%)",
                    category="COMPOSITE",
                    direction=d5_dir,
                    timeframe="MULTI",
                    strength=round(min(0.96, 0.70 + (d5_conf - d5_thr) * 5.0), 3),
                    retail_claim=f"Binance Spot+Fut Selective (threshold {d5_thr:.2f}, no-cascade)",
                    empirical_note_vi=f"Huấn luyện trên Train 1m, chọn ngưỡng trên Val ({d5_thr:.2f}) với lọc thác thanh lý.",
                    explanation_vi=(
                        f"D5 P(UP)={d5_p_up*100:.1f}% (ngưỡng >= {d5_thr*100:.0f}%, ER15={d5_info['er_15m']:.2f}, "
                        f"BasisVel={d5_info['d_basis_1m']:+.2f}, VWAP_rej60={d5_info['vwap_rej_60']:+.2f})."
                    ),
                    holdout_ev_verified=is_el,
                    r4_gated=not is_el,
                    auto_signal_eligible=is_el,
                    metrics={
                        "d5_p_up": round(d5_p_up, 4),
                        "d5_conf": round(d5_conf, 4),
                        "d5_thr": round(d5_thr, 4),
                        "er_15m": round(float(d5_info["er_15m"]), 4),
                        "d_basis_1m": round(float(d5_info["d_basis_1m"]), 4),
                    },
                )
            )

    for pat in patterns:
        is_el = pat.id in R4_BINANCE_ELIGIBLE_RULE_STATS
        pat.holdout_ev_verified = is_el
        pat.r4_gated = not is_el
        pat.auto_signal_eligible = is_el

    eligible_priority_order = (
        "D5_BINANCE_SELECTIVE",
        "B3_VWAP240_Z2.0_S2.0_REV",
        "D4_LOGIT_CONF_58",
        "D4_LOGIT_CONF_56",
    )
    by_id = {p.id: p for p in patterns}
    chosen: Optional[DetectedPattern] = None
    for pid in eligible_priority_order:
        if pid in by_id and pid in R4_BINANCE_ELIGIBLE_RULE_STATS:
            chosen = by_id[pid]
            break

    if chosen is not None and chosen.id in R4_BINANCE_ELIGIBLE_RULE_STATS:
        stats = R4_BINANCE_ELIGIBLE_RULE_STATS[chosen.id]
        rec_dir: Literal["UP", "DOWN"] = chosen.direction
        d4_conf = max(base.d4_p_up, 1.0 - base.d4_p_up)
        base_conf = float(stats["holdout_wr"])
        triggers_vi: list[str] = []
        counter_factors_vi: list[str] = []
        if chosen.id == "D5_BINANCE_SELECTIVE":
            d5_m = chosen.metrics or {}
            base_conf = max(base_conf, float(d5_m.get("d5_conf", base_conf)))
        elif chosen.id in ("D4_LOGIT_CONF_56", "D4_LOGIT_CONF_58"):
            base_conf = max(0.56 if chosen.id == "D4_LOGIT_CONF_56" else 0.58, d4_conf)
        elif chosen.id == "B3_VWAP240_Z2.0_S2.0_REV" and "D4_LOGIT_CONF_56" in by_id:
            if by_id["D4_LOGIT_CONF_56"].direction == rec_dir:
                base_conf = max(0.59, d4_conf)
                triggers_vi.append(
                    f"[HỘI TỤ M2] B3_VWAP240_Z2.0_S2.0_REV + D4_LOGIT_CONF_56 cùng hướng {rec_dir}."
                )
        for p in patterns:
            if p.direction == rec_dir:
                tag = "ĐẠT CHUẨN M2" if p.auto_signal_eligible else "Bổ trợ chẩn đoán"
                triggers_vi.append(f"[{p.id} • {tag}] {p.name_vi}: {p.explanation_vi}")
            else:
                counter_factors_vi.append(f"Tín hiệu đối nghịch [{p.id}] {p.name_vi} -> {p.direction}.")

        action_label_vi = (
            "VÀO TĂNG ĐẦU PHIÊN"
            if rec_dir == "UP"
            else ("VÀO GIẢM ĐẦU PHIÊN (NGƯỢC XU THẾ)" if chosen.category == "COUNTER_TREND" or base.counter_trend_state.active else "VÀO GIẢM ĐẦU PHIÊN")
        )
        rec_expl = (
            f"@5:00 {action_label_vi} theo [{chosen.id}] ({chosen.name_vi}) [{settlement_venue}] — "
            f"Holdout WR {stats['holdout_wr']*100:.2f}% (CI 95% [{stats['holdout_ci_low']*100:.1f}%, {stats['holdout_ci_high']*100:.1f}%], "
            f"EV sau phí {stats['holdout_ev_post_fee']:+.4f}/share @$0.52, N={stats['holdout_sample_n']}). "
            f"Lý do: {chosen.explanation_vi}"
        )
        base.post_round_rec = PostRoundRecommendation(
            direction=rec_dir,
            confidence=round(base_conf, 4),
            status="RECOMMEND_UP" if rec_dir == "UP" else "RECOMMEND_DOWN",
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
    elif base.post_round_rec.auto_signal_eligible:
        rid_diag = base.post_round_rec.rule_id
        audit_info = BINANCE_HOLDOUT_A_AUDIT_STATS.get(rid_diag, {})
        diag_caveat = str(
            audit_info.get(
                "caveat_vi",
                f"[{rid_diag}] chưa đạt R4 dual-venue (CI_lo > BE trên cả Binance Spot & Index) -> giữ R4 khóa chẩn đoán.",
            )
        )
        base.post_round_rec = base.post_round_rec.model_copy(
            update={
                "status": "WAIT",
                "action_label_vi": "ĐỨNG NGOÀI ĐẦU PHIÊN (R4 KHÓA CHẨN ĐOÁN)",
                "holdout_ev_verified": False,
                "r4_gated": True,
                "auto_signal_eligible": False,
                "holdout_caveat_vi": diag_caveat,
            }
        )

    base.patterns = patterns
    base.eligible_rule_ids = sorted({p.id for p in patterns if p.auto_signal_eligible})
    return base


def evaluate_pre_open_5m_preview(
    bars_1m: Sequence[KlineBar],
    fut_bars_1m: Optional[Sequence[KlineBar]] = None,
    index_bars_1m: Optional[Sequence[KlineBar]] = None,
    mark_bars_1m: Optional[Sequence[KlineBar]] = None,
    now_ms: int = 0,
    tau_sec: float = 300.0,
    settlement_venue: Literal["BINANCE_SPOT", "BINANCE_INDEX", "POLYMARKET"] = "BINANCE_SPOT",
    fee_rate: float = 0.05,
    slippage: float = 0.01,
) -> PreOpenSignal:
    """15s -> 0s Pre-Open @5:00 projection using current in-progress 5th 1m bar without mutating state."""
    round_epoch = (now_ms // 300_000) * 300
    target_epoch = round_epoch + 300
    countdown = max(0.0, float(tau_sec))
    if not (0.0 < countdown <= 15.0):
        return PreOpenSignal(target_epoch=target_epoch, countdown_sec=round(countdown, 1), active=False)

    next_start_ms = target_epoch * 1000

    def _project_bars(raw: Optional[Sequence[KlineBar]]) -> list[KlineBar]:
        if not raw:
            return []
        out: list[KlineBar] = []
        for b in raw:
            if b.open_time_ms >= next_start_ms:
                continue
            if not b.is_closed and b.close_time_ms < next_start_ms:
                out.append(
                    b.model_copy(update={"is_closed": True, "close_time_ms": min(b.close_time_ms, next_start_ms - 1)})
                )
            elif b.is_closed:
                out.append(b)
        return out

    proj_spot = _project_bars(bars_1m)
    if len(proj_spot) < 60:
        return PreOpenSignal(target_epoch=target_epoch, countdown_sec=round(countdown, 1), active=False)

    proj_scan = detect_binance_post_round_and_counter_patterns(
        bars_1m=proj_spot,
        fut_bars_1m=_project_bars(fut_bars_1m) if fut_bars_1m else None,
        index_bars_1m=_project_bars(index_bars_1m) if index_bars_1m else None,
        mark_bars_1m=_project_bars(mark_bars_1m) if mark_bars_1m else None,
        now_ms=next_start_ms,
        tau_sec=300.0,
        active_strike=proj_spot[-1].close,
        spot_price=proj_spot[-1].close,
        settlement_venue=settlement_venue,
    )
    rec = proj_scan.post_round_rec
    if not proj_scan.is_valid or not rec.auto_signal_eligible or rec.direction not in ("UP", "DOWN"):
        return PreOpenSignal(target_epoch=target_epoch, countdown_sec=round(countdown, 1), active=False)

    from app.quant.signals import (
        compute_max_share_price,
        implied_prob_to_net_payout_ratio,
        implied_prob_to_payout_multiplier,
    )

    conf = float(rec.confidence)
    p_max = (
        compute_max_share_price(
            model_prob=conf,
            min_ev=0.02,
            p_mode_cap=0.56,
            fee_rate=fee_rate,
            slippage=slippage,
        )
        or 0.52
    )
    min_mult = implied_prob_to_payout_multiplier(p_max)
    min_net = implied_prob_to_net_payout_ratio(p_max)
    dir_vi = "TĂNG" if rec.direction == "UP" else "GIẢM"
    payout_txt = f"1 ăn >= {min_net:.2f}" if min_net is not None else f"P_max ${p_max:.2f}"
    sec_i = max(1, int(math.ceil(countdown)))
    ready_to_click = countdown <= 3.0
    headline = f"⏳ CÒN {sec_i}s — CHUẨN BỊ VÀO {dir_vi} @5:00 ({rec.rule_id}) • {payout_txt} (P_max ${p_max:.2f})"
    voice = f"Chuẩn bị {dir_vi} phiên mới trong {sec_i} giây, chỉ vào nếu 1 đô ăn từ {min_net:.2f} đô." if min_net else headline
    return PreOpenSignal(
        target_epoch=target_epoch,
        countdown_sec=round(countdown, 1),
        active=True,
        ready_to_click=ready_to_click,
        direction=rec.direction,
        rule_id=rec.rule_id,
        rule_name_vi=rec.rule_name_vi,
        confidence=round(conf, 4),
        p_max=p_max,
        min_payout_multiplier=min_mult,
        min_net_payout_ratio=min_net,
        headline_vi=headline,
        voice_vi=voice,
    )
