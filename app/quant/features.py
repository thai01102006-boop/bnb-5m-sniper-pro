from __future__ import annotations

import math
from typing import Literal, Sequence

import numpy as np

from app.models import BinanceSnapshot, FeatureVector, KlineBar


def classify_market_regime(
    sigma_1m_bps: float,
    vol_ratio: float,
    fast_vol_ratio: float,
    er_15m: float,
    range_15m_bps: float,
    atr15_bps: float,
    ret_1m_z: float,
    bar_range_sigma_ratio: float,
) -> Literal["low_vol_chop", "normal", "cascade"]:
    """Classify causal 1Hz market regime into low_vol_chop, normal, or cascade."""
    if (
        vol_ratio >= 1.55
        or fast_vol_ratio >= 2.0
        or abs(ret_1m_z) >= 2.6
        or bar_range_sigma_ratio >= 2.8
    ):
        return "cascade"
    if (
        sigma_1m_bps < 4.5
        or (er_15m < 0.16 and range_15m_bps < 28.0)
        or (atr15_bps > 0.0 and atr15_bps < 5.5 and vol_ratio < 0.90)
    ):
        return "low_vol_chop"
    return "normal"


def compute_ema_series(values: Sequence[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    ema = [float(values[0])]
    for val in values[1:]:
        ema.append(alpha * float(val) + (1.0 - alpha) * ema[-1])
    return ema


def compute_ewma_vol(
    closes: Sequence[float],
    lam: float = 0.94,
    sigma_min: float = 0.00025,
) -> float:
    """Compute 1-minute EWMA log-return volatility over trailing closes."""
    if len(closes) < 3:
        return max(sigma_min, 0.0008)
    arr = np.asarray(closes[-61:], dtype=np.float64)
    arr = np.maximum(arr, 1e-9)
    rets = np.diff(np.log(arr))
    if len(rets) == 0:
        return max(sigma_min, 0.0008)
    var = float(np.var(rets))
    if var <= 0:
        var = sigma_min ** 2
    for r in rets:
        var = lam * var + (1.0 - lam) * float(r * r)
    return max(sigma_min, math.sqrt(max(var, 0.0)))


def _timeframe_trend(bars: Sequence[KlineBar]) -> int:
    if len(bars) < 14:
        return 0
    closes = [b.close for b in bars]
    ema5 = compute_ema_series(closes, 5)
    ema13 = compute_ema_series(closes, 13)
    d_ema5 = ema5[-1] - ema5[-2]
    c = closes[-1]
    if ema5[-1] > ema13[-1] and c > ema5[-1] and d_ema5 > 0:
        return 1
    if ema5[-1] < ema13[-1] and c < ema5[-1] and d_ema5 < 0:
        return -1
    return 0


def _causal_bars(bars: Sequence[KlineBar], now_ms: int) -> list[KlineBar]:
    """Keep strictly causal bars: closed before now_ms, or live unclosed bar opened before now_ms."""
    out: list[KlineBar] = []
    for b in bars:
        if b.open_time_ms >= now_ms:
            continue
        if b.close_time_ms <= now_ms or not b.is_closed:
            out.append(b)
    return out


def _norm_return(closes: Sequence[float], k: int, sigma_1m: float) -> float:
    if len(closes) <= k or sigma_1m <= 0:
        return 0.0
    c_now = max(float(closes[-1]), 1e-9)
    c_prev = max(float(closes[-1 - k]), 1e-9)
    val = math.log(c_now / c_prev) / (max(sigma_1m, 0.00025) * math.sqrt(float(k)))
    return max(-5.0, min(5.0, val))


def _bar_ntvi(bars: Sequence[KlineBar], window: int) -> float:
    if not bars:
        return 0.0
    tail = bars[-window:]
    vol = sum(max(0.0, b.volume) for b in tail)
    if vol <= 1e-8:
        return 0.0
    delta = sum(b.taker_delta for b in tail)
    return max(-1.0, min(1.0, delta / vol))


def _bar_clv(b: KlineBar) -> float:
    rng = max(b.high - b.low, 1e-6)
    return max(-1.0, min(1.0, ((b.close - b.low) - (b.high - b.close)) / rng))


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _align_close_pairs(
    left: Sequence[KlineBar],
    right: Sequence[KlineBar],
    max_pairs: int = 60,
) -> list[tuple[float, float]]:
    right_map = {b.open_time_ms: b.close for b in right[-90:]}
    pairs: list[tuple[float, float]] = []
    for b in left[-max_pairs:]:
        rc = right_map.get(b.open_time_ms)
        if rc is not None and rc > 0 and b.close > 0:
            pairs.append((b.close, rc))
    return pairs


def _build_causal_higher_tf(
    k1_causal: Sequence[KlineBar],
    raw_higher: Sequence[KlineBar],
    tf_ms: int,
    now_ms: int,
) -> list[KlineBar]:
    """Combine closed higher-TF bars strictly <= now_ms with causal partial bar from 1m bars."""
    closed_higher = [
        b for b in raw_higher if b.open_time_ms < now_ms and b.close_time_ms <= now_ms
    ]
    current_bucket = (now_ms // tf_ms) * tf_ms
    partial_1m = [b for b in k1_causal if b.open_time_ms >= current_bucket]
    if partial_1m:
        # Remove any stale higher-tf bar for current_bucket so we never peek at its future close
        closed_higher = [b for b in closed_higher if b.open_time_ms < current_bucket]
        closed_higher.append(
            KlineBar(
                open_time_ms=current_bucket,
                open=partial_1m[0].open,
                high=max(b.high for b in partial_1m),
                low=min(b.low for b in partial_1m),
                close=partial_1m[-1].close,
                volume=sum(b.volume for b in partial_1m),
                close_time_ms=current_bucket + tf_ms - 1,
                taker_buy_base_vol=sum(b.taker_buy_base_vol for b in partial_1m),
                is_closed=False,
            )
        )
    return closed_higher


class FeatureExtractor:
    """Strictly causal microstructure & multi-timeframe feature extractor."""

    def compute(
        self,
        binance: BinanceSnapshot,
        strike: float,
        now_sec: float,
    ) -> FeatureVector:
        now_ms = int(now_sec * 1000)
        epoch = (int(now_sec) // 300) * 300
        tau_sec = max(0.0, float((epoch + 300) - now_sec))
        tau_min = max(tau_sec / 60.0, 0.25)

        k1 = _causal_bars(binance.klines_1m, now_ms)
        k5 = _build_causal_higher_tf(k1, binance.klines_5m, 300_000, now_ms)
        k15 = _build_causal_higher_tf(k1, binance.klines_15m, 900_000, now_ms)
        f1_raw = _causal_bars(binance.fut_klines_1m, now_ms)
        i1_raw = _causal_bars(binance.index_klines_1m, now_ms)
        f1 = f1_raw if len(f1_raw) >= 15 else k1
        i1 = i1_raw if len(i1_raw) >= 15 else k1

        spot_px = binance.spot_price if binance.spot_price > 0 else (k1[-1].close if k1 else 0.0)
        active_strike = strike if strike > 0 else spot_px
        utc_hour = int((now_ms // 1000) % 86400 // 3600)
        strike_dist_usd = abs(spot_px - active_strike) if (spot_px > 0 and active_strike > 0) else 0.0

        if spot_px <= 0 or active_strike <= 0 or len(k1) < 15:
            return FeatureVector(
                ts_ms=now_ms,
                epoch=epoch,
                tau_sec=round(tau_sec, 2),
                tau_min=round(tau_min, 4),
                spot_price=spot_px,
                active_strike=active_strike,
                z_dist=0.0,
                sigma_1m=0.0008,
                sigma_lagged=0.0008,
                vol_ratio=1.0,
                atr15_bps=0.0,
                er_15m=0.0,
                range_15m_bps=0.0,
                strike_dist_usd=round(strike_dist_usd, 4),
                mtf_score=0,
                mtf_1m=0,
                mtf_5m=0,
                mtf_15m=0,
                vol_zscore=0.0,
                cvd_zscore_15s=0.0,
                cvd_zscore_60s=0.0,
                cvd_300s=0.0,
                obi_blended=0.0,
                lead_lag_10s=0.0,
                lead_lag_z=0.0,
                basis_bps=binance.basis_bps,
                wick_rejection_up=0.0,
                wick_rejection_down=0.0,
                body_ratio=1.0,
                wick_up_range=0.0,
                wick_down_range=0.0,
                bar_range_sigma_ratio=1.0,
                spread_pct=0.0,
                utc_hour=utc_hour,
                is_valid=False,
            )

        closed_1m = [b for b in k1 if b.close_time_ms <= now_ms]
        vol_closes = [b.close for b in (closed_1m if len(closed_1m) >= 5 else k1)]
        sigma_1m = compute_ewma_vol(vol_closes, lam=0.94, sigma_min=0.00025)

        lag_bars = (
            closed_1m[-35:-5]
            if len(closed_1m) >= 35
            else (closed_1m[:-2] if len(closed_1m) >= 5 else k1[:-2])
        )
        lag_closes = [b.close for b in lag_bars] if len(lag_bars) >= 3 else vol_closes
        sigma_lagged = compute_ewma_vol(lag_closes, lam=0.94, sigma_min=0.00025)
        vol_ratio = sigma_1m / max(sigma_lagged, 1e-9)

        bars_15 = closed_1m if len(closed_1m) >= 16 else k1
        tail_15 = bars_15[-15:]
        atr15_bps = sum(
            ((b.high - b.low) / max(b.close, 1e-9)) * 10000.0 for b in tail_15
        ) / max(len(tail_15), 1)
        range_15m_bps = (
            (max(b.high for b in tail_15) - min(b.low for b in tail_15))
            / max(tail_15[-1].close, 1e-9)
        ) * 10000.0
        if len(bars_15) >= 16:
            net_15 = abs(bars_15[-1].close - bars_15[-16].close)
            path_15 = sum(
                abs(bars_15[i].close - bars_15[i - 1].close) for i in range(-15, 0)
            )
            er_15m = net_15 / max(path_15, 1e-9)
        else:
            er_15m = 0.0

        z_dist = math.log(spot_px / active_strike) / (sigma_1m * math.sqrt(tau_min))

        mtf_1m = _timeframe_trend(k1)
        mtf_5m = _timeframe_trend(k5)
        mtf_15m = _timeframe_trend(k15)
        mtf_score = mtf_1m + mtf_5m + mtf_15m

        # Volume spike z-score against trailing 20 completed 1m bars
        ref_bars = closed_1m[-21:-1] if len(closed_1m) >= 21 else closed_1m[:-1]
        if not ref_bars:
            ref_bars = k1[:-1]
        latest_1m = k1[-1]
        latest_vol = latest_1m.volume
        if not latest_1m.is_closed and latest_1m.close_time_ms > now_ms:
            elapsed_sec = max(5.0, (now_ms - latest_1m.open_time_ms) / 1000.0)
            scale = min(4.0, 60.0 / elapsed_sec)
            latest_vol = latest_1m.volume * scale

        if len(ref_bars) >= 5:
            vols = np.asarray([b.volume for b in ref_bars], dtype=np.float64)
            v_mean = float(np.mean(vols))
            v_std = max(float(np.std(vols)), 1e-6)
            vol_zscore = (latest_vol - v_mean) / v_std
        else:
            v_mean = max(latest_vol, 1.0)
            vol_zscore = 0.0

        # Taker CVD MAD normalization from trailing 20 1m taker_delta values
        if len(ref_bars) >= 5:
            deltas = np.asarray([b.taker_delta for b in ref_bars], dtype=np.float64)
            med = float(np.median(deltas))
            mad = float(np.median(np.abs(deltas - med)))
            scale_60s = max(1.4826 * mad, 0.05 * v_mean, 1e-6)
        else:
            scale_60s = max(0.1 * v_mean, 1.0)

        has_live_cvd60 = abs(binance.cvd_60s) > 1e-12
        has_live_cvd15 = abs(binance.cvd_15s) > 1e-12
        has_live_cvd300 = abs(binance.cvd_300s) > 1e-12

        blend_scale = float(getattr(binance, "cvd_blend_scale", 1.0) or 1.0)
        if blend_scale <= 1.0 + 1e-9 and binance.futures_connected and (has_live_cvd60 or has_live_cvd15):
            blend_scale = 1.75
        blend_scale = max(1.0, blend_scale)

        cvd_60 = binance.cvd_60s if has_live_cvd60 else latest_1m.taker_delta
        cvd_15 = binance.cvd_15s if has_live_cvd15 else (latest_1m.taker_delta * 0.50)
        round_bars = [b for b in k1 if b.open_time_ms >= epoch * 1000]
        raw_cvd_300 = (
            binance.cvd_300s
            if has_live_cvd300
            else sum(b.taker_delta for b in round_bars)
        )
        matched_scale_60 = scale_60s * (blend_scale if has_live_cvd60 else 1.0)
        matched_scale_15 = scale_60s * (blend_scale if has_live_cvd15 else 1.0) * 0.50
        matched_scale_300 = scale_60s * (blend_scale if has_live_cvd300 else 1.0) * math.sqrt(
            max(len(round_bars), 1)
        )
        cvd_zscore_60s = cvd_60 / max(matched_scale_60, 1e-6)
        cvd_zscore_15s = cvd_15 / max(matched_scale_15, 1e-6)
        cvd_300s = raw_cvd_300 / max(matched_scale_300, 1e-6)

        obi_blended = 0.6 * binance.fut_obi5 + 0.4 * binance.spot_obi5
        lead_lag_z = binance.lead_lag_10s / max(sigma_1m * 0.4, 1e-5)

        # Rejection wicks & range-normalized anti-doji ratios on the latest 1m candle
        bar_range = max(latest_1m.high - latest_1m.low, 0.0)
        raw_body = abs(latest_1m.close - latest_1m.open)
        lower_wick_px = max(0.0, min(latest_1m.open, latest_1m.close) - latest_1m.low)
        upper_wick_px = max(0.0, latest_1m.high - max(latest_1m.open, latest_1m.close))

        body = max(raw_body, 0.50)
        wick_up = lower_wick_px / body
        wick_down = upper_wick_px / body
        body_ratio = (raw_body / bar_range) if bar_range > 1e-9 else 0.0
        wick_up_range = (lower_wick_px / bar_range) if bar_range > 1e-9 else 0.0
        wick_down_range = (upper_wick_px / bar_range) if bar_range > 1e-9 else 0.0
        bar_range_sigma_ratio = bar_range / max(sigma_1m * spot_px, 1e-9)
        spread_pct = max(0.0, bar_range / max(latest_1m.close, 1.0))

        # Extended multi-feed causal features (Futures, Index, multi-horizon momentum & Vol dynamics)
        spot_closes = [b.close for b in k1]
        fut_closes = [b.close for b in f1]
        idx_closes = [b.close for b in i1]

        ret_1m_z = _norm_return(spot_closes, 1, sigma_1m)
        ret_2m_z = _norm_return(spot_closes, 2, sigma_1m)
        ret_3m_z = _norm_return(spot_closes, 3, sigma_1m)
        ret_5m_z = _norm_return(spot_closes, 5, sigma_1m)
        ret_10m_z = _norm_return(spot_closes, 10, sigma_1m)
        ret_15m_z = _norm_return(spot_closes, 15, sigma_1m)
        ret_30m_z = _norm_return(spot_closes, 30, sigma_1m)

        fut_ret_1m_z = _norm_return(fut_closes, 1, sigma_1m)
        fut_ret_3m_z = _norm_return(fut_closes, 3, sigma_1m)
        idx_ret_1m_z = _norm_return(idx_closes, 1, sigma_1m)
        fut_lead_1m = max(-4.0, min(4.0, fut_ret_1m_z - ret_1m_z)) if len(f1_raw) >= 15 else 0.0
        fut_lead_3m = max(-4.0, min(4.0, fut_ret_3m_z - ret_3m_z)) if len(f1_raw) >= 15 else 0.0
        idx_lead_1m = max(-4.0, min(4.0, idx_ret_1m_z - ret_1m_z)) if len(i1_raw) >= 15 else 0.0

        # De-meaned cross-venue log spread vs trailing 60m median using synchronized closed-bar pairs
        # (falls back to all causal pairs when closed pairs < 5; never mixes 50ms Spot WS against stale 2s REST)
        f_closed = [b for b in f1 if b.close_time_ms <= now_ms]
        i_closed = [b for b in i1_raw if b.close_time_ms <= now_ms]
        f_closed_raw = [b for b in f1_raw if b.close_time_ms <= now_ms]

        if len(i1_raw) >= 15:
            idx_pairs = _align_close_pairs(i_closed, closed_1m, max_pairs=60)
            if len(idx_pairs) < 5:
                idx_pairs = _align_close_pairs(i1_raw, k1, max_pairs=60)
            if len(idx_pairs) >= 5:
                log_diffs = [math.log(max(ic_px, 1e-9) / max(sc_px, 1e-9)) for ic_px, sc_px in idx_pairs]
                idx_minus_spot_z = max(
                    -4.0,
                    min(4.0, (log_diffs[-1] - _median(log_diffs)) / max(sigma_1m, 0.00025)),
                )
            else:
                idx_minus_spot_z = 0.0
        else:
            idx_minus_spot_z = 0.0

        if len(f1_raw) >= 15:
            fut_pairs = _align_close_pairs(f_closed_raw, closed_1m, max_pairs=60)
            if len(fut_pairs) < 5:
                fut_pairs = _align_close_pairs(f1_raw, k1, max_pairs=60)
            if len(fut_pairs) >= 5:
                log_diffs_f = [math.log(max(fc_px, 1e-9) / max(sc_px, 1e-9)) for fc_px, sc_px in fut_pairs]
                fut_minus_spot_z = max(
                    -4.0,
                    min(4.0, (log_diffs_f[-1] - _median(log_diffs_f)) / max(sigma_1m, 0.00025)),
                )
            else:
                fut_minus_spot_z = 0.0
        else:
            fut_minus_spot_z = 0.0

        # Futures vs Index basis dynamics (bps dev vs 60m median + 1m/3m deltas)
        if len(f1_raw) >= 15 and len(i1_raw) >= 15:
            basis_pairs = _align_close_pairs(f_closed_raw, i_closed, max_pairs=60)
            if len(basis_pairs) < 5:
                basis_pairs = _align_close_pairs(f1_raw, i1_raw, max_pairs=60)
            if len(basis_pairs) >= 5:
                basis_series = [((fp - ip) / max(ip, 1.0)) * 10_000.0 for fp, ip in basis_pairs]
                b_now = basis_series[-1]
                b_med = _median(basis_series)
                basis_dev_60m = max(-4.0, min(4.0, (b_now - b_med) / 5.0))
                d_basis_1m = max(-4.0, min(4.0, (b_now - basis_series[-2]) / 3.0)) if len(basis_series) >= 2 else 0.0
                d_basis_3m = max(-4.0, min(4.0, (b_now - basis_series[-4]) / 4.0)) if len(basis_series) >= 4 else 0.0
            else:
                basis_dev_60m = d_basis_1m = d_basis_3m = 0.0
        else:
            basis_dev_60m = d_basis_1m = d_basis_3m = 0.0

        # Spot & Futures NTVI / CVD / Volume multiple
        spot_ntvi_1m = _bar_ntvi(k1, 1)
        spot_ntvi_3m = _bar_ntvi(k1, 3)
        fut_ntvi_1m = _bar_ntvi(f1, 1)
        fut_ntvi_3m = _bar_ntvi(f1, 3)
        fut_ntvi_5m = _bar_ntvi(f1, 5)
        fut_ntvi_15m = _bar_ntvi(f1, 15)

        f_ref = f_closed[-21:-1] if len(f_closed) >= 21 else f_closed[:-1]
        if not f_ref:
            f_ref = f1[:-1]
        latest_f = f1[-1]
        latest_f_vol = latest_f.volume
        latest_f_delta = latest_f.taker_delta
        if not latest_f.is_closed and latest_f.close_time_ms > now_ms:
            f_elapsed = max(5.0, (now_ms - latest_f.open_time_ms) / 1000.0)
            f_scale = min(4.0, 60.0 / f_elapsed)
            latest_f_vol = latest_f.volume * f_scale
            latest_f_delta = latest_f.taker_delta * f_scale

        if len(f_ref) >= 5:
            f_deltas = np.asarray([b.taker_delta for b in f_ref], dtype=np.float64)
            f_std20 = max(float(np.std(f_deltas, ddof=1)), 1e-4)
            f_v_mean20 = max(float(np.mean([b.volume for b in f_ref])), 1e-4)
        else:
            f_std20 = max(0.1 * max(latest_f_vol, 1.0), 1.0)
            f_v_mean20 = max(latest_f_vol, 1.0)

        fut_cvd_z1m = max(-4.0, min(4.0, latest_f_delta / f_std20))
        sum3_f_delta = sum(b.taker_delta for b in f1[-3:-1]) + latest_f_delta if len(f1) >= 3 else latest_f_delta
        fut_cvd_z3m = max(-4.0, min(4.0, sum3_f_delta / (f_std20 * math.sqrt(3.0))))
        fut_vol_mult = max(0.2, min(5.0, latest_f_vol / f_v_mean20))

        # CLV, Wick asymmetry, 15m VWAP stretch, and fast 5m realized vol ratio
        clv_1m = _bar_clv(latest_1m)
        fut_clv_1m = _bar_clv(latest_f)
        wick_asym = max(-1.0, min(1.0, wick_up_range - wick_down_range))

        f_tail15 = f1[-15:]
        f_vol15 = sum(max(0.0, b.volume) for b in f_tail15)
        if f_vol15 > 1e-8 and latest_f.close > 0:
            vwap15 = sum(((b.high + b.low + b.close) / 3.0) * max(0.0, b.volume) for b in f_tail15) / f_vol15
            vwap_z15m = max(-4.0, min(4.0, math.log(max(latest_f.close, 1e-9) / max(vwap15, 1e-9)) / (sigma_1m * math.sqrt(15.0))))
        else:
            vwap_z15m = 0.0

        recent_6_closes = spot_closes[-6:]
        if len(recent_6_closes) >= 2:
            r5_sq = [
                math.log(max(recent_6_closes[idx], 1e-9) / max(recent_6_closes[idx - 1], 1e-9)) ** 2
                for idx in range(1, len(recent_6_closes))
            ]
            rv5 = max(0.00015, math.sqrt(sum(r5_sq) / len(r5_sq)))
            fast_vol_ratio = max(0.25, min(3.5, rv5 / max(sigma_1m, 1e-9)))
        else:
            fast_vol_ratio = 1.0

        r3_tail = k1[-3:]
        range3_sigma = max(
            0.0,
            min(
                6.0,
                sum((max(b.high - b.low, 0.0) / max(sigma_1m * max(b.close, 1.0), 1e-9)) for b in r3_tail)
                / max(len(r3_tail), 1),
            ),
        )

        # Extended Binance Orderflow & VWAP wick rejection (60m / 240m)
        s_obi20 = float(getattr(binance, "spot_obi20", 0.0) or 0.0) or float(binance.spot_obi5)
        f_obi20 = float(getattr(binance, "fut_obi20", 0.0) or 0.0) or float(binance.fut_obi5)
        obi_top20_blended = max(-1.0, min(1.0, 0.6 * f_obi20 + 0.4 * s_obi20))

        basis_vel_5s = float(getattr(binance, "basis_delta_5s", 0.0) or 0.0)
        basis_vel_15s = float(getattr(binance, "basis_delta_15s", 0.0) or 0.0)
        basis_vel_60s = float(getattr(binance, "basis_delta_60s", 0.0) or 0.0)
        if abs(basis_vel_60s) < 1e-12 and abs(d_basis_1m) > 1e-12:
            basis_vel_60s = d_basis_1m * 3.0

        # Spot vs Futures CVD divergence: positive = Futures selling/absorbing while Spot buys (bullish div)
        cvd_spot_fut_div = max(-3.0, min(3.0, spot_ntvi_1m - fut_ntvi_1m))
        live_burst_15s = float(getattr(binance, "taker_burst_15s", 0.0) or 0.0)
        taker_burst_15s = (
            max(-5.0, min(5.0, live_burst_15s))
            if abs(live_burst_15s) > 1e-9
            else max(-4.0, min(4.0, cvd_zscore_15s * 0.5))
        )

        def _vwap_wick_rej(window_bars: int) -> float:
            tail_w = k1[-window_bars:]
            v_tot = sum(max(0.0, b.volume) for b in tail_w)
            if v_tot <= 1e-8 or len(tail_w) < 5:
                return 0.0
            vw = sum(((b.high + b.low + b.close) / 3.0) * max(0.0, b.volume) for b in tail_w) / v_tot
            zw = math.log(max(latest_1m.close, 1e-9) / max(vw, 1e-9)) / max(sigma_1m * math.sqrt(float(len(tail_w))), 1e-6)
            vol_w = min(3.0, max(0.2, latest_vol / max(v_mean, 1e-6)))
            if zw >= 1.5 and wick_down_range >= 0.25:
                return max(-4.0, min(4.0, -min(3.5, zw * wick_down_range * math.sqrt(vol_w))))
            if zw <= -1.5 and wick_up_range >= 0.25:
                return max(-4.0, min(4.0, min(3.5, abs(zw) * wick_up_range * math.sqrt(vol_w))))
            return 0.0

        vwap_wick_rej_60 = _vwap_wick_rej(60)
        vwap_wick_rej_240 = _vwap_wick_rej(240)
        market_regime = classify_market_regime(
            sigma_1m_bps=sigma_1m * 10000.0,
            vol_ratio=vol_ratio,
            fast_vol_ratio=fast_vol_ratio,
            er_15m=er_15m,
            range_15m_bps=range_15m_bps,
            atr15_bps=atr15_bps,
            ret_1m_z=ret_1m_z,
            bar_range_sigma_ratio=bar_range_sigma_ratio,
        )

        return FeatureVector(
            ts_ms=now_ms,
            epoch=epoch,
            tau_sec=round(tau_sec, 2),
            tau_min=round(tau_min, 4),
            spot_price=spot_px,
            active_strike=active_strike,
            z_dist=round(z_dist, 6),
            sigma_1m=round(sigma_1m, 8),
            sigma_lagged=round(sigma_lagged, 8),
            vol_ratio=round(vol_ratio, 4),
            atr15_bps=round(atr15_bps, 4),
            er_15m=round(er_15m, 4),
            range_15m_bps=round(range_15m_bps, 4),
            strike_dist_usd=round(strike_dist_usd, 4),
            mtf_score=mtf_score,
            mtf_1m=mtf_1m,
            mtf_5m=mtf_5m,
            mtf_15m=mtf_15m,
            vol_zscore=round(vol_zscore, 4),
            cvd_zscore_15s=round(cvd_zscore_15s, 4),
            cvd_zscore_60s=round(cvd_zscore_60s, 4),
            cvd_300s=round(cvd_300s, 4),
            obi_blended=round(obi_blended, 4),
            lead_lag_10s=binance.lead_lag_10s,
            lead_lag_z=round(lead_lag_z, 4),
            basis_bps=round(binance.basis_bps, 4),
            wick_rejection_up=round(wick_up, 4),
            wick_rejection_down=round(wick_down, 4),
            body_ratio=round(body_ratio, 4),
            wick_up_range=round(wick_up_range, 4),
            wick_down_range=round(wick_down_range, 4),
            bar_range_sigma_ratio=round(bar_range_sigma_ratio, 4),
            spread_pct=round(spread_pct, 6),
            utc_hour=utc_hour,
            idx_minus_spot_z=round(idx_minus_spot_z, 4),
            fut_minus_spot_z=round(fut_minus_spot_z, 4),
            basis_dev_60m=round(basis_dev_60m, 4),
            d_basis_1m=round(d_basis_1m, 4),
            d_basis_3m=round(d_basis_3m, 4),
            fut_lead_1m=round(fut_lead_1m, 4),
            fut_lead_3m=round(fut_lead_3m, 4),
            idx_lead_1m=round(idx_lead_1m, 4),
            ret_1m_z=round(ret_1m_z, 4),
            ret_2m_z=round(ret_2m_z, 4),
            ret_3m_z=round(ret_3m_z, 4),
            ret_5m_z=round(ret_5m_z, 4),
            ret_10m_z=round(ret_10m_z, 4),
            ret_15m_z=round(ret_15m_z, 4),
            ret_30m_z=round(ret_30m_z, 4),
            spot_ntvi_1m=round(spot_ntvi_1m, 4),
            spot_ntvi_3m=round(spot_ntvi_3m, 4),
            fut_ntvi_1m=round(fut_ntvi_1m, 4),
            fut_ntvi_3m=round(fut_ntvi_3m, 4),
            fut_ntvi_5m=round(fut_ntvi_5m, 4),
            fut_ntvi_15m=round(fut_ntvi_15m, 4),
            fut_cvd_z1m=round(fut_cvd_z1m, 4),
            fut_cvd_z3m=round(fut_cvd_z3m, 4),
            fut_vol_mult=round(fut_vol_mult, 4),
            clv_1m=round(clv_1m, 4),
            fut_clv_1m=round(fut_clv_1m, 4),
            wick_asym=round(wick_asym, 4),
            vwap_z15m=round(vwap_z15m, 4),
            fast_vol_ratio=round(fast_vol_ratio, 4),
            range3_sigma=round(range3_sigma, 4),
            obi_top20_blended=round(obi_top20_blended, 4),
            basis_vel_5s=round(basis_vel_5s, 4),
            basis_vel_15s=round(basis_vel_15s, 4),
            basis_vel_60s=round(basis_vel_60s, 4),
            cvd_spot_fut_div=round(cvd_spot_fut_div, 4),
            taker_burst_15s=round(taker_burst_15s, 4),
            vwap_wick_rej_60=round(vwap_wick_rej_60, 4),
            vwap_wick_rej_240=round(vwap_wick_rej_240, 4),
            market_regime=market_regime,
            is_valid=True,
        )
