from __future__ import annotations

from copy import deepcopy

import pytest

from app.models import BinanceSnapshot, KlineBar
from app.quant.features import FeatureExtractor
from app.quant.probability import ProbabilityModel


def _make_bars(start_ms: int, count: int, step_ms: int, base_px: float, drift: float) -> list[KlineBar]:
    bars: list[KlineBar] = []
    px = base_px
    for i in range(count):
        o = px
        c = px + drift
        h = max(o, c) + 8.0
        l = min(o, c) - 8.0
        open_ms = start_ms + i * step_ms
        bars.append(
            KlineBar(
                open_time_ms=open_ms,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=120.0 + (i % 5) * 10.0,
                close_time_ms=open_ms + step_ms - 1,
                taker_buy_base_vol=75.0 if drift > 0 else 45.0,
                is_closed=True,
            )
        )
        px = c
    return bars


def test_feature_extractor_and_probability_strictly_causal() -> None:
    epoch = 1764600000
    now_sec = float(epoch + 120)
    now_ms = int(now_sec * 1000)

    k1_hist = _make_bars(epoch * 1000 - 100 * 60_000, 102, 60_000, 60000.0, 4.0)
    k5_hist = _make_bars(epoch * 1000 - 30 * 300_000, 31, 300_000, 59500.0, 20.0)
    k15_hist = _make_bars(epoch * 1000 - 30 * 900_000, 31, 900_000, 59000.0, 40.0)

    strike = k1_hist[-2].open  # bar at epoch
    spot_px = k1_hist[-1].close  # bar at epoch+60..120

    snap_clean = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=spot_px,
        futures_mark=spot_px + 5.0,
        binance_index=spot_px,
        cvd_15s=12.0,
        cvd_60s=30.0,
        spot_obi5=0.25,
        fut_obi5=0.35,
        klines_1m=deepcopy(k1_hist),
        klines_5m=deepcopy(k5_hist),
        klines_15m=deepcopy(k15_hist),
    )

    # Append/mutate future bars (> now_ms) AND overwrite current unclosed 5m/15m future closes
    k1_future = deepcopy(k1_hist) + _make_bars(now_ms, 10, 60_000, spot_px, -150.0)
    k5_future = deepcopy(k5_hist)
    k5_future[-1] = k5_future[-1].model_copy(update={"close": 45000.0, "volume": 99999.0})
    k15_future = deepcopy(k15_hist)
    k15_future[-1] = k15_future[-1].model_copy(update={"close": 45000.0, "volume": 99999.0})

    snap_mutated = snap_clean.model_copy(
        update={
            "klines_1m": k1_future,
            "klines_5m": k5_future,
            "klines_15m": k15_future,
        }
    )

    ext = FeatureExtractor()
    prob = ProbabilityModel()

    fv_clean = ext.compute(snap_clean, strike=strike, now_sec=now_sec)
    fv_mutated = ext.compute(snap_mutated, strike=strike, now_sec=now_sec)

    assert fv_clean.is_valid is True
    assert fv_clean.model_dump() == fv_mutated.model_dump()

    p_clean = prob.predict(fv_clean)
    p_mutated = prob.predict(fv_mutated)
    assert p_clean.model_dump() == p_mutated.model_dump()


def test_mtf_bullish_and_wick_ratios() -> None:
    epoch = 1764600000
    now_sec = float(epoch + 180)
    k1 = _make_bars(epoch * 1000 - 80 * 60_000, 83, 60_000, 60000.0, 6.0)
    # Give latest bar a huge lower wick (bullish rejection)
    last = k1[-1]
    k1[-1] = last.model_copy(
        update={"open": 60480.0, "close": 60490.0, "low": 60420.0, "high": 60495.0}
    )
    k5 = _make_bars(epoch * 1000 - 30 * 300_000, 30, 300_000, 59500.0, 25.0)
    k15 = _make_bars(epoch * 1000 - 30 * 900_000, 30, 900_000, 59000.0, 45.0)

    snap = BinanceSnapshot(
        ts_ms=int(now_sec * 1000),
        spot_price=60490.0,
        futures_mark=60495.0,
        binance_index=60490.0,
        klines_1m=k1,
        klines_5m=k5,
        klines_15m=k15,
    )
    fv = FeatureExtractor().compute(snap, strike=60400.0, now_sec=now_sec)
    assert fv.mtf_score == 3
    assert fv.wick_rejection_up == pytest.approx(6.0)
    assert fv.wick_rejection_down == pytest.approx(0.5)
    assert fv.sigma_1m >= 0.00025
    assert fv.strike_dist_usd == pytest.approx(90.0)
    assert fv.body_ratio == pytest.approx(10.0 / 75.0, rel=1e-3)
    assert fv.wick_up_range == pytest.approx(60.0 / 75.0, rel=1e-3)
    assert fv.wick_down_range == pytest.approx(5.0 / 75.0, rel=1e-3)
    assert fv.vol_ratio > 0.0
    assert fv.atr15_bps > 0.0
    assert 0.0 <= fv.er_15m <= 1.0


def test_doji_range_normalization_and_cvd15_fallback() -> None:
    epoch = 1764600000
    now_sec = float(epoch + 180)
    k1 = _make_bars(epoch * 1000 - 80 * 60_000, 83, 60_000, 60000.0, 12.0)
    # Near-doji bar with tiny $1.00 total range ($0.20 body, $0.60 lower wick)
    k1[-1] = k1[-1].model_copy(
        update={
            "open": 60996.0,
            "close": 60996.2,
            "low": 60995.4,
            "high": 60996.4,
            "volume": 100.0,
            "taker_buy_base_vol": 70.0,
        }
    )
    k5 = _make_bars(epoch * 1000 - 30 * 300_000, 30, 300_000, 59500.0, 25.0)
    k15 = _make_bars(epoch * 1000 - 30 * 900_000, 30, 900_000, 59000.0, 45.0)
    snap = BinanceSnapshot(
        ts_ms=int(now_sec * 1000),
        spot_price=60996.2,
        futures_mark=60996.2,
        binance_index=60996.2,
        klines_1m=k1,
        klines_5m=k5,
        klines_15m=k15,
    )
    fv = FeatureExtractor().compute(snap, strike=60950.0, now_sec=now_sec)
    assert fv.body_ratio == pytest.approx(0.20, rel=1e-3)
    assert fv.bar_range_sigma_ratio < 0.5
    # Standardized 0.50 fallback: cvd_15s = 0.50 * delta, scale_15s = 0.50 * scale_60s -> equal z-scores
    assert fv.cvd_zscore_15s == pytest.approx(fv.cvd_zscore_60s, rel=1e-3)


def test_probability_model_nonnegative_mtf_and_live_priors() -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    n = 300
    z_logit = rng.normal(0.0, 1.5, size=n)
    z_tau = z_logit * 0.95 + rng.normal(0.0, 0.1, size=n)
    # Construct collinear negative-residual synthetic MTF to verify constraint coef[2] >= 0.0
    mtf_norm = np.clip(0.5 * z_logit + rng.normal(0.0, 0.3, size=n), -1.0, 1.0)
    cvd_norm = rng.normal(0.0, 0.3, size=n)
    wick_diff = rng.normal(0.0, 0.2, size=n)
    obi = np.zeros(n)
    lead = np.zeros(n)
    X = np.column_stack([z_logit, z_tau, mtf_norm, cvd_norm, wick_diff, obi, lead])
    logits = 1.1 * z_logit - 0.3 * mtf_norm
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(np.int32)

    pm = ProbabilityModel().fit(X, y, C=0.25)
    assert pm.coef[2] >= 0.0
    assert pm.coef[5] == pytest.approx(0.08)
    assert pm.coef[6] == pytest.approx(0.05)


def test_bayes_multifeed_model_counter_chart_and_student_t5() -> None:
    from scipy.special import stdtr
    from app.config import get_settings
    from app.quant.probability import _student_t5_cdf
    from app.quant.signals import _ai_direction

    for x in (-2.5, -0.7, 0.0, 0.7, 2.5):
        assert _student_t5_cdf(x) == pytest.approx(float(stdtr(5, x)), abs=1e-6)

    epoch = 1764600000
    now_sec = float(epoch + 60)  # tau = 240s (m=1)
    now_ms = int(now_sec * 1000)
    k1_hist = _make_bars(epoch * 1000 - 100 * 60_000, 101, 60_000, 60000.0, 3.0)
    # Last bar closes slightly below strike (-$3) while Futures & Index spike strongly above Strike
    strike = 60303.0
    k1_hist[-1] = k1_hist[-1].model_copy(update={"close": 60300.0, "volume": 50.0, "taker_buy_base_vol": 20.0})
    f1_hist = deepcopy(k1_hist)
    f1_hist[-1] = f1_hist[-1].model_copy(update={"close": 60380.0, "high": 60385.0, "volume": 500.0, "taker_buy_base_vol": 460.0})
    i1_hist = deepcopy(k1_hist)
    i1_hist[-1] = i1_hist[-1].model_copy(update={"close": 60360.0})

    snap_clean = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=60300.0,
        futures_mark=60380.0,
        binance_index=60360.0,
        cvd_15s=25.0,
        cvd_60s=80.0,
        spot_obi5=0.4,
        fut_obi5=0.7,
        lead_lag_10s=0.0012,
        klines_1m=deepcopy(k1_hist),
        fut_klines_1m=deepcopy(f1_hist),
        index_klines_1m=deepcopy(i1_hist),
    )
    snap_future = snap_clean.model_copy(
        update={
            "fut_klines_1m": deepcopy(f1_hist) + _make_bars(now_ms, 5, 60_000, 60380.0, -500.0),
            "index_klines_1m": deepcopy(i1_hist) + _make_bars(now_ms, 5, 60_000, 60360.0, -500.0),
        }
    )

    ext = FeatureExtractor()
    fv_clean = ext.compute(snap_clean, strike=strike, now_sec=now_sec)
    fv_future = ext.compute(snap_future, strike=strike, now_sec=now_sec)
    assert fv_clean.model_dump() == fv_future.model_dump()
    assert fv_clean.z_dist < 0  # Raw chart spot < strike!

    weights_path = get_settings().model_artifact_path
    if weights_path.exists():
        pm = ProbabilityModel(weights_path=weights_path)
        est = pm.predict(fv_clean)
        assert est.chart_dir == "DOWN"
        assert est.p_cal_up > 0.50
        assert est.ai_dir == "UP"
        assert est.counter_chart is True
        assert _ai_direction(fv_clean, est) == "UP"
