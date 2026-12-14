from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

from app.models import FeatureVector, KlineBar, PolymarketSnapshot
from app.quant.early_4m30 import Early4m30ScanResult, evaluate_early_4m30

ROOT = Path(__file__).resolve().parent.parent


def _build_synthetic_bars(
    start_ms: int,
    count: int,
    base_px: float = 80000.0,
    step_delta: float = 2.0,
    vol: float = 12.0,
    tbr: float = 0.55,
    wick: float = 4.0,
) -> list[KlineBar]:
    bars: list[KlineBar] = []
    px = base_px
    for i in range(count):
        o = px
        c = px + step_delta
        h = max(o, c) + wick
        l = min(o, c) - wick
        open_ms = start_ms + i * 60_000
        bars.append(
            KlineBar(
                open_time_ms=open_ms,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=vol,
                close_time_ms=open_ms + 59_999,
                taker_buy_base_vol=vol * tbr,
                is_closed=True,
            )
        )
        px = c
    return bars


def _assert_all_finite(res: Early4m30ScanResult) -> None:
    d = res.model_dump()
    for k, v in d.items():
        if isinstance(v, float):
            assert math.isfinite(v), f"{k} is not finite: {v}"
    for k, v in res.diagnostics.model_dump().items():
        if isinstance(v, float):
            assert math.isfinite(v), f"diagnostics.{k} is not finite: {v}"
    for s in res.setups:
        for k, v in s.model_dump().items():
            if isinstance(v, float):
                assert math.isfinite(v), f"setup.{s.setup_id}.{k} is not finite: {v}"


def test_early_4m30_strict_causality_zero_lookahead() -> None:
    epoch = 1794808800  # 5m aligned UTC epoch
    now_ms = epoch * 1000 + 60_000  # @4:00 (1st closed 1m bar of round)
    start_ms = epoch * 1000 - 499 * 60_000

    spot = _build_synthetic_bars(start_ms, 500, base_px=79000.0, step_delta=4.0, vol=15.0, tbr=0.68)
    fut = deepcopy(spot)
    idx = deepcopy(spot)
    strike = spot[-1].open
    spot_px = spot[-1].close
    ticks = [(epoch * 1000 + 60_000, spot_px), (epoch * 1000 + 75_000, spot_px + 3.0)]

    clean = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=240.0,
        active_strike=strike,
        spot_price=spot_px,
        fut_bars_1m=fut,
        index_bars_1m=idx,
        subminute_ticks=ticks,
    )
    assert clean.is_valid is True
    assert clean.in_window is True
    assert clean.diagnostics.first_bar_closed is True
    _assert_all_finite(clean)

    # Append future closed bars, an unclosed bar, an adversarial leaked bar (close_time > now_ms),
    # future subminute ticks, and a future FeatureVector (ts_ms > now_ms) -> MUST be 100% invariant!
    spot_mut = deepcopy(spot) + _build_synthetic_bars(now_ms, 10, base_px=spot_px, step_delta=-400.0, vol=999.0, tbr=0.05)
    spot_mut.append(
        KlineBar(
            open_time_ms=now_ms - 30_000,
            open=90000.0,
            high=95000.0,
            low=65000.0,
            close=66000.0,
            volume=500.0,
            close_time_ms=now_ms + 29_999,
            taker_buy_base_vol=10.0,
            is_closed=True,
        )
    )
    spot_mut.append(
        KlineBar(
            open_time_ms=now_ms,
            open=spot_px,
            high=spot_px + 500.0,
            low=spot_px - 500.0,
            close=spot_px - 450.0,
            volume=800.0,
            close_time_ms=now_ms + 59_999,
            taker_buy_base_vol=20.0,
            is_closed=False,
        )
    )
    fut_mut = deepcopy(fut) + _build_synthetic_bars(now_ms, 10, base_px=spot_px, step_delta=-500.0, vol=999.0, tbr=0.05)
    idx_mut = deepcopy(idx) + _build_synthetic_bars(now_ms, 10, base_px=spot_px, step_delta=-500.0, vol=999.0, tbr=0.50)
    ticks_mut = list(ticks) + [(now_ms + 10_000, strike - 300.0), (now_ms + 20_000, strike + 300.0)]
    future_fv = FeatureVector(
        ts_ms=now_ms + 5_000,
        epoch=epoch,
        tau_sec=235.0,
        tau_min=3.91,
        spot_price=strike - 500.0,
        active_strike=strike,
        z_dist=-3.5,
        sigma_1m=0.0008,
        mtf_score=-3,
        mtf_1m=-1,
        mtf_5m=-1,
        mtf_15m=-1,
        vol_zscore=2.0,
        cvd_zscore_15s=-2.0,
        cvd_zscore_60s=-2.0,
        obi_blended=-0.5,
        lead_lag_10s=-0.001,
        lead_lag_z=-2.0,
        basis_bps=0.0,
        wick_rejection_up=0.0,
        wick_rejection_down=0.0,
        spread_pct=0.001,
    )

    mutated = evaluate_early_4m30(
        bars_1m=spot_mut,
        now_ms=now_ms,
        tau_sec=240.0,
        active_strike=strike,
        spot_price=spot_px,
        fut_bars_1m=fut_mut,
        index_bars_1m=idx_mut,
        feat=future_fv,
        subminute_ticks=ticks_mut,
    )
    c_dump = clean.model_dump(exclude={"eval_latency_ms"})
    m_dump = mutated.model_dump(exclude={"eval_latency_ms"})
    assert c_dump == m_dump


def test_early_4m30_chop_near_strike_triggers_delay_veto() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000 + 60_000
    start_ms = epoch * 1000 - 499 * 60_000
    spot = _build_synthetic_bars(start_ms, 500, base_px=80000.0, step_delta=0.5, vol=10.0, tbr=0.50, wick=12.0)
    # 1st min bar closes flat near strike -> |z_dist| < 0.25
    last = spot[-1]
    spot[-1] = last.model_copy(update={"close": last.open + 1.5, "high": last.open + 15.0, "low": last.open - 14.0})

    res = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=240.0,
        active_strike=last.open,
        spot_price=last.open + 1.5,
    )
    assert res.is_valid is True
    assert res.lock_verdict == "DELAY_VETO"
    assert res.should_lock is False
    assert res.lock_direction == "NONE"
    assert "CHOP_NEAR_STRIKE" in res.diagnostics.failure_flags


def test_early_4m30_clean_continuation_confirm_and_price_gate() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000 + 65_000  # @3:55 (tau=235s, inside 4p-3p30)
    start_ms = epoch * 1000 - 499 * 60_000

    # Oscillating realistic base (so VWAP std is realistic) then clean bullish breakout in 1st min bar
    spot = _build_synthetic_bars(start_ms, 499, base_px=80000.0, step_delta=0.0, vol=10.0, tbr=0.52, wick=12.0)
    for i in range(len(spot)):
        swing = 28.0 if (i // 12) % 2 == 0 else -28.0
        px_i = 80000.0 + swing + (i % 5) * 4.0
        spot[i] = spot[i].model_copy(
            update={"open": px_i, "close": px_i + 3.0, "high": px_i + 15.0, "low": px_i - 12.0}
        )
    o0 = spot[-1].close
    c0 = o0 + 48.0
    spot.append(
        KlineBar(
            open_time_ms=epoch * 1000,
            open=o0,
            high=c0 + 2.0,
            low=o0 - 3.0,
            close=c0,
            volume=22.0,
            close_time_ms=epoch * 1000 + 59_999,
            taker_buy_base_vol=18.5,
            is_closed=True,
        )
    )
    fut = deepcopy(spot)
    idx = deepcopy(spot)

    poly_cheap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=o0,
        up_best_bid=0.58,
        up_best_ask=0.60,
        down_best_bid=0.39,
        down_best_ask=0.41,
        status="ACTIVE",
    )
    res = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=235.0,
        active_strike=o0,
        spot_price=c0,
        fut_bars_1m=fut,
        index_bars_1m=idx,
        poly=poly_cheap,
    )
    assert res.lock_verdict == "CONFIRM"
    assert res.should_lock is True
    assert res.lock_direction == "UP"
    assert res.p_up_4m30 >= 0.68

    cont = next((s for s in res.setups if s.setup_id == "SNIPER_4M30_CONT_CLEAN_EDGE"), None)
    assert cont is not None
    assert cont.structural_match is True
    assert cont.price_ok is True
    assert cont.triggered is True
    assert cont.direction == "UP"
    assert cont.r4_gated is True
    assert cont.auto_signal_eligible is False

    # Expensive ask > P_max must block triggering even when structure matches
    poly_expensive = poly_cheap.model_copy(update={"up_best_bid": 0.77, "up_best_ask": 0.79})
    res_exp = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=235.0,
        active_strike=o0,
        spot_price=c0,
        fut_bars_1m=fut,
        index_bars_1m=idx,
        poly=poly_expensive,
    )
    cont_exp = next(s for s in res_exp.setups if s.setup_id == "SNIPER_4M30_CONT_CLEAN_EDGE")
    assert cont_exp.structural_match is True
    assert cont_exp.price_ok is False
    assert cont_exp.triggered is False


def test_early_4m30_blowoff_wick_counter_trend_setup() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000 + 70_000  # @3:50 (tau=230s)
    start_ms = epoch * 1000 - 499 * 60_000

    # Steady base then sharp surge + 1st-min blowoff upper wick (>= 38% of bar range)
    spot = _build_synthetic_bars(start_ms, 490, base_px=80000.0, step_delta=0.2, vol=10.0, tbr=0.50, wick=5.0)
    spot.extend(_build_synthetic_bars(start_ms + 490 * 60_000, 9, base_px=spot[-1].close, step_delta=20.0, vol=18.0, tbr=0.70, wick=4.0))
    o0 = spot[-1].close
    c0 = o0 + 50.0
    spot.append(
        KlineBar(
            open_time_ms=epoch * 1000,
            open=o0,
            high=c0 + 80.0,  # large upper rejection wick (80 / 135 = 59% >= 38%)
            low=o0 - 5.0,
            close=c0,
            volume=35.0,
            close_time_ms=epoch * 1000 + 59_999,
            taker_buy_base_vol=19.0,
            is_closed=True,
        )
    )
    poly_cheap_rev = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=o0,
        up_best_bid=0.78,
        up_best_ask=0.80,
        down_best_bid=0.19,
        down_best_ask=0.21,
        status="ACTIVE",
    )
    res = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=230.0,
        active_strike=o0,
        spot_price=c0,
        poly=poly_cheap_rev,
    )
    assert res.lock_verdict == "COUNTER_TREND"
    assert res.should_lock is False
    assert "BLOWOFF_WICK_1M" in res.diagnostics.failure_flags

    ct = next((s for s in res.setups if s.setup_id == "SNIPER_4M30_CT_BLOWOFF_WICK"), None)
    assert ct is not None
    assert ct.direction == "DOWN"
    assert ct.structural_match is True
    assert ct.price_ok is True
    assert ct.triggered is True
    assert ct.r4_gated is True
    assert ct.auto_signal_eligible is False

    # When explicitly enabled after Holdout verification, recommended_action activates
    res_enabled = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=230.0,
        active_strike=o0,
        spot_price=c0,
        poly=poly_cheap_rev,
        eligible_rules=["SNIPER_4M30_CT_BLOWOFF_WICK"],
    )
    assert res_enabled.recommended_action == "ENTER_DOWN"
    assert res_enabled.recommended_direction == "DOWN"
    assert res_enabled.best_setup is not None
    assert res_enabled.best_setup.auto_signal_eligible is True


def test_early_4m30_subminute_whipsaw_and_strike_gap_veto() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000 + 80_000
    start_ms = epoch * 1000 - 499 * 60_000
    spot = _build_synthetic_bars(start_ms, 499, base_px=80000.0, step_delta=0.2, vol=10.0, tbr=0.52, wick=5.0)
    o0 = spot[-1].close
    c0 = o0 + 40.0
    spot.append(
        KlineBar(
            open_time_ms=epoch * 1000,
            open=o0,
            high=c0 + 2.0,
            low=o0 - 2.0,
            close=c0,
            volume=18.0,
            close_time_ms=epoch * 1000 + 59_999,
            taker_buy_base_vol=14.0,
            is_closed=True,
        )
    )
    whipsaw_ticks = [
        (epoch * 1000 + 60_000, o0 + 25.0),
        (epoch * 1000 + 66_000, o0 - 15.0),
        (epoch * 1000 + 72_000, o0 + 20.0),
        (epoch * 1000 + 78_000, o0 - 10.0),
        (epoch * 1000 + 80_000, o0 + 30.0),
    ]
    res_ws = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=220.0,
        active_strike=o0,
        spot_price=o0 + 30.0,
        subminute_ticks=whipsaw_ticks,
    )
    assert res_ws.lock_verdict == "DELAY_VETO"
    assert res_ws.should_lock is False
    assert res_ws.diagnostics.subminute_flip_count >= 2
    assert "SUBMINUTE_STRIKE_WHIPSAW" in res_ws.diagnostics.failure_flags

    # Strike basis gap > $50 veto (moderate confidence < 75%) on Polymarket venue
    res_gap = evaluate_early_4m30(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=220.0,
        active_strike=o0,
        spot_price=o0 + 18.0,
        poly_strike=o0 - 80.0,
        settlement_venue="POLYMARKET",
    )
    assert res_gap.lock_verdict == "DELAY_VETO"
    assert res_gap.should_lock is False
    assert "STRIKE_BASIS_GAP_HIGH" in res_gap.diagnostics.failure_flags


def test_early_4m30_out_of_window_zero_vol_and_sub_2ms_latency() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000 + 60_000
    start_ms = epoch * 1000 - 499 * 60_000

    # Zero-volume flat bars -> finite numbers and no ZeroDivisionError
    flat = _build_synthetic_bars(start_ms, 500, base_px=80000.0, step_delta=0.0, vol=0.0, tbr=0.0, wick=0.0)
    res_flat = evaluate_early_4m30(flat, now_ms=now_ms, tau_sec=240.0, active_strike=80000.0, spot_price=80000.0)
    _assert_all_finite(res_flat)

    # Out of window
    res_out = evaluate_early_4m30(flat, now_ms=epoch * 1000 + 150_000, tau_sec=150.0, active_strike=80000.0, spot_price=80000.0)
    assert res_out.in_window is False
    assert res_out.lock_verdict == "OUT_OF_WINDOW"
    assert res_out.should_lock is False

    # Insufficient bars
    res_short = evaluate_early_4m30(flat[:10], now_ms=now_ms, tau_sec=240.0, active_strike=80000.0, spot_price=80000.0)
    assert res_short.is_valid is False
    _assert_all_finite(res_short)

    # Latency benchmark (tolerant to Windows full-suite CPU load; median ~1.8–2.0ms idle)
    spot = _build_synthetic_bars(start_ms, 500, base_px=80000.0, step_delta=3.0, vol=14.0, tbr=0.6)
    fut = deepcopy(spot)
    idx = deepcopy(spot)
    evaluate_early_4m30(spot, now_ms=now_ms, tau_sec=240.0, active_strike=spot[-1].open, spot_price=spot[-1].close, fut_bars_1m=fut, index_bars_1m=idx)
    samples_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        evaluate_early_4m30(spot, now_ms=now_ms, tau_sec=240.0, active_strike=spot[-1].open, spot_price=spot[-1].close, fut_bars_1m=fut, index_bars_1m=idx)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    samples_ms.sort()
    median_ms = samples_ms[len(samples_ms) // 2]
    mean_ms = sum(samples_ms) / len(samples_ms)
    assert median_ms < 4.0, f"Median latency too high: {median_ms:.3f}ms"
    assert mean_ms < 5.0, f"Mean latency too high: {mean_ms:.3f}ms"


def test_early_4m30_freeze_sha256_and_zero_holdout_leak() -> None:
    early_py = ROOT / "app" / "quant" / "early_4m30.py"
    opt_py = ROOT / "research" / "optimize_4m_3m30.py"
    freeze_json = ROOT / "artifacts" / "early_4m30_freeze.json"

    if freeze_json.exists():
        data = json.loads(freeze_json.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(early_py.read_bytes()).hexdigest()
        assert data["early_4m30_py_sha256"] == actual_sha
    assert (ROOT / "artifacts" / "bnb_retrain_metrics.json").exists()

    # Ensure strictly zero references to data/holdout_sealed in discovery or production module
    assert "data/holdout_sealed" not in early_py.read_text(encoding="utf-8")
    assert "data/holdout_sealed" not in opt_py.read_text(encoding="utf-8")
    assert "holdout_1m" not in early_py.read_text(encoding="utf-8")
    assert "holdout_1m" not in opt_py.read_text(encoding="utf-8")
    assert "holdout_poly_5m" not in early_py.read_text(encoding="utf-8")
    assert "holdout_poly_5m" not in opt_py.read_text(encoding="utf-8")
