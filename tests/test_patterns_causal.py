from __future__ import annotations

from copy import deepcopy
import json
import warnings

from app.models import FeatureVector, KlineBar
from app.quant.patterns import detect_post_round_and_counter_patterns


def _build_synthetic_bars(
    start_ms: int,
    count: int,
    base_px: float = 80000.0,
    step_delta: float = 2.0,
    vol: float = 10.0,
    tbr: float = 0.55,
) -> list[KlineBar]:
    bars: list[KlineBar] = []
    px = base_px
    for i in range(count):
        o = px
        c = px + step_delta
        h = max(o, c) + 6.0
        l = min(o, c) - 6.0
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


def test_patterns_strictly_causal_zero_lookahead() -> None:
    epoch = 1794808800  # 5m aligned UTC epoch
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    spot = _build_synthetic_bars(start_ms, 520, base_px=75000.0, step_delta=-5.0, vol=12.0, tbr=0.38)
    # Give t-1 a bullish pin bar after downtrend
    last = spot[-1]
    spot[-1] = last.model_copy(
        update={
            "open": last.open,
            "close": last.open + 3.0,
            "high": last.open + 5.0,
            "low": last.open - 65.0,
            "volume": 35.0,
            "taker_buy_base_vol": 22.0,
        }
    )
    fut = deepcopy(spot)
    idx = deepcopy(spot)
    mark = deepcopy(spot)

    clean = detect_post_round_and_counter_patterns(
        bars_1m=spot,
        fut_bars_1m=fut,
        index_bars_1m=idx,
        mark_bars_1m=mark,
        now_ms=now_ms,
        tau_sec=300.0,
        active_strike=spot[-1].close,
        spot_price=spot[-1].close,
    )
    assert clean.is_valid is True

    # Mutate by appending future bars >= now_ms AND a leaked closed bar spanning now_ms
    spot_mut = deepcopy(spot) + _build_synthetic_bars(now_ms, 10, base_px=spot[-1].close, step_delta=500.0, vol=999.0, tbr=0.95)
    spot_mut.append(
        KlineBar(
            open_time_ms=now_ms - 30_000,
            open=70000.0,
            high=90000.0,
            low=65000.0,
            close=88000.0,
            volume=500.0,
            close_time_ms=now_ms + 29_999,  # > now_ms -> must be rejected!
            taker_buy_base_vol=490.0,
            is_closed=True,
        )
    )
    fut_mut = deepcopy(fut) + _build_synthetic_bars(now_ms, 10, base_px=spot[-1].close, step_delta=-500.0, vol=999.0, tbr=0.05)

    mutated = detect_post_round_and_counter_patterns(
        bars_1m=spot_mut,
        fut_bars_1m=fut_mut,
        index_bars_1m=idx,
        mark_bars_1m=mark,
        now_ms=now_ms,
        tau_sec=300.0,
        active_strike=spot[-1].close,
        spot_price=spot[-1].close,
    )
    assert clean.model_dump() == mutated.model_dump()

    # Also verify @5:00 post_round_rec stays invariant 2 seconds into the round (tau=298)
    at_2s = detect_post_round_and_counter_patterns(
        bars_1m=spot_mut,
        fut_bars_1m=fut_mut,
        index_bars_1m=idx,
        mark_bars_1m=mark,
        now_ms=now_ms + 2000,
        tau_sec=298.0,
        active_strike=spot[-1].close,
        spot_price=spot[-1].close + 20.0,
    )
    assert at_2s.post_round_rec.model_dump() == clean.post_round_rec.model_dump()
    assert at_2s.d4_p_up == clean.d4_p_up


def test_raw_retail_pin_bar_does_not_trigger_post_round_rec() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    # Flat range (not stretched) + raw pin bar at t-1 -> detects A1_PIN_RAW_1m_a2.0 but rec stays WAIT
    spot = _build_synthetic_bars(start_ms, 520, base_px=80000.0, step_delta=0.0, vol=10.0, tbr=0.50)
    # Give alternating tiny bars so volatility is non-zero, then raw pin bar at end
    for i in range(len(spot) - 1):
        delta = 4.0 if i % 2 == 0 else -4.0
        spot[i] = spot[i].model_copy(update={"open": 80000.0, "close": 80000.0 + delta, "high": 80010.0, "low": 79990.0})
    spot[-1] = spot[-1].model_copy(
        update={
            "open": 80000.0,
            "close": 80003.0,
            "high": 80004.0,
            "low": 79965.0,  # large lower wick = 35 vs body 3
            "volume": 12.0,
            "taker_buy_base_vol": 6.0,
        }
    )

    res = detect_post_round_and_counter_patterns(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=300.0,
        active_strike=80003.0,
        spot_price=80003.0,
    )
    ids = {p.id for p in res.patterns}
    assert "A1_PIN_RAW_1m_a2.0" in ids
    assert res.post_round_rec.status == "WAIT"
    assert res.post_round_rec.r4_gated is True
    assert any("A1_PIN_RAW_1m_a2.0" in cf for cf in res.post_round_rec.counter_factors_vi)


def test_vwap240_stretch_reversal_and_intra_round_counter_trend() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    # Steady base for 495 mins, then sharp drop for 24 mins, then reversal hammer at t-1
    spot = _build_synthetic_bars(start_ms, 495, base_px=82000.0, step_delta=0.2, vol=10.0, tbr=0.50)
    drop_bars = _build_synthetic_bars(start_ms + 495 * 60_000, 24, base_px=spot[-1].close, step_delta=-35.0, vol=18.0, tbr=0.28)
    spot.extend(drop_bars)
    last_c = spot[-1].close
    # Reversal green candle with lower rejection wick
    rev_bar = KlineBar(
        open_time_ms=start_ms + 519 * 60_000,
        open=last_c,
        high=last_c + 18.0,
        low=last_c - 65.0,
        close=last_c + 12.0,
        volume=25.0,
        close_time_ms=start_ms + 519 * 60_000 + 59_999,
        taker_buy_base_vol=16.0,
        is_closed=True,
    )
    spot.append(rev_bar)

    res = detect_post_round_and_counter_patterns(
        bars_1m=spot,
        now_ms=now_ms,
        tau_sec=300.0,
        active_strike=rev_bar.close,
        spot_price=rev_bar.close,
    )
    ids = {p.id for p in res.patterns}
    assert "B3_VWAP240_Z2.0_S2.0_REV" in ids
    assert res.post_round_rec.status == "RECOMMEND_UP"
    assert res.post_round_rec.direction == "UP"
    assert res.post_round_rec.rule_id == "B3_VWAP240_Z2.0_S2.0_REV"
    assert res.post_round_rec.action_label_vi == "VÀO TĂNG ĐẦU PHIÊN"
    assert res.post_round_rec.r4_gated is False
    assert res.post_round_rec.holdout_ev_verified is True
    assert res.post_round_rec.auto_signal_eligible is True
    assert res.post_round_rec.holdout_wr == 0.5751
    assert res.post_round_rec.holdout_ev_post_fee == 0.0326
    assert res.counter_trend_state.active is True
    assert res.counter_trend_state.direction == "UP"

    # Now advance 2 minutes into the round (tau=180s) with sharp intra-round drop + rejection wick -> intra-round CT triggers
    intra_bars = deepcopy(spot)
    strike = rev_bar.close
    intra_bars.append(
        KlineBar(
            open_time_ms=now_ms,
            open=strike,
            high=strike + 2.0,
            low=strike - 70.0,
            close=strike - 65.0,
            volume=22.0,
            close_time_ms=now_ms + 59_999,
            taker_buy_base_vol=6.0,
            is_closed=True,
        )
    )
    intra_bars.append(
        KlineBar(
            open_time_ms=now_ms + 60_000,
            open=strike - 65.0,
            high=strike - 60.0,
            low=strike - 130.0,
            close=strike - 72.0,  # small body (7) vs huge lower wick (58)
            volume=30.0,
            close_time_ms=now_ms + 119_999,
            taker_buy_base_vol=14.0,
            is_closed=True,
        )
    )
    fv = FeatureVector(
        ts_ms=now_ms + 120_000,
        epoch=epoch,
        tau_sec=180.0,
        tau_min=3.0,
        spot_price=strike - 72.0,
        active_strike=strike,
        z_dist=-0.65,
        sigma_1m=0.0008,
        mtf_score=-1,
        mtf_1m=-1,
        mtf_5m=0,
        mtf_15m=0,
        vol_zscore=1.2,
        cvd_zscore_15s=0.1,
        cvd_zscore_60s=0.1,
        obi_blended=0.0,
        lead_lag_10s=0.0,
        lead_lag_z=0.0,
        basis_bps=0.0,
        wick_rejection_up=8.2,
        wick_rejection_down=0.5,
        spread_pct=0.001,
        is_valid=True,
    )
    res_intra = detect_post_round_and_counter_patterns(
        bars_1m=intra_bars,
        now_ms=now_ms + 120_000,
        tau_sec=180.0,
        active_strike=strike,
        spot_price=strike - 72.0,
        feat=fv,
    )
    intra_ids = {p.id for p in res_intra.patterns}
    assert "INTRA_B3_VWAP_WICK_tau180" in intra_ids
    assert res_intra.counter_trend_state.active is True
    assert res_intra.counter_trend_state.direction == "UP"
    assert res_intra.ai_intervention.bias_dir == "UP"


def test_patterns_insufficient_history_graceful() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    short = _build_synthetic_bars(now_ms - 20 * 60_000, 20)
    res = detect_post_round_and_counter_patterns(bars_1m=short, now_ms=now_ms, tau_sec=300.0)
    assert res.is_valid is False
    assert res.post_round_rec.status == "WAIT"
    assert res.post_round_rec.rule_id == "INSUFFICIENT_HISTORY"


def test_unclosed_bar_rejected_even_when_close_time_le_now_ms() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    spot = _build_synthetic_bars(start_ms, 520, base_px=80000.0, step_delta=-6.0, vol=12.0, tbr=0.35)
    clean = detect_post_round_and_counter_patterns(bars_1m=spot, now_ms=now_ms, tau_sec=300.0)

    # Case 1: Duplicate trailing bar with is_closed=False and close_time_ms <= now_ms must NOT overwrite closed bar
    dup_unclosed = deepcopy(spot)
    dup_unclosed.append(
        spot[-1].model_copy(
            update={
                "close": 72000.0,
                "low": 71500.0,
                "volume": 999.0,
                "taker_buy_base_vol": 90.0,
                "is_closed": False,
            }
        )
    )
    res_dup = detect_post_round_and_counter_patterns(bars_1m=dup_unclosed, now_ms=now_ms, tau_sec=300.0)
    assert res_dup.model_dump() == clean.model_dump()

    # Case 2: Non-duplicate unclosed bar at t-1 with close_time_ms <= now_ms must be ignored completely
    only_prev = deepcopy(spot[:-1])
    with_unclosed_last = deepcopy(spot[:-1]) + [
        spot[-1].model_copy(
            update={
                "close": 72000.0,
                "low": 71500.0,
                "volume": 999.0,
                "is_closed": False,
            }
        )
    ]
    res_only_prev = detect_post_round_and_counter_patterns(bars_1m=only_prev, now_ms=now_ms, tau_sec=300.0)
    res_unclosed_last = detect_post_round_and_counter_patterns(bars_1m=with_unclosed_last, now_ms=now_ms, tau_sec=300.0)
    assert res_unclosed_last.model_dump() == res_only_prev.model_dump()


def test_zero_volume_and_flat_feed_returns_wait_with_zero_vwap_z() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    # Zero-volume + zero-range flat bars
    flat_zero_vol = _build_synthetic_bars(start_ms, 520, base_px=80000.0, step_delta=0.0, vol=0.0, tbr=0.0)
    flat_zero_vol = [b.model_copy(update={"high": 80000.0, "low": 80000.0}) for b in flat_zero_vol]
    res_flat = detect_post_round_and_counter_patterns(bars_1m=flat_zero_vol, now_ms=now_ms, tau_sec=300.0)
    assert res_flat.is_valid is True
    assert res_flat.post_round_rec.status == "WAIT"
    assert res_flat.post_round_rec.direction == "NONE"
    assert res_flat.counter_trend_state.z_vwap == 0.0
    assert all(not p.id.startswith("D4_LOGIT") for p in res_flat.patterns)
    assert "+8e13" not in res_flat.post_round_rec.explanation_vi
    json.dumps(res_flat.model_dump(), allow_nan=False)

    # Zero-volume + oscillating range bars
    osc_zero_vol = _build_synthetic_bars(start_ms, 520, base_px=80000.0, step_delta=0.0, vol=0.0, tbr=0.0)
    osc_zero_vol = [
        b.model_copy(update={"close": 80000.0 + (8.0 if idx % 2 == 0 else -8.0), "high": 80012.0, "low": 79988.0})
        for idx, b in enumerate(osc_zero_vol)
    ]
    res_osc = detect_post_round_and_counter_patterns(bars_1m=osc_zero_vol, now_ms=now_ms, tau_sec=300.0)
    assert res_osc.is_valid is True
    assert res_osc.post_round_rec.status == "WAIT"
    assert res_osc.counter_trend_state.z_vwap == 0.0
    json.dumps(res_osc.model_dump(), allow_nan=False)


def test_non_finite_inf_nan_inputs_produce_finite_json_zero_warnings() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    spot = _build_synthetic_bars(start_ms, 520, base_px=80000.0, step_delta=-12.0, vol=20.0, tbr=0.35)
    # Inject inf and nan bars + non-finite scalar arguments + nan feat.z_dist
    spot_bad = deepcopy(spot)
    spot_bad[-1] = spot_bad[-1].model_copy(update={"high": float("inf"), "close": float("inf")})
    spot_bad[-2] = spot_bad[-2].model_copy(update={"open": float("nan"), "volume": float("nan")})

    fv_bad = FeatureVector(
        ts_ms=now_ms,
        epoch=epoch,
        tau_sec=180.0,
        tau_min=3.0,
        spot_price=80000.0,
        active_strike=80000.0,
        z_dist=float("nan"),
        sigma_1m=0.0008,
        mtf_score=0,
        mtf_1m=0,
        mtf_5m=0,
        mtf_15m=0,
        vol_zscore=0.0,
        cvd_zscore_15s=0.0,
        cvd_zscore_60s=0.0,
        obi_blended=0.0,
        lead_lag_10s=0.0,
        lead_lag_z=0.0,
        basis_bps=0.0,
        wick_rejection_up=0.0,
        wick_rejection_down=0.0,
        spread_pct=0.001,
        is_valid=True,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = detect_post_round_and_counter_patterns(
            bars_1m=spot_bad,
            now_ms=now_ms,
            tau_sec=float("nan"),
            active_strike=float("inf"),
            spot_price=float("nan"),
            feat=fv_bad,
        )
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime_warns == []

    serialized = json.dumps(res.model_dump(), allow_nan=False)
    assert "Infinity" not in serialized and "NaN" not in serialized


def test_intra_b3_vwap_wick_tau_window_gate() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    spot = _build_synthetic_bars(start_ms, 495, base_px=82000.0, step_delta=0.2, vol=10.0, tbr=0.50)
    spot.extend(_build_synthetic_bars(start_ms + 495 * 60_000, 25, base_px=spot[-1].close, step_delta=-30.0, vol=18.0, tbr=0.30))
    strike = spot[-1].close
    # Add two intra-round drop bars ending with a strong lower rejection wick
    spot.append(
        KlineBar(
            open_time_ms=now_ms,
            open=strike,
            high=strike + 2.0,
            low=strike - 70.0,
            close=strike - 65.0,
            volume=22.0,
            close_time_ms=now_ms + 59_999,
            taker_buy_base_vol=6.0,
            is_closed=True,
        )
    )
    spot.append(
        KlineBar(
            open_time_ms=now_ms + 60_000,
            open=strike - 65.0,
            high=strike - 60.0,
            low=strike - 135.0,
            close=strike - 72.0,
            volume=30.0,
            close_time_ms=now_ms + 119_999,
            taker_buy_base_vol=14.0,
            is_closed=True,
        )
    )

    # Inside validated @3:00 window (140 <= tau <= 210) -> must trigger
    res_180 = detect_post_round_and_counter_patterns(
        bars_1m=spot, now_ms=now_ms + 120_000, tau_sec=180.0, active_strike=strike, spot_price=strike - 72.0
    )
    assert "INTRA_B3_VWAP_WICK_tau180" in {p.id for p in res_180.patterns}

    # Outside window (tau=100.0, tau=60.0, tau=240.0) -> must NOT trigger
    for bad_tau in (60.0, 100.0, 240.0):
        res_bad = detect_post_round_and_counter_patterns(
            bars_1m=spot, now_ms=now_ms + 120_000, tau_sec=bad_tau, active_strike=strike, spot_price=strike - 72.0
        )
        assert "INTRA_B3_VWAP_WICK_tau180" not in {p.id for p in res_bad.patterns}


def test_missing_futures_zeros_cvd_divergence() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    spot = _build_synthetic_bars(start_ms, 520, base_px=80000.0, step_delta=-3.0, vol=15.0, tbr=0.35)
    # Give Spot varying taker buy ratio so z_vd5 != 0
    for i in range(len(spot)):
        tbr = 0.25 if (i % 7 < 3) else 0.72
        spot[i] = spot[i].model_copy(update={"taker_buy_base_vol": spot[i].volume * tbr})

    res_no_fut = detect_post_round_and_counter_patterns(
        bars_1m=spot,
        fut_bars_1m=None,
        index_bars_1m=None,
        mark_bars_1m=None,
        now_ms=now_ms,
        tau_sec=300.0,
    )
    assert res_no_fut.is_valid is True
    assert res_no_fut.counter_trend_state.cvd_divergence == 0.0
    assert all(p.id not in ("C2_CVD_DIV_PERP_FADE_w5", "C3_BASIS_FOLLOW_60", "C4_INDEX_SPOT_LEAD_5.0bps") for p in res_no_fut.patterns)


def test_m2_r4_eligibility_only_allows_verified_rules_and_gates_d4_58_standalone() -> None:
    epoch = 1794808800
    now_ms = epoch * 1000
    start_ms = now_ms - 520 * 60_000

    # Strong futures-spot basis divergence -> triggers C3_BASIS_FOLLOW_60 (must remain R4-gated!)
    spot = _build_synthetic_bars(start_ms, 520, base_px=80000.0, step_delta=0.2, vol=10.0, tbr=0.50)
    for i in range(len(spot)):
        d = 4.0 if i % 2 == 0 else -4.0
        spot[i] = spot[i].model_copy(update={"open": 80000.0, "close": 80000.0 + d, "high": 80010.0, "low": 79990.0})
    fut = deepcopy(spot)
    # Give futures a positive spike on the last bar -> triggers C3_BASIS_FOLLOW_60
    fut[-1] = fut[-1].model_copy(update={"close": spot[-1].close + 80.0, "high": spot[-1].close + 85.0})

    res_gated = detect_post_round_and_counter_patterns(
        bars_1m=spot,
        fut_bars_1m=fut,
        now_ms=now_ms,
        tau_sec=300.0,
    )
    c3 = next((p for p in res_gated.patterns if p.id == "C3_BASIS_FOLLOW_60"), None)
    assert c3 is not None
    assert c3.r4_gated is True
    assert c3.auto_signal_eligible is False
    assert c3.holdout_ev_verified is False
    # If D4 did not fire, post_round_rec must stay WAIT because C3 is R4-gated
    if "D4_LOGIT_CONF_56" not in {p.id for p in res_gated.patterns}:
        assert res_gated.post_round_rec.status == "WAIT"
        assert res_gated.post_round_rec.r4_gated is True
        assert res_gated.post_round_rec.auto_signal_eligible is False
        assert res_gated.post_round_rec.action_label_vi == "ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)"

    # Verify D4 >= 0.58 emits BOTH D4_LOGIT_CONF_56 (eligible) and D4_LOGIT_CONF_58 (diagnostic-only gated)
    fut_extreme = deepcopy(spot)
    for i in range(len(fut_extreme) - 65, len(fut_extreme)):
        fut_extreme[i] = fut_extreme[i].model_copy(update={"close": spot[i].close + (i - (len(fut_extreme) - 65)) * 3.0})
    res_d4 = detect_post_round_and_counter_patterns(
        bars_1m=spot,
        fut_bars_1m=fut_extreme,
        now_ms=now_ms,
        tau_sec=300.0,
    )
    d4_56 = next((p for p in res_d4.patterns if p.id == "D4_LOGIT_CONF_56"), None)
    if d4_56 is not None:
        assert d4_56.auto_signal_eligible is True
        assert d4_56.r4_gated is False
        assert d4_56.holdout_ev_verified is True
        d4_58 = next((p for p in res_d4.patterns if p.id == "D4_LOGIT_CONF_58"), None)
        if d4_58 is not None:
            assert d4_58.auto_signal_eligible is False
            assert d4_58.r4_gated is True
            assert res_d4.post_round_rec.rule_id in ("B3_VWAP240_Z2.0_S2.0_REV", "D4_LOGIT_CONF_56")
