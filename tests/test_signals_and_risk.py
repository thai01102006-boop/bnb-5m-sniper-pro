from __future__ import annotations

import pytest

from app.config import HoldoutGuardConfig, RiskConfig, Settings
from app.models import FeatureVector, PolymarketSnapshot, ProbEstimate, SignalDecision
from app.quant.risk import RiskManager
from app.quant.signals import SignalEngine, compute_max_share_price


def _sample_fv(**overrides: object) -> FeatureVector:
    base = dict(
        ts_ms=1764600150000,
        epoch=1764600000,
        tau_sec=120.0,
        tau_min=2.0,
        spot_price=61050.0,
        active_strike=60900.0,
        z_dist=1.65,
        sigma_1m=0.0010,
        mtf_score=3,
        mtf_1m=1,
        mtf_5m=1,
        mtf_15m=1,
        vol_zscore=1.80,
        cvd_zscore_15s=1.50,
        cvd_zscore_60s=1.60,
        obi_blended=0.25,
        lead_lag_10s=0.0002,
        lead_lag_z=1.10,
        basis_bps=2.5,
        wick_rejection_up=0.2,
        wick_rejection_down=0.2,
        spread_pct=0.001,
        is_valid=True,
    )
    base.update(overrides)
    return FeatureVector(**base)


def test_max_share_price_ev_math() -> None:
    p_max = compute_max_share_price(
        model_prob=0.82, min_ev=0.04, p_mode_cap=0.78, fee_rate=0.05, slippage=0.01
    )
    assert p_max is not None
    # At p=0.76: cost = 0.76 + 0.05*0.76*0.24 + 0.01 = 0.76 + 0.00912 + 0.01 = 0.77912 -> EV = 0.04088 >= 0.04!
    assert p_max == pytest.approx(0.76)

    # Impossible EV when model prob is below fee+slippage+min_ev
    assert compute_max_share_price(0.50, min_ev=0.04, p_mode_cap=0.78) <= 0.44


def test_mode_a_sniper_trigger_and_overpriced_rejection() -> None:
    engine = SignalEngine()
    fv = _sample_fv()
    probs = ProbEstimate(
        p_phys_up=0.90,
        p_cal_up=0.84,
        p_cal_down=0.16,
        confidence_band=(0.79, 0.89),
        model_version="test",
    )

    # Fairly priced share ($0.72 <= P_max $0.78) -> BUY_UP MODE_A_SNIPER
    poly_good = PolymarketSnapshot(
        epoch=fv.epoch,
        slug="btc-updown-5m-test",
        up_best_bid=0.70,
        up_best_ask=0.72,
        down_best_bid=0.27,
        down_best_ask=0.29,
        status="ACTIVE",
        feed_age_ms=100,
    )
    dec_good = engine.evaluate(fv, probs, poly_good, profile_name="ULTRA_STRICT")
    assert dec_good.action == "BUY_UP"
    assert dec_good.mode == "MODE_A_SNIPER"
    assert dec_good.grade == "A+"
    assert dec_good.expected_value is not None and dec_good.expected_value >= 0.04

    # Overpriced $0.90 share trap (AllAboutAI anti-pattern) -> WAIT with explicit reason
    poly_expensive = poly_good.model_copy(update={"up_best_bid": 0.89, "up_best_ask": 0.90})
    dec_wait = engine.evaluate(fv, probs, poly_expensive, profile_name="ULTRA_STRICT")
    assert dec_wait.action == "WAIT"
    assert dec_wait.mode == "NONE"
    assert any(not c.passed and c.name == "mode_a_price_ev" for c in dec_wait.gate_checks)


def test_mode_b_cheap_reversal_x3_to_x8() -> None:
    engine = SignalEngine()
    # Price currently below strike (z_dist = -1.10), UP shares cheap @ $0.14, strong lower rejection wick + CVD flip + lead-lag flip
    fv = _sample_fv(
        spot_price=60820.0,
        active_strike=60900.0,
        z_dist=-1.10,
        mtf_score=-1,
        vol_zscore=1.75,
        cvd_zscore_15s=1.90,
        cvd_zscore_60s=0.40,
        wick_rejection_up=2.40,
        lead_lag_10s=0.0003,
        obi_blended=0.20,
    )
    probs = ProbEstimate(
        p_phys_up=0.14,
        p_cal_up=0.32,
        p_cal_down=0.68,
        confidence_band=(0.25, 0.39),
        model_version="test",
    )
    poly = PolymarketSnapshot(
        epoch=fv.epoch,
        slug="btc-updown-5m-test",
        up_best_bid=0.12,
        up_best_ask=0.14,
        down_best_bid=0.85,
        down_best_ask=0.87,
        status="ACTIVE",
        feed_age_ms=100,
    )
    dec = engine.evaluate(fv, probs, poly, profile_name="ULTRA_STRICT")
    assert dec.action == "BUY_UP"
    assert dec.mode == "MODE_B_REVERSAL"
    assert dec.potential_multiplier is not None and dec.potential_multiplier >= 3.0
    assert dec.expected_value is not None and dec.expected_value >= 0.06


def test_risk_manager_kelly_caps_and_kill_switches() -> None:
    engine = SignalEngine()
    fv = _sample_fv()
    probs = ProbEstimate(
        p_phys_up=0.90,
        p_cal_up=0.84,
        p_cal_down=0.16,
        confidence_band=(0.79, 0.89),
        model_version="test",
    )
    poly = PolymarketSnapshot(
        epoch=fv.epoch,
        slug="btc-updown-5m-test",
        up_best_bid=0.70,
        up_best_ask=0.72,
        down_best_bid=0.27,
        down_best_ask=0.29,
        status="ACTIVE",
    )
    dec = engine.evaluate(fv, probs, poly, profile_name="ULTRA_STRICT")

    rm = RiskManager(RiskConfig(initial_bankroll_usdt=100.0))
    order = rm.size_trade(dec, feed_age_ms=200)
    assert order.approved is True
    assert 0.0 < order.stake_usdt <= 5.0  # Mode A cap 5% of $100

    # Feed staleness guard
    stale_order = rm.size_trade(dec, feed_age_ms=5000)
    assert stale_order.approved is False

    # Per-round throttle (1 signal/round)
    rm.record_signal_emitted(fv.epoch)
    second_order = rm.size_trade(dec, feed_age_ms=200)
    assert second_order.approved is False

    # Consecutive loss kill-switch (3 losses)
    next_dec = dec.model_copy(update={"epoch": fv.epoch + 300})
    rm.record_trade_result("LOSS", -3.0)
    rm.record_trade_result("LOSS", -3.0)
    rm.record_trade_result("LOSS", -3.0)
    assert rm.state.kill_switch_active is True
    blocked = rm.size_trade(next_dec, feed_age_ms=200)
    assert blocked.approved is False

    # Manual reset restores trading
    rm.reset_kill_switch()
    assert rm.state.kill_switch_active is False
    unblocked = rm.size_trade(next_dec, feed_age_ms=200)
    assert unblocked.approved is True


def test_pmax_precision_and_min_roi() -> None:
    # IEEE-754 floor fix: 0.29 * 100 = 28.999999999999996 must still return 0.29, not 0.28
    p_29 = compute_max_share_price(0.95, min_ev=0.01, p_mode_cap=0.29)
    assert p_29 == pytest.approx(0.29)
    p_57 = compute_max_share_price(0.95, min_ev=0.01, p_mode_cap=0.57)
    assert p_57 == pytest.approx(0.57)
    # min_roi=0.03 at p_model=0.80 tightens P_max below flat min_ev=0.02
    p_roi = compute_max_share_price(0.80, min_ev=0.02, p_mode_cap=0.78, min_roi=0.03)
    assert p_roi is not None and p_roi <= 0.75


def test_synthetic_quote_guard_and_candidate_direction() -> None:
    engine = SignalEngine()
    fv_dn = _sample_fv(
        spot_price=60820.0,
        active_strike=60900.0,
        z_dist=-1.10,
        mtf_score=-1,
        vol_zscore=1.75,
        cvd_zscore_15s=1.90,
        wick_rejection_up=2.40,
        lead_lag_10s=0.0003,
    )
    probs = ProbEstimate(
        p_phys_up=0.14,
        p_cal_up=0.32,
        p_cal_down=0.68,
        confidence_band=(0.25, 0.39),
        model_version="test",
    )
    # UNAVAILABLE poly with synthetic_fair_up must NEVER fire Mode B or Mode A
    poly_unavail = PolymarketSnapshot(
        epoch=fv_dn.epoch,
        slug="btc-updown-5m-test",
        status="UNAVAILABLE",
        feed_age_ms=999999,
        synthetic_fair_up=0.14,
        synthetic_fair_down=0.86,
    )
    dec = engine.evaluate(fv_dn, probs, poly_unavail, profile_name="ULTRA_STRICT")
    assert dec.action == "WAIT"
    assert dec.candidate_direction == "DOWN"
    assert engine.evaluate(fv_dn, probs, None, profile_name="ULTRA_STRICT").action == "WAIT"


def test_mode_a_anti_chop_anti_absorption_and_mode_b_cascade_london() -> None:
    engine = SignalEngine()
    probs = ProbEstimate(
        p_phys_up=0.90, p_cal_up=0.84, p_cal_down=0.16, confidence_band=(0.79, 0.89), model_version="test"
    )
    poly = PolymarketSnapshot(
        epoch=1764600000,
        slug="btc-updown-5m-test",
        up_best_bid=0.70,
        up_best_ask=0.72,
        down_best_bid=0.27,
        down_best_ask=0.29,
        status="ACTIVE",
        feed_age_ms=100,
    )
    # Low-ATR chop (< 4.5 bps) blocked
    dec_chop = engine.evaluate(_sample_fv(sigma_1m=0.0003), probs, poly, profile_name="ULTRA_STRICT")
    assert dec_chop.action == "WAIT"
    assert any(not c.passed and c.name == "mode_a_anti_chop" for c in dec_chop.gate_checks)

    # Opposing absorption wick trap blocked
    dec_abs = engine.evaluate(
        _sample_fv(wick_rejection_down=1.8, wick_down_range=0.55), probs, poly, profile_name="ULTRA_STRICT"
    )
    assert dec_abs.action == "WAIT"
    assert any(not c.passed and c.name == "mode_a_anti_absorption" for c in dec_abs.gate_checks)

    # Mode B blocked during vol_ratio >= 1.30 cascade and London 08-13 UTC
    fv_b = _sample_fv(
        spot_price=60820.0,
        active_strike=60900.0,
        z_dist=-1.10,
        mtf_score=-1,
        vol_zscore=1.75,
        cvd_zscore_15s=1.90,
        wick_rejection_up=2.40,
        lead_lag_10s=0.0003,
        vol_ratio=1.35,
    )
    probs_b = ProbEstimate(
        p_phys_up=0.14, p_cal_up=0.32, p_cal_down=0.68, confidence_band=(0.25, 0.39), model_version="test"
    )
    poly_b = poly.model_copy(update={"up_best_bid": 0.12, "up_best_ask": 0.14})
    assert engine.evaluate(fv_b, probs_b, poly_b, profile_name="ULTRA_STRICT").action == "WAIT"
    # London 10:00 UTC (epoch + 10h)
    london_ts_ms = 1764583200 * 1000  # 2025-12-01 10:00:00 UTC
    fv_lon = fv_b.model_copy(update={"vol_ratio": 1.0, "ts_ms": london_ts_ms, "utc_hour": 10})
    assert engine.evaluate(fv_lon, probs_b, poly_b, profile_name="ULTRA_STRICT").action == "WAIT"


def test_risk_manager_hwm_utc_rollover_and_recovery() -> None:
    rm = RiskManager(RiskConfig(initial_bankroll_usdt=100.0, min_stake_usdt=2.0))
    day1_ms = 1764600000 * 1000  # 2025-12-01 14:40 UTC
    day2_ms = day1_ms + 86_400 * 1000

    # Peak grows to $140, then drops -$22 ($118 -> 15.7% peak DD >= 15%) -> triggers Peak DD kill-switch!
    rm.record_trade_result("WIN", 40.0, now_ms=day1_ms)
    assert rm.state.peak_bankroll_usdt == pytest.approx(140.0)
    rm.record_trade_result("LOSS", -22.0, now_ms=day1_ms + 60_000)
    assert rm.state.kill_switch_active is True
    assert "Peak drawdown" in (rm.state.kill_switch_reason or "")

    # Manual reset rebases daily & peak equity -> next WIN must NOT re-lock
    rm.reset_kill_switch()
    rm.record_trade_result("WIN", 1.0, now_ms=day1_ms + 120_000)
    assert rm.state.kill_switch_active is False

    # Chop streak limit = 2 losses when sigma_1m_bps < 5.0
    rm2 = RiskManager(RiskConfig(initial_bankroll_usdt=100.0, cooldown_seconds_after_kill=3600))
    rm2.record_trade_result("LOSS", -2.0, now_ms=day1_ms, sigma_1m_bps=4.0)
    rm2.record_trade_result("LOSS", -2.0, now_ms=day1_ms + 60_000, sigma_1m_bps=4.0)
    assert rm2.state.kill_switch_active is True

    # After 3600s cooldown, consecutive_losses stays >= 2 (not reset to 0) and half_size_recovery activates
    dec = SignalDecision(
        epoch=1764604200,
        ts_ms=day1_ms + 3_700_000,
        profile="ULTRA_STRICT",
        action="BUY_UP",
        mode="MODE_A_SNIPER",
        grade="A+",
        direction="UP",
        model_prob=0.85,
        target_share_ask=0.70,
        max_share_price=0.78,
        effective_cost=0.7205,
        expected_value=0.1295,
        summary_vi="test",
        summary_en="test",
    )
    order_rec = rm2.size_trade(dec, now_ms=day1_ms + 3_700_000)
    assert order_rec.approved is True
    assert rm2.state.consecutive_losses == 2
    assert rm2.state.half_size_recovery is True
    assert order_rec.stake_usdt <= 1.50  # 0.5x of 3% cap on ~$96

    # UTC day rollover resets daily_pnl_usdt to 0
    rm2.record_trade_result("WIN", 2.0, now_ms=day2_ms)
    assert rm2.state.consecutive_losses == 0
    assert rm2.state.half_size_recovery is False
    assert rm2.state.daily_pnl_usdt == pytest.approx(2.0)


def test_holdout_guard_gates_off_disabled_modes() -> None:
    default_cfg = Settings()
    hg = default_cfg.holdout_guard
    assert hg.mode_a_enabled is False
    assert hg.mode_b_enabled is False
    assert hg.mode_c_enabled is False
    assert hg.evaluated_at == "2026-12-06T18:40:00Z"
    assert len(hg.holdout_warnings) >= 3
    assert hg.summary.get("mode_a", {}).get("verdict") == "DISABLE_BY_DEFAULT"
    assert hg.summary.get("mode_b", {}).get("verdict") == "DISABLE_BY_DEFAULT"
    assert hg.summary.get("mode_c", {}).get("verdict") == "DISABLE_BY_DEFAULT"

    engine = SignalEngine()
    fv = _sample_fv()
    probs = ProbEstimate(
        p_phys_up=0.90,
        p_cal_up=0.84,
        p_cal_down=0.16,
        confidence_band=(0.79, 0.89),
        model_version="test",
    )
    poly = PolymarketSnapshot(
        epoch=fv.epoch,
        slug="btc-updown-5m-test",
        up_best_bid=0.70,
        up_best_ask=0.72,
        down_best_bid=0.27,
        down_best_ask=0.29,
        status="ACTIVE",
        feed_age_ms=100,
    )
    # Using default Settings().holdout_guard blocks Mode A, Mode B, and Mode C
    dec_disabled = engine.evaluate(
        fv,
        probs,
        poly,
        profile_name="ULTRA_STRICT",
        mode_a_enabled=hg.mode_a_enabled,
        mode_b_enabled=hg.mode_b_enabled,
        mode_c_enabled=hg.mode_c_enabled,
        holdout_warnings=hg.holdout_warnings,
    )
    assert dec_disabled.action == "WAIT"
    assert dec_disabled.mode == "NONE"
    assert dec_disabled.holdout_warnings == hg.holdout_warnings
    assert any(c.name == "mode_a_holdout_guard" and not c.passed for c in dec_disabled.gate_checks)
    assert any(c.name == "mode_b_holdout_guard" and not c.passed for c in dec_disabled.gate_checks)
    assert any(c.name == "mode_c_holdout_guard" and not c.passed for c in dec_disabled.gate_checks)

    # Also blocks Mode B setup when Mode B is disabled by default
    fv_b = _sample_fv(
        spot_price=60820.0,
        active_strike=60900.0,
        z_dist=-1.10,
        mtf_score=-1,
        vol_zscore=1.75,
        cvd_zscore_15s=1.90,
        cvd_zscore_60s=0.40,
        wick_rejection_up=2.40,
        lead_lag_10s=0.0003,
        obi_blended=0.20,
    )
    probs_b = ProbEstimate(
        p_phys_up=0.14, p_cal_up=0.32, p_cal_down=0.68, confidence_band=(0.25, 0.39), model_version="test"
    )
    poly_b = poly.model_copy(update={"up_best_bid": 0.12, "up_best_ask": 0.14})
    dec_b_disabled = engine.evaluate(
        fv_b,
        probs_b,
        poly_b,
        profile_name="ULTRA_STRICT",
        mode_a_enabled=hg.mode_a_enabled,
        mode_b_enabled=hg.mode_b_enabled,
        mode_c_enabled=hg.mode_c_enabled,
        holdout_warnings=hg.holdout_warnings,
    )
    assert dec_b_disabled.action == "WAIT"
    assert any(c.name == "mode_b_holdout_guard" and not c.passed for c in dec_b_disabled.gate_checks)


def test_mode_c_early_window_and_strike_gap_guard() -> None:
    engine = SignalEngine()
    fv_early = _sample_fv(
        tau_sec=225.0,
        tau_min=3.75,
        z_dist=1.10,
        spot_price=60980.0,
        active_strike=60900.0,
        strike_dist_usd=80.0,
    )
    probs = ProbEstimate(
        p_phys_up=0.84,
        p_cal_up=0.80,  # 0.80 - 0.03 early haircut = 0.77 >= 0.70
        p_cal_down=0.20,
        confidence_band=(0.73, 0.87),
        model_version="test",
    )
    poly_early = PolymarketSnapshot(
        epoch=fv_early.epoch,
        slug="btc-updown-5m-test",
        gamma_price_to_beat=60902.0,  # $2 gap <= $15 cap
        up_best_bid=0.66,
        up_best_ask=0.68,
        down_best_bid=0.31,
        down_best_ask=0.33,
        status="ACTIVE",
        feed_age_ms=100,
    )
    # Disabled by R4 guard -> WAIT
    dec_off = engine.evaluate(fv_early, probs, poly_early, profile_name="ULTRA_STRICT", mode_c_enabled=False)
    assert dec_off.action == "WAIT"
    assert any(c.name == "mode_c_holdout_guard" and not c.passed for c in dec_off.gate_checks)

    # Explicitly enabled inside [210, 240] -> triggers MODE_C_EARLY
    dec_on = engine.evaluate(fv_early, probs, poly_early, profile_name="ULTRA_STRICT", mode_c_enabled=True)
    assert dec_on.action == "BUY_UP"
    assert dec_on.mode == "MODE_C_EARLY"
    assert dec_on.max_share_price is not None and dec_on.max_share_price <= 0.72

    # Wide Binance-vs-Chainlink strike gap ($25 > $15) blocks Mode C
    poly_wide_gap = poly_early.model_copy(update={"gamma_price_to_beat": 60875.0})
    dec_gap = engine.evaluate(fv_early, probs, poly_wide_gap, profile_name="ULTRA_STRICT", mode_c_enabled=True)
    assert dec_gap.action == "WAIT"
    assert any(c.name == "mode_c_anti_chop" and not c.passed for c in dec_gap.gate_checks)

    # Outside [210, 240] (e.g., 250s) does not trigger Mode C
    fv_too_early = fv_early.model_copy(update={"tau_sec": 250.0, "tau_min": 250.0 / 60.0})
    dec_out = engine.evaluate(fv_too_early, probs, poly_early, profile_name="ULTRA_STRICT", mode_c_enabled=True)
    assert dec_out.action == "WAIT"
    assert any(c.name == "mode_c_tau" and not c.passed for c in dec_out.gate_checks)

    # RiskManager sizes MODE_C_EARLY with capped stake
    rm = RiskManager(RiskConfig(initial_bankroll_usdt=100.0))
    order = rm.size_trade(dec_on, feed_age_ms=100)
    assert order.approved is True
    assert 0.0 < order.stake_usdt <= 2.0  # 2% cap of $100
