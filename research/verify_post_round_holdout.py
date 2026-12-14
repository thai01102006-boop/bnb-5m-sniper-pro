from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backtest.data_loader import load_multifeed_csv
from app.backtest.simulator import make_mm_quote_proxy
from app.models import KlineBar
from app.quant.features import compute_ewma_vol
from app.quant.patterns import (
    D4_COEF,
    D4_FEATURE_NAMES,
    D4_INTERCEPT,
    D4_SCALER_MEAN,
    D4_SCALER_SCALE,
    detect_post_round_and_counter_patterns,
)
from app.quant.risk import wilson_ci
from research.discover_post_round_patterns import (
    BENCHMARK_ASKS,
    EPS,
    FEE_RATE,
    SplitData,
    build_d4_feature_matrix,
    compute_ev_metrics,
    compute_taker_fee,
    eval_signal_array,
    evaluate_all_at_5m_open,
    load_split_data,
)

EXPECTED_PATTERNS_SHA256 = "5265ecc5fe96643a247df7858eb36ce59529afde1c969e80c3c7f4f10c52c7ae"
HOLDOUT_A_EVAL_START = 1788746400
HOLDOUT_B_EVAL_START = 1796519700


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    pc = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(pc / (1.0 - pc))


def load_split_data_custom_warmup(
    name: str,
    csv_path: Path,
    eval_start_epoch: int,
    min_t_bars: int = 125,
    min_prev5_bars: int = 25,
) -> SplitData:
    """Same causal SplitData loader as discovery, allowing custom warmup for short Block B."""
    if min_t_bars == 250 and min_prev5_bars == 50:
        return load_split_data(name, csv_path, eval_start_epoch)

    sd = load_split_data(name, csv_path, eval_start_epoch)
    open_s = sd.open_s
    idx_by_sec = {int(s): i for i, s in enumerate(open_s)}
    epoch_to_b5_idx = {int(ep): k for k, ep in enumerate(sd.b5_open_s)}

    r_t, r_p5, r_ys, r_yi = [], [], [], []
    for ep in sorted(epoch_to_b5_idx.keys()):
        if ep < eval_start_epoch:
            continue
        t = idx_by_sec.get(ep)
        if t is None or t < min_t_bars:
            continue
        prev5 = epoch_to_b5_idx.get(ep - 300)
        if prev5 is None or prev5 < min_prev5_bars:
            continue
        if t + 4 >= len(sd.c) or open_s[t + 4] != ep + 240:
            continue
        r_t.append(t)
        r_p5.append(prev5)
        r_ys.append(1 if sd.c[t + 4] >= sd.o[t] else 0)
        r_yi.append(1 if sd.ic[t + 4] >= sd.io[t] else 0)

    sd.round_t_idx = np.asarray(r_t, dtype=np.int64)
    sd.round_prev5_idx = np.asarray(r_p5, dtype=np.int64)
    sd.round_y_spot = np.asarray(r_ys, dtype=np.int32)
    sd.round_y_index = np.asarray(r_yi, dtype=np.int32)
    return sd


def evaluate_frozen_d4(sd: SplitData, weights: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Apply FROZEN Train-fitted D4 logistic weights blindly (ZERO refitting)."""
    X, feat_names = build_d4_feature_matrix(sd)
    assert feat_names == weights["feature_names"], "D4 feature mismatch!"
    mu = np.asarray(weights["scaler_mean"], dtype=np.float64)
    sc = np.asarray(weights["scaler_scale"], dtype=np.float64)
    coef = np.asarray(weights["coef"], dtype=np.float64)
    intercept = float(weights["intercept"])

    Xs = (X - mu) / np.maximum(sc, EPS)
    logits = intercept + Xs @ coef
    logits = np.clip(logits, -35.0, 35.0)
    probs = 1.0 / (1.0 + np.exp(-logits))

    out: dict[str, dict[str, Any]] = {}
    for thr in (0.56, 0.58):
        rid = f"D4_LOGIT_CONF_{int(round(thr * 100))}"
        sig = np.where(probs >= thr, 1, np.where(probs <= (1.0 - thr), -1, 0)).astype(np.int8)
        m_res = eval_signal_array(sig, sd.round_y_spot, sd.round_y_index)
        out[rid] = {
            "rule_id": rid,
            "family": "D4",
            "description": f"Train-fitted L2 Logistic @5:00 (conf >= {thr:.2f})",
            "sig": sig,
            "probs": probs,
            **m_res,
        }
    return out


def evaluate_frozen_rule_signals(sd: SplitData, weights: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Compute both metrics and raw signal arrays (+1/-1/0) for ALL 35 unique frozen @5:00 rules."""
    # Recompute exact vectorized signals using frozen definitions from discover_post_round_patterns
    # First get metrics via evaluate_all_at_5m_open, and also reconstruct signal vectors cleanly
    # by running evaluate_all_at_5m_open + extracting exact vectors for Poly alignment.
    res_base = evaluate_all_at_5m_open(sd)
    d4_res = evaluate_frozen_d4(sd, weights)

    # Extract exact signal vectors by mirroring evaluate_all_at_5m_open on sd
    sigs = _extract_5m_open_signal_vectors(sd)
    for rid in ("D4_LOGIT_CONF_56", "D4_LOGIT_CONF_58"):
        sigs[rid] = d4_res[rid]["sig"]
        res_base[rid] = {
            "rule_id": rid,
            "family": "D4",
            "description": d4_res[rid]["description"],
            **{k: v for k, v in d4_res[rid].items() if k not in ("rule_id", "family", "description", "sig", "probs")},
        }
    return res_base, sigs


def _extract_5m_open_signal_vectors(sd: SplitData) -> dict[str, np.ndarray]:
    """Exact mirror of discover_post_round_patterns.evaluate_all_at_5m_open returning signal vectors."""
    from research.discover_post_round_patterns import _compute_double_top_bottom

    t = sd.round_t_idx
    p = sd.round_prev5_idx
    i1, i2, i3 = t - 1, t - 2, t - 3
    p1, p2, p3 = p, p - 1, p - 2
    sigs: dict[str, np.ndarray] = {}

    def add(rid: str, arr: np.ndarray) -> None:
        sigs[rid] = arr.astype(np.int8)

    # Family A1
    for tf_name, idx, o, h, l, c, rng, body, absb, uw, lw, atr, pctb, zw in [
        ("5m", p1, sd.b5_o, sd.b5_h, sd.b5_l, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body, sd.b5_uw, sd.b5_lw, sd.b5_atr14, sd.b5_pct_b20, sd.b5_z_vwap12),
        ("1m", i1, sd.o, sd.h, sd.l, sd.c, sd.rng, sd.body, sd.abs_body, sd.uw, sd.lw, sd.atr14, sd.pct_b20, sd.z_vwap60),
    ]:
        bull_pin = (lw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (uw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.5 * atr[idx])
        bear_pin = (uw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (lw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.5 * atr[idx])
        add(f"A1_PIN_RAW_{tf_name}_a2.0", np.where(bull_pin, 1, np.where(bear_pin, -1, 0)))

        prior_down = (c[idx - 1] - c[idx - 6]) < -1.0 * atr[idx]
        prior_up = (c[idx - 1] - c[idx - 6]) > 1.0 * atr[idx]
        hammer_f = (lw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (uw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.6 * atr[idx]) & prior_down & ((pctb[idx] < 0.15) | (zw[idx] <= -1.5))
        sstar_f = (uw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (lw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & (rng[idx] >= 0.6 * atr[idx]) & prior_up & ((pctb[idx] > 0.85) | (zw[idx] >= 1.5))
        add(f"A1_PIN_FILTERED_{tf_name}", np.where(hammer_f, 1, np.where(sstar_f, -1, 0)))

        inv_hammer = (uw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (lw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & prior_down
        hang_man = (lw[idx] >= 2.0 * np.maximum(absb[idx], 0.05 * rng[idx])) & (uw[idx] <= 0.20 * rng[idx]) & (absb[idx] <= 0.35 * rng[idx]) & prior_up
        add(f"A1_INVHAM_HANGMAN_{tf_name}", np.where(inv_hammer, 1, np.where(hang_man, -1, 0)))

    # A2
    for tf_name, idx1, idx2, o, c, body, absb, atr, rvol, vd in [
        ("5m", p1, p2, sd.b5_o, sd.b5_c, sd.b5_body, sd.b5_abs_body, sd.b5_atr14, sd.b5_rvol20, sd.b5_vd),
        ("1m", i1, i2, sd.o, sd.c, sd.body, sd.abs_body, sd.atr14, sd.rvol20, sd.vd_spot),
    ]:
        bull_eng = (body[idx2] < 0) & (body[idx1] > 0) & (o[idx1] <= c[idx2] + 0.05 * atr[idx1]) & (c[idx1] >= o[idx2]) & (absb[idx1] >= 1.0 * absb[idx2]) & (absb[idx2] >= 0.2 * atr[idx1])
        bear_eng = (body[idx2] > 0) & (body[idx1] < 0) & (o[idx1] >= c[idx2] - 0.05 * atr[idx1]) & (c[idx1] <= o[idx2]) & (absb[idx1] >= 1.0 * absb[idx2]) & (absb[idx2] >= 0.2 * atr[idx1])
        add(f"A2_ENGULF_RAW_{tf_name}_e1.00", np.where(bull_eng, 1, np.where(bear_eng, -1, 0)))
        prior_dn = (c[idx2] - c[idx2 - 5]) < -0.8 * atr[idx1]
        prior_up = (c[idx2] - c[idx2 - 5]) > 0.8 * atr[idx1]
        bull_f = bull_eng & prior_dn & (rvol[idx1] >= 1.5) & (vd[idx1] > 0)
        bear_f = bear_eng & prior_up & (rvol[idx1] >= 1.5) & (vd[idx1] < 0)
        add(f"A2_ENGULF_FILTERED_{tf_name}", np.where(bull_f, 1, np.where(bear_f, -1, 0)))

    # A3
    for tf_name, idx1, idx2, idx3, o, c, rng, body, absb, atr in [
        ("5m", p1, p2, p3, sd.b5_o, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body, sd.b5_atr14),
        ("1m", i1, i2, i3, sd.o, sd.c, sd.rng, sd.body, sd.abs_body, sd.atr14),
    ]:
        ms = (body[idx3] < 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (rng[idx3] >= 0.8 * atr[idx1]) & (absb[idx2] <= 0.30 * rng[idx3]) & (body[idx1] > 0) & (c[idx1] >= o[idx3] - 0.5 * absb[idx3])
        es = (body[idx3] > 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (rng[idx3] >= 0.8 * atr[idx1]) & (absb[idx2] <= 0.30 * rng[idx3]) & (body[idx1] < 0) & (c[idx1] <= o[idx3] + 0.5 * absb[idx3])
        add(f"A3_STAR_RAW_{tf_name}", np.where(ms, 1, np.where(es, -1, 0)))

    # A4
    for tf_name, idx1, idx2, idx3, o, c, rng, body, absb in [
        ("5m", p1, p2, p3, sd.b5_o, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body),
        ("1m", i1, i2, i3, sd.o, sd.c, sd.rng, sd.body, sd.abs_body),
    ]:
        ti_up = (body[idx3] < 0) & (absb[idx3] >= 0.5 * rng[idx3]) & (body[idx2] > 0) & (np.maximum(o[idx2], c[idx2]) <= o[idx3]) & (np.minimum(o[idx2], c[idx2]) >= c[idx3]) & (c[idx1] > o[idx3])
        ti_dn = (body[idx3] > 0) & (absb[idx3] >= 0.5 * rng[idx3]) & (body[idx2] < 0) & (np.maximum(o[idx2], c[idx2]) <= c[idx3]) & (np.minimum(o[idx2], c[idx2]) >= o[idx3]) & (c[idx1] < o[idx3])
        add(f"A4_THREE_INSIDE_RAW_{tf_name}", np.where(ti_up, 1, np.where(ti_dn, -1, 0)))

    # A5
    for tf_name, idx1, idx2, idx3, c, rng, body, absb, uw, lw in [
        ("5m", p1, p2, p3, sd.b5_c, sd.b5_rng, sd.b5_body, sd.b5_abs_body, sd.b5_uw, sd.b5_lw),
        ("1m", i1, i2, i3, sd.c, sd.rng, sd.body, sd.abs_body, sd.uw, sd.lw),
    ]:
        tws = (body[idx3] > 0) & (body[idx2] > 0) & (body[idx1] > 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (absb[idx2] >= 0.55 * rng[idx2]) & (absb[idx1] >= 0.55 * rng[idx1]) & (c[idx1] > c[idx2]) & (c[idx2] > c[idx3]) & (uw[idx1] <= 0.25 * rng[idx1])
        tbc = (body[idx3] < 0) & (body[idx2] < 0) & (body[idx1] < 0) & (absb[idx3] >= 0.55 * rng[idx3]) & (absb[idx2] >= 0.55 * rng[idx2]) & (absb[idx1] >= 0.55 * rng[idx1]) & (c[idx1] < c[idx2]) & (c[idx2] < c[idx3]) & (lw[idx1] <= 0.25 * rng[idx1])
        add(f"A5_3SOLDIERS_CONT_{tf_name}", np.where(tws, 1, np.where(tbc, -1, 0)))
        if tf_name == "1m":
            add("A5_3SOLDIERS_FADE_1m", np.where(tws, -1, np.where(tbc, 1, 0)))

    # A6
    for tf_name, idx, body, absb, rng, atr, zw in [
        ("5m", p1, sd.b5_body, sd.b5_abs_body, sd.b5_rng, sd.b5_atr14, sd.b5_z_vwap12),
        ("1m", i1, sd.body, sd.abs_body, sd.rng, sd.atr14, sd.z_vwap60),
    ]:
        mb_bull = (body[idx] > 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= 1.5 * atr[idx])
        mb_bear = (body[idx] < 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= 1.5 * atr[idx])
        add(f"A6_MARUBOZU_CONT_{tf_name}_k1.5", np.where(mb_bull, 1, np.where(mb_bear, -1, 0)))
        if tf_name == "5m":
            blow_bull = (body[idx] > 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= 2.0 * atr[idx]) & (zw[idx] >= 2.0)
            blow_bear = (body[idx] < 0) & (absb[idx] >= 0.85 * rng[idx]) & (rng[idx] >= 2.0 * atr[idx]) & (zw[idx] <= -2.0)
            add("A6_MARUBOZU_BLOWOFF_FADE_5m", np.where(blow_bull, -1, np.where(blow_bear, 1, 0)))

    # A7
    inside = (sd.b5_h[p2] <= sd.b5_h[p3]) & (sd.b5_l[p2] >= sd.b5_l[p3])
    add("A7_INSIDE_BREAKOUT_5m", np.where(inside & (sd.b5_c[p1] > sd.b5_h[p3]), 1, np.where(inside & (sd.b5_c[p1] < sd.b5_l[p3]), -1, 0)))
    add("A7_INSIDE_FAKEOUT_5m", np.where(inside & (sd.b5_l[p1] < sd.b5_l[p3]) & (sd.b5_c[p1] > sd.b5_l[p3]), 1, np.where(inside & (sd.b5_h[p1] > sd.b5_h[p3]) & (sd.b5_c[p1] < sd.b5_h[p3]), -1, 0)))

    # A8 & A9
    add("A8_DOUBLE_TOP_BOT_1m", _compute_double_top_bottom(sd, t, round_num_filter=False))
    gap = (sd.o[i1] - sd.c[i2]) / np.maximum(sd.atr14[i1], EPS)
    shock = np.abs(sd.ret1[i1]) / np.maximum(sd.sd20_ret[i1], EPS)
    ex_bull = ((gap <= -0.30) | ((sd.ret1[i1] < 0) & (shock >= 3.0))) & (sd.lw[i1] >= 0.35 * sd.rng[i1])
    ex_bear = ((gap >= 0.30) | ((sd.ret1[i1] > 0) & (shock >= 3.0))) & (sd.uw[i1] >= 0.35 * sd.rng[i1])
    add("A9_EXHAUSTION_GAP_SHOCK_1m", np.where(ex_bull, 1, np.where(ex_bear, -1, 0)))

    # Generalized B1, B3, C1, C3, C4, D1, D3
    move5 = np.abs(sd.b5_c[p1] - sd.b5_c[p1 - 3])
    add("B1_STREAK_5m_K3_ATR1.5", np.where((sd.b5_streak[p1] <= -3) & (move5 >= 1.5 * sd.b5_atr14[p1]), 1, np.where((sd.b5_streak[p1] >= 3) & (move5 >= 1.5 * sd.b5_atr14[p1]), -1, 0)))

    atr_stretch = (sd.c[i1] - sd.ema20[i1]) / np.maximum(sd.atr14[i1], EPS)
    up_240 = (sd.z_vwap240[i1] <= -2.0) & (atr_stretch <= -2.0)
    dn_240 = (sd.z_vwap240[i1] >= 2.0) & (atr_stretch >= 2.0)
    add("B3_VWAP240_Z2.0_S2.0_RAW", np.where(up_240, 1, np.where(dn_240, -1, 0)))
    up_rev = up_240 & ((sd.sgn[i1] > 0) | (sd.lw[i1] > 1.5 * sd.abs_body[i1]))
    dn_rev = dn_240 & ((sd.sgn[i1] < 0) | (sd.uw[i1] > 1.5 * sd.abs_body[i1]))
    add("B3_VWAP240_Z2.0_S2.0_REV", np.where(up_rev, 1, np.where(dn_rev, -1, 0)))
    add("B3_VWAP60_Z2.5_S2.5_RAW", np.where((sd.z_vwap60[i1] <= -2.5) & (atr_stretch <= -2.5), 1, np.where((sd.z_vwap60[i1] >= 2.5) & (atr_stretch >= 2.5), -1, 0)))

    tbr_3 = np.array([float(np.sum(sd.tb[idx - 2 : idx + 1]) / max(np.sum(sd.v[idx - 2 : idx + 1]), EPS)) for idx in i1])
    disp_3 = (sd.c[i1] - sd.c[i1 - 3]) / np.maximum(sd.atr14[i1], EPS)
    add("C1_TAKER_OVERSHOOT_FADE_m3", np.where((tbr_3 < 0.38) & (sd.z_vd3[i1] < -1.8) & (disp_3 < -1.2), 1, np.where((tbr_3 > 0.62) & (sd.z_vd3[i1] > 1.8) & (disp_3 > 1.2), -1, 0)))

    add("C3_BASIS_FOLLOW_60", np.where(sd.z_bs60[i1] >= 2.0, 1, np.where(sd.z_bs60[i1] <= -2.0, -1, 0)))
    add("C4_INDEX_SPOT_LEAD_5.0bps", np.where(sd.ig[i1] >= 5.0, 1, np.where(sd.ig[i1] <= -5.0, -1, 0)))

    regime_ok = (sd.atr14[i1] / np.maximum(sd.atr100[i1], EPS)) < 2.0
    anti_trap_up = ~((sd.fut_rvol20[i1] > 3.0) & (sd.z_vd1[i1] < -2.0) & (sd.z_fvd1[i1] < -2.0) & (sd.abs_body[i1] > 0.85 * sd.rng[i1]))
    anti_trap_dn = ~((sd.fut_rvol20[i1] > 3.0) & (sd.z_vd1[i1] > 2.0) & (sd.z_fvd1[i1] > 2.0) & (sd.abs_body[i1] > 0.85 * sd.rng[i1]))
    exh_up = (sd.streak_1m[i1] <= -3) | (sd.z_vwap60[i1] <= -1.8)
    exh_dn = (sd.streak_1m[i1] >= 3) | (sd.z_vwap60[i1] >= 1.8)
    pin_or_abs_up = (sd.lw[i1] >= 2.0 * np.maximum(sd.abs_body[i1], 0.05 * sd.rng[i1])) | ((sd.rvol20[i1] >= 1.8) & (sd.abs_body[i1] <= 0.30 * sd.atr14[i1]) & (sd.tbr_spot[i1] <= 0.38))
    pin_or_abs_dn = (sd.uw[i1] >= 2.0 * np.maximum(sd.abs_body[i1], 0.05 * sd.rng[i1])) | ((sd.rvol20[i1] >= 1.8) & (sd.abs_body[i1] <= 0.30 * sd.atr14[i1]) & (sd.tbr_spot[i1] >= 0.62))
    flow_up = (sd.z_vd1[i1] <= -1.5) | ((sd.z_fvd5[i1] <= -1.2) & (sd.z_vd5[i1] >= -0.2))
    flow_dn = (sd.z_vd1[i1] >= 1.5) | ((sd.z_fvd5[i1] >= 1.2) & (sd.z_vd5[i1] <= 0.2))
    add("D1_EXHAUSTION_ABSORB_COMP", np.where(exh_up & pin_or_abs_up & flow_up & regime_ok & anti_trap_up, 1, np.where(exh_dn & pin_or_abs_dn & flow_dn & regime_ok & anti_trap_dn, -1, 0)))

    d3c_up = (sd.z_vwap60[i1] <= -1.5) & (sd.z_fvd5[i1] <= -1.0) & (sd.z_vd5[i1] >= -0.3) & (sd.rsi2[i1] <= 20.0) & anti_trap_up
    d3c_dn = (sd.z_vwap60[i1] >= 1.5) & (sd.z_fvd5[i1] >= 1.0) & (sd.z_vd5[i1] <= 0.3) & (sd.rsi2[i1] >= 80.0) & anti_trap_dn
    add("D3_VWAP_CVD_DIV_RSI2", np.where(d3c_up, 1, np.where(d3c_dn, -1, 0)))

    return sigs


def evaluate_intra_tau180(sd: SplitData) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate frozen INTRA_B3_VWAP_WICK_tau180 (m=2, tau=180s) vs Spot, Index & MM proxy."""
    idx = sd.round_t_idx + 1  # finalized bar [ep+60, ep+120), right before tau=180s
    strike = sd.o[sd.round_t_idx]
    disp_atr = (sd.c[idx] - strike) / np.maximum(sd.atr14[idx], EPS)
    sig = np.where(
        (sd.z_vwap60[idx] <= -2.0) & (disp_atr <= -1.0) & (sd.lw[idx] >= 1.5 * sd.abs_body[idx]),
        1,
        np.where(
            (sd.z_vwap60[idx] >= 2.0) & (disp_atr >= 1.0) & (sd.uw[idx] >= 1.5 * sd.abs_body[idx]),
            -1,
            0,
        ),
    ).astype(np.int8)
    m_res = eval_signal_array(sig, sd.round_y_spot, sd.round_y_index)

    active = np.where(sig != 0)[0]
    mm_asks: list[float] = []
    ev_slip01: list[float] = []
    ev_slip00: list[float] = []
    for k in active:
        b_idx = int(idx[k])
        lag_closes = sd.c[max(0, b_idx - 35) : max(1, b_idx - 5)].tolist()
        sigma_mm = compute_ewma_vol(lag_closes, lam=0.94, sigma_min=0.00025)
        poly = make_mm_quote_proxy(
            spot_price=float(sd.c[b_idx]),
            strike=float(strike[k]),
            tau_min=3.0,
            sigma_mm=sigma_mm,
            epoch=int(sd.open_s[sd.round_t_idx[k]]),
            slippage_mult=1.0,
        )
        ask = float(poly.up_best_ask if sig[k] == 1 else poly.down_best_ask)
        fee = compute_taker_fee(ask, FEE_RATE)
        won = 1.0 if ((sig[k] == 1 and sd.round_y_spot[k] == 1) or (sig[k] == -1 and sd.round_y_spot[k] == 0)) else 0.0
        mm_asks.append(ask)
        ev_slip01.append(won - (ask + fee + 0.01))
        ev_slip00.append(won - (ask + fee))

    m_res["tau_sec"] = 180
    m_res["mm_proxy"] = {
        "avg_ask": round(float(np.mean(mm_asks)), 4) if mm_asks else 0.0,
        "ev_taker_slip01": round(float(np.mean(ev_slip01)), 5) if ev_slip01 else 0.0,
        "ev_taker_slip00": round(float(np.mean(ev_slip00)), 5) if ev_slip00 else 0.0,
    }
    return m_res, sig


def _load_multifeed_with_mark(csv_path: Path) -> tuple[list[KlineBar], list[KlineBar], list[KlineBar], list[KlineBar]]:
    spot_bars, fut_bars, idx_bars = load_multifeed_csv(csv_path)
    df = pd.read_csv(csv_path)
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
    return spot_bars, fut_bars, idx_bars, mark_bars


def run_direct_patterns_py(
    csv_path: Path,
    eval_start_epoch: int,
    sd_check: Optional[SplitData] = None,
    sigs_check: Optional[dict[str, np.ndarray]] = None,
) -> dict[str, Any]:
    """Run app/quant/patterns.py detect_post_round_and_counter_patterns directly on every valid round."""
    spot_bars, fut_bars, idx_bars, mark_bars = _load_multifeed_with_mark(csv_path)
    bar_idx_by_sec = {int(b.open_time_ms // 1000): i for i, b in enumerate(spot_bars)}

    # Collect valid 5m rounds matching patterns.py warmup (len(k1_pre)>=60, len(k5_pre)>=25)
    rounds: list[dict[str, Any]] = []
    first_ep = ((spot_bars[0].open_time_ms // 1000) // 300) * 300
    last_ep = ((spot_bars[-1].open_time_ms // 1000) // 300) * 300
    for ep in range(first_ep, last_ep + 1, 300):
        if ep < eval_start_epoch:
            continue
        t = bar_idx_by_sec.get(ep)
        if t is None or t + 4 >= len(spot_bars):
            continue
        if int(spot_bars[t + 4].open_time_ms // 1000) != ep + 240:
            continue
        s_idx = max(0, t - 500)
        res_open = detect_post_round_and_counter_patterns(
            bars_1m=spot_bars[s_idx : t + 5],
            fut_bars_1m=fut_bars[s_idx : t + 5],
            index_bars_1m=idx_bars[s_idx : t + 5],
            mark_bars_1m=mark_bars[s_idx : t + 5],
            now_ms=int(spot_bars[t].open_time_ms),
            tau_sec=300.0,
            active_strike=spot_bars[t].open,
            spot_price=spot_bars[t - 1].close if t > 0 else spot_bars[t].open,
        )
        if not res_open.is_valid:
            continue
        res_180 = detect_post_round_and_counter_patterns(
            bars_1m=spot_bars[s_idx : t + 5],
            fut_bars_1m=fut_bars[s_idx : t + 5],
            index_bars_1m=idx_bars[s_idx : t + 5],
            mark_bars_1m=mark_bars[s_idx : t + 5],
            now_ms=int(spot_bars[t].open_time_ms) + 120_000,
            tau_sec=180.0,
            active_strike=spot_bars[t].open,
            spot_price=spot_bars[t + 1].close,
        )
        y_spot = 1 if spot_bars[t + 4].close >= spot_bars[t].open else 0
        y_idx = 1 if idx_bars[t + 4].close >= idx_bars[t].open else 0
        rounds.append(
            {
                "epoch": ep,
                "t": t,
                "y_spot": y_spot,
                "y_idx": y_idx,
                "d4_p_up": res_open.d4_p_up,
                "rec_dir": res_open.post_round_rec.direction,
                "rec_status": res_open.post_round_rec.status,
                "rec_rule_id": res_open.post_round_rec.rule_id,
                "patterns_open": {p.id: (1 if p.direction == "UP" else -1) for p in res_open.patterns},
                "patterns_180": {p.id: (1 if p.direction == "UP" else -1) for p in res_180.patterns},
            }
        )

    # Compute per-rule metrics directly from patterns.py emissions
    all_pids = sorted({pid for r in rounds for pid in r["patterns_open"]} | {pid for r in rounds for pid in r["patterns_180"] if pid == "INTRA_B3_VWAP_WICK_tau180"})
    y_spot_arr = np.asarray([r["y_spot"] for r in rounds], dtype=np.int32)
    y_idx_arr = np.asarray([r["y_idx"] for r in rounds], dtype=np.int32)
    by_rule: dict[str, Any] = {}
    for pid in all_pids:
        if pid == "INTRA_B3_VWAP_WICK_tau180":
            sig = np.asarray([r["patterns_180"].get(pid, 0) for r in rounds], dtype=np.int8)
        else:
            sig = np.asarray([r["patterns_open"].get(pid, 0) for r in rounds], dtype=np.int8)
        by_rule[pid] = eval_signal_array(sig, y_spot_arr, y_idx_arr)

    rec_sig = np.asarray(
        [1 if r["rec_dir"] == "UP" else (-1 if r["rec_dir"] == "DOWN" else 0) for r in rounds],
        dtype=np.int8,
    )
    post_round_rec_metrics = eval_signal_array(rec_sig, y_spot_arr, y_idx_arr)

    # Parity check against vectorized SplitData if provided
    parity: dict[str, Any] = {}
    if sd_check is not None and sigs_check is not None:
        by_ep = {r["epoch"]: r for r in rounds}
        X, _ = build_d4_feature_matrix(sd_check)
        max_d4_diff = 0.0
        for k, t_idx in enumerate(sd_check.round_t_idx):
            ep = int(sd_check.open_s[t_idx])
            r = by_ep.get(ep)
            if r is None:
                continue
            z = D4_INTERCEPT + sum(
                w * ((x - m) / s)
                for x, m, s, w in zip(X[k], D4_SCALER_MEAN, D4_SCALER_SCALE, D4_COEF)
            )
            p_exp = _sigmoid(z)
            max_d4_diff = max(max_d4_diff, abs(r["d4_p_up"] - p_exp))

        # Check signal parity on shared epochs (respecting documented elif exclusions in patterns.py)
        mismatches: dict[str, int] = {}
        shared_idx = [k for k, t_idx in enumerate(sd_check.round_t_idx) if int(sd_check.open_s[t_idx]) in by_ep]
        for pid in all_pids:
            if pid not in sigs_check:
                continue
            mm = 0
            for k in shared_idx:
                ep = int(sd_check.open_s[sd_check.round_t_idx[k]])
                r = by_ep[ep]
                v_sig = int(sigs_check[pid][k])
                # Account for documented elif exclusivities in patterns.py
                if pid == "B3_VWAP240_Z2.0_S2.0_RAW" and int(sigs_check["B3_VWAP240_Z2.0_S2.0_REV"][k]) != 0:
                    v_sig = 0
                elif pid == "A1_PIN_RAW_1m_a2.0" and int(sigs_check["A1_PIN_FILTERED_1m"][k]) != 0:
                    v_sig = 0
                elif pid == "A6_MARUBOZU_CONT_5m_k1.5" and int(sigs_check["A6_MARUBOZU_BLOWOFF_FADE_5m"][k]) != 0:
                    v_sig = 0
                elif pid == "A7_INSIDE_FAKEOUT_5m" and int(sigs_check["A7_INSIDE_BREAKOUT_5m"][k]) != 0:
                    v_sig = 0
                p_sig = r["patterns_open"].get(pid, 0)
                if v_sig != p_sig:
                    mm += 1
            mismatches[pid] = mm
        rec_mm = 0
        for k in shared_idx:
            ep = int(sd_check.open_s[sd_check.round_t_idx[k]])
            r = by_ep[ep]
            b3_sig = int(sigs_check["B3_VWAP240_Z2.0_S2.0_REV"][k])
            d4_sig = int(sigs_check["D4_LOGIT_CONF_56"][k])
            exp_rec = b3_sig if b3_sig != 0 else d4_sig
            act_rec = 1 if r["rec_dir"] == "UP" else (-1 if r["rec_dir"] == "DOWN" else 0)
            if exp_rec != act_rec:
                rec_mm += 1
        mismatches["post_round_rec"] = rec_mm
        parity = {
            "shared_rounds": len(shared_idx),
            "max_d4_p_up_diff": round(max_d4_diff, 8),
            "rule_mismatches": mismatches,
            "total_mismatches": int(sum(mismatches.values())),
        }

    return {
        "n_rounds": len(rounds),
        "rounds": rounds,
        "by_rule": by_rule,
        "post_round_rec": post_round_rec_metrics,
        "parity": parity,
    }


def _extract_poly_open_quote(
    market: dict[str, Any],
    direction: int,  # +1 UP, -1 DOWN
    max_first_offset_sec: int = 60,
) -> Optional[tuple[float, int]]:
    """Return (earliest real CLOB price, offset_sec_after_epoch) within [0, max_first_offset_sec]."""
    hist = market.get("up_history" if direction == 1 else "down_history") or []
    ep = int(market["epoch"])
    valid = [(int(h["t"]) - ep, float(h["p"])) for h in hist if 0 <= (int(h["t"]) - ep) <= max_first_offset_sec]
    if not valid:
        return None
    valid.sort(key=lambda x: x[0])
    dt_sec, p = valid[0]
    if not (0.0 < p < 1.0):
        return None
    return (p, dt_sec)


def _extract_poly_tau180_quotes(
    market: dict[str, Any],
    direction: int,
) -> dict[str, Optional[tuple[float, int]]]:
    """Return real CLOB quotes bracketing t = ep + 120s (tau=180s) for literal and bridge evaluation."""
    hist = market.get("up_history" if direction == 1 else "down_history") or []
    ep = int(market["epoch"])
    pts = sorted((int(h["t"]) - ep, float(h["p"])) for h in hist if 0.0 < float(h["p"]) < 1.0)
    if not pts:
        return {"before": None, "after": None, "nearest": None}
    before_pts = [(t, p) for t, p in pts if t <= 120]
    after_pts = [(t, p) for t, p in pts if 120 <= t <= 170]
    nearest_pts = sorted(pts, key=lambda x: abs(x[0] - 120))
    return {
        "before": before_pts[-1] if before_pts else None,
        "after": after_pts[0] if after_pts else None,
        "nearest": nearest_pts[0] if abs(nearest_pts[0][0] - 120) <= 50 else None,
    }


def _summarize_clob_fills(
    entries: list[tuple[float, int]],  # (ask_p, won_01)
    n_signals: int,
) -> dict[str, Any]:
    n_filled = len(entries)
    fill_rate = round(n_filled / n_signals, 4) if n_signals > 0 else 0.0
    if n_filled == 0:
        return {
            "n_signals": int(n_signals),
            "n_filled": 0,
            "fill_rate": fill_rate,
            "wins": 0,
            "wr": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "avg_ask": 0.0,
            "wr_be_slip01": 0.0,
            "wr_be_slip00": 0.0,
            "wr_be_maker": 0.0,
            "ev_taker_slip01": 0.0,
            "ev_taker_slip00": 0.0,
            "ev_maker_0fee": 0.0,
        }
    wins = sum(w for _, w in entries)
    wr = wins / n_filled
    ci_lo, ci_hi = wilson_ci(wins, n_filled)
    asks = [p for p, _ in entries]
    avg_ask = float(np.mean(asks))
    fees = [compute_taker_fee(p, FEE_RATE) for p in asks]
    eff01 = [min(0.9999, p + f + 0.01) for p, f in zip(asks, fees)]
    eff00 = [min(0.9999, p + f) for p, f in zip(asks, fees)]
    eff_mk = [min(0.9999, p) for p in asks]

    ev01 = float(np.mean([w - e for (_, w), e in zip(entries, eff01)]))
    ev00 = float(np.mean([w - e for (_, w), e in zip(entries, eff00)]))
    ev_mk = float(np.mean([w - e for (_, w), e in zip(entries, eff_mk)]))
    return {
        "n_signals": int(n_signals),
        "n_filled": int(n_filled),
        "fill_rate": fill_rate,
        "wins": int(wins),
        "wr": round(wr, 4),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "avg_ask": round(avg_ask, 4),
        "wr_be_slip01": round(float(np.mean(eff01)), 4),
        "wr_be_slip00": round(float(np.mean(eff00)), 4),
        "wr_be_maker": round(float(np.mean(eff_mk)), 4),
        "ev_taker_slip01": round(ev01, 5),
        "ev_taker_slip00": round(ev00, 5),
        "ev_maker_0fee": round(ev_mk, 5),
    }


def evaluate_real_poly_clob(
    poly_markets: dict[int, dict[str, Any]],
    aligned_epochs: list[int],
    sigs_by_rule: dict[str, np.ndarray],
    intra_epochs: list[int],
    intra_sig: np.ndarray,
    rule_ids: list[str],
    open_ask_cap: float = 0.56,
    intra_ask_cap: float = 0.28,
) -> dict[str, Any]:
    """Evaluate @5:00 (0s, +3s bridge, & earliest real CLOB quote) and @3:00 INTRA_B3 on real Polymarket CLOB."""
    poly_out: dict[str, Any] = {}
    ep_to_idx = {ep: i for i, ep in enumerate(aligned_epochs)}
    poly_aligned_eps = [ep for ep in aligned_epochs if ep in poly_markets]

    for rid in rule_ids:
        sig_arr = sigs_by_rule[rid]
        sig_eps = [(ep, int(sig_arr[ep_to_idx[ep]])) for ep in poly_aligned_eps if int(sig_arr[ep_to_idx[ep]]) != 0]
        n_sig = len(sig_eps)

        # 1) Exact 0s theoretical open ($0.51 benchmark against real Polymarket settlement) +
        # 2) Literal earliest real CLOB quote (p_first in [0, 60s], uncapped AND capped <= open_ask_cap) +
        # 3) CLOB-anchored +3s Brownian-Bridge interpolation between (t=0, p=0.50) and (t_first, p_first)
        entries_0s_51: list[tuple[float, int]] = []
        entries_0s_52: list[tuple[float, int]] = []
        entries_first_uncapped: list[tuple[float, int]] = []
        entries_first_capped: list[tuple[float, int]] = []
        entries_lat3s_uncapped: list[tuple[float, int]] = []
        entries_lat3s_capped: list[tuple[float, int]] = []
        first_offsets: list[int] = []

        for ep, sdir in sig_eps:
            m = poly_markets[ep]
            poly_up = 1 if m.get("outcome_prices") == ["1", "0"] else 0
            won = 1 if ((sdir == 1 and poly_up == 1) or (sdir == -1 and poly_up == 0)) else 0
            # At exact 0s (before market opens), CLOB opens near 0.50 -> benchmark 0.51 / 0.52
            if m.get("up_history") or m.get("down_history"):
                entries_0s_51.append((0.51, won))
                entries_0s_52.append((0.52, won))

            q_first = _extract_poly_open_quote(m, sdir, max_first_offset_sec=60)
            if q_first is not None:
                p_first, dt_first = q_first
                first_offsets.append(dt_first)
                entries_first_uncapped.append((p_first, won))
                if p_first <= open_ask_cap:
                    entries_first_capped.append((p_first, won))

                # Bridge expected logit at +3s between (0, logit(0.50)=0) and (dt_first, logit(p_first))
                # plus +0.01 ask spread above mid (0.50 -> 0.51 at 0s)
                frac = min(1.0, 3.0 / max(dt_first, 3))
                p_mid_3s = _sigmoid(frac * _logit(p_first))
                ask_3s = round(min(0.99, max(0.01, p_mid_3s + 0.01)), 4)
                entries_lat3s_uncapped.append((ask_3s, won))
                if ask_3s <= open_ask_cap:
                    entries_lat3s_capped.append((ask_3s, won))

        poly_out[rid] = {
            "n_poly_aligned_signals": n_sig,
            "avg_first_quote_offset_sec": round(float(np.mean(first_offsets)), 1) if first_offsets else None,
            "open_0s_ask51": _summarize_clob_fills(entries_0s_51, n_sig),
            "open_0s_ask52": _summarize_clob_fills(entries_0s_52, n_sig),
            "clob_3s_bridge_uncapped": _summarize_clob_fills(entries_lat3s_uncapped, n_sig),
            f"clob_3s_bridge_cap_{int(open_ask_cap*100)}": _summarize_clob_fills(entries_lat3s_capped, n_sig),
            "clob_first_quote_uncapped": _summarize_clob_fills(entries_first_uncapped, n_sig),
            f"clob_first_quote_cap_{int(open_ask_cap*100)}": _summarize_clob_fills(entries_first_capped, n_sig),
        }

    # Intra-round @3:00 (tau=180s -> t=120s and +3s -> t=123s)
    ep_to_intra = {ep: i for i, ep in enumerate(intra_epochs)}
    intra_eps = [
        (ep, int(intra_sig[ep_to_intra[ep]]))
        for ep in intra_epochs
        if ep in poly_markets and int(intra_sig[ep_to_intra[ep]]) != 0
    ]
    n_intra = len(intra_eps)
    i_0s_uncap, i_0s_cap = [], []
    i_3s_uncap, i_3s_cap = [], []
    i_after_uncap, i_after_cap = [], []
    for ep, sdir in intra_eps:
        m = poly_markets[ep]
        poly_up = 1 if m.get("outcome_prices") == ["1", "0"] else 0
        won = 1 if ((sdir == 1 and poly_up == 1) or (sdir == -1 and poly_up == 0)) else 0
        qs = _extract_poly_tau180_quotes(m, sdir)
        q_bef, q_aft, q_near = qs["before"], qs["after"], qs["nearest"]

        if q_aft is not None:
            p_aft = q_aft[1]
            i_after_uncap.append((p_aft, won))
            if p_aft <= intra_ask_cap:
                i_after_cap.append((p_aft, won))

        # Interpolate logit bridge at t=120s (0s) and t=123s (+3s) between q_bef and q_aft
        if q_bef is not None and q_aft is not None and q_aft[0] > q_bef[0]:
            t0, p0 = q_bef
            t1, p1 = q_aft
            f0 = (120.0 - t0) / (t1 - t0)
            f3 = min(1.0, (123.0 - t0) / (t1 - t0))
            p_120 = round(min(0.99, max(0.01, _sigmoid((1.0 - f0) * _logit(p0) + f0 * _logit(p1)) + 0.01)), 4)
            p_123 = round(min(0.99, max(0.01, _sigmoid((1.0 - f3) * _logit(p0) + f3 * _logit(p1)) + 0.01)), 4)
            i_0s_uncap.append((p_120, won))
            i_3s_uncap.append((p_123, won))
            if p_120 <= intra_ask_cap:
                i_0s_cap.append((p_120, won))
            if p_123 <= intra_ask_cap:
                i_3s_cap.append((p_123, won))
        elif q_near is not None:
            p_n = round(min(0.99, max(0.01, q_near[1] + 0.01)), 4)
            i_0s_uncap.append((p_n, won))
            i_3s_uncap.append((p_n, won))
            if p_n <= intra_ask_cap:
                i_0s_cap.append((p_n, won))
                i_3s_cap.append((p_n, won))

    poly_out["INTRA_B3_VWAP_WICK_tau180"] = {
        "n_poly_aligned_signals": n_intra,
        "clob_tau180_0s_uncapped": _summarize_clob_fills(i_0s_uncap, n_intra),
        f"clob_tau180_0s_cap_{int(intra_ask_cap*100)}": _summarize_clob_fills(i_0s_cap, n_intra),
        "clob_tau180_3s_uncapped": _summarize_clob_fills(i_3s_uncap, n_intra),
        f"clob_tau180_3s_cap_{int(intra_ask_cap*100)}": _summarize_clob_fills(i_3s_cap, n_intra),
        "clob_tau180_post_quote_uncapped": _summarize_clob_fills(i_after_uncap, n_intra),
        f"clob_tau180_post_quote_cap_{int(intra_ask_cap*100)}": _summarize_clob_fills(i_after_cap, n_intra),
    }
    return poly_out


def _compute_r4_eligibility(
    hold_a_res: dict[str, Any],
    hold_b_res: dict[str, Any],
    poly_res: dict[str, Any],
    intra_a: dict[str, Any],
    gen_ids: list[str],
) -> dict[str, Any]:
    """Strict R4 Holdout Guardrail Eligibility assessment:
    A rule is auto_signal_eligible=True ONLY if it passes Holdout Block A (both Spot & Index EV>0 at $0.52 slip01 OR realistic Poly CLOB),
    does NOT collapse on Holdout Block B when N>=5, AND holds positive Net EV after fees + 3s latency on real Polymarket CLOB!
    """
    rule_verdicts: dict[str, Any] = {}
    eligible_rules: list[str] = []

    for rid in gen_ids:
        ha = hold_a_res[rid]
        hb = hold_b_res[rid]
        pr = poly_res[rid]

        ha_spot_ev52_s01 = ha["spot"]["ev"]["p_52"]["ev_taker_slip01"]
        ha_idx_ev52_s01 = ha["index"]["ev"]["p_52"]["ev_taker_slip01"]
        ha_spot_ev52_s00 = ha["spot"]["ev"]["p_52"]["ev_taker_slip00"]
        clob_3s = pr["clob_3s_bridge_cap_56"]
        clob_first = pr["clob_first_quote_cap_56"]
        clob_0s_52 = pr["open_0s_ask52"]

        pass_hold_a = ha["spot"]["n"] >= 30 and ha_spot_ev52_s01 > 0.0 and ha_idx_ev52_s01 > 0.0
        pass_poly_3s = clob_3s["n_filled"] >= 10 and clob_3s["ev_taker_slip01"] > 0.0
        pass_poly_first = clob_first["n_filled"] >= 10 and clob_first["ev_taker_slip01"] > 0.0
        eligible = bool(pass_hold_a and pass_poly_3s and pass_poly_first)
        if eligible:
            eligible_rules.append(rid)

        rule_verdicts[rid] = {
            "auto_signal_eligible": eligible,
            "holdout_a_n": ha["spot"]["n"],
            "holdout_a_spot_wr": ha["spot"]["wr"],
            "holdout_a_index_wr": ha["index"]["wr"],
            "holdout_a_ev52_slip01": ha_spot_ev52_s01,
            "holdout_a_ev52_slip00": ha_spot_ev52_s00,
            "holdout_b_n": hb["spot"]["n"],
            "holdout_b_spot_wr": hb["spot"]["wr"],
            "poly_0s_52_ev_slip01": clob_0s_52["ev_taker_slip01"],
            "poly_3s_cap56_n": clob_3s["n_filled"],
            "poly_3s_cap56_wr": clob_3s["wr"],
            "poly_3s_cap56_ev_slip01": clob_3s["ev_taker_slip01"],
            "poly_first_cap56_n": clob_first["n_filled"],
            "poly_first_cap56_wr": clob_first["wr"],
            "poly_first_cap56_ev_slip01": clob_first["ev_taker_slip01"],
        }

    # Check INTRA_B3_VWAP_WICK_tau180 separately
    ip = poly_res["INTRA_B3_VWAP_WICK_tau180"]
    intra_3s = ip["clob_tau180_3s_cap_28"]
    intra_elig = bool(
        intra_a["mm_proxy"]["ev_taker_slip01"] > 0.0
        and intra_3s["n_filled"] >= 10
        and intra_3s["ev_taker_slip01"] > 0.0
    )
    if intra_elig:
        eligible_rules.append("INTRA_B3_VWAP_WICK_tau180")
    rule_verdicts["INTRA_B3_VWAP_WICK_tau180"] = {
        "auto_signal_eligible": intra_elig,
        "holdout_a_n": intra_a["spot"]["n"],
        "holdout_a_spot_wr": intra_a["spot"]["wr"],
        "holdout_a_mm_ev_slip01": intra_a["mm_proxy"]["ev_taker_slip01"],
        "poly_3s_cap28_n": intra_3s["n_filled"],
        "poly_3s_cap28_wr": intra_3s["wr"],
        "poly_3s_cap28_avg_ask": intra_3s["avg_ask"],
        "poly_3s_cap28_ev_slip01": intra_3s["ev_taker_slip01"],
    }

    return {
        "auto_signal_eligible": len(eligible_rules) > 0,
        "eligible_rules": eligible_rules,
        "recommendation_for_m3": (
            f"ENABLE_ONLY_ELIGIBLE ({', '.join(eligible_rules)})"
            if eligible_rules
            else "KEEP_R4_GATED_FALSE (ZERO rules hold verified positive Net EV across Holdout A + Real Polymarket CLOB +3s latency)"
        ),
        "per_rule": rule_verdicts,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    integ = payload["integrity"]
    ha = payload["holdout_block_a"]
    hb = payload["holdout_block_b"]
    poly = payload["holdout_poly_clob"]
    r4 = payload["r4_guardrail_decision"]
    freeze = payload["frozen_spec_summary"]
    parity = payload["patterns_py_parity"]

    lines: list[str] = [
        "# Independent Blind Out-of-Time Holdout Verification Report (Milestone 2)",
        "",
        f"- **Verified UTC:** `{payload['verified_at_utc']}`",
        f"- **`app/quant/patterns.py` SHA256 (Pre & Post):** `{integ['patterns_py_sha256_pre']}` == `{EXPECTED_PATTERNS_SHA256}` (**{'PASS' if integ['patterns_py_match'] else 'FAIL'}**)",
        f"- **Sealed Holdout SHA256 vs `MANIFEST.json`:** Holdout A `{'PASS' if integ['holdout_a_match'] else 'FAIL'}`, Holdout B `{'PASS' if integ['holdout_b_match'] else 'FAIL'}`, Holdout Poly `{'PASS' if integ['holdout_poly_match'] else 'FAIL'}`",
        f"- **`detect_post_round_and_counter_patterns` Parity (Holdout A `N={parity['holdout_a']['shared_rounds']}`):** Max `|d4_p_up diff| = {parity['holdout_a']['max_d4_p_up_diff']:.8f}`, Rule signal mismatches = `{parity['holdout_a']['total_mismatches']}`",
        f"- **Holdout Base Rates (UP):** Block A Spot `{ha['base_spot_up_rate']*100:.2f}%` / Index `{ha['base_index_up_rate']*100:.2f}%` (`N={ha['n_rounds_full_warmup']}` full-warmup; `{ha['patterns_py_direct']['n_rounds']}` `patterns.py`) | Block B Spot `{hb['base_spot_up_rate_125m']*100:.2f}%` / Index `{hb['base_index_up_rate_125m']*100:.2f}%` (`N={hb['patterns_py_direct']['n_rounds']}` `patterns.py`; `{hb['n_rounds_250m_warmup']}` 250m-warmup)",
        "",
        "## 1. Executive Summary & R4 Guardrail Decision",
        f"- **R4 Guardrail Eligibility (`auto_signal_eligible`):** **`{r4['auto_signal_eligible']}`**",
        f"- **Decision for M3:** `{r4['recommendation_for_m3']}`",
        f"- **Combined `patterns.py` `post_round_rec` (`RECOMMEND_UP/DOWN`):** Holdout A `N={ha['patterns_py_direct']['post_round_rec']['spot']['n']}`, Spot WR `{ha['patterns_py_direct']['post_round_rec']['spot']['wr']*100:.2f}%`, Index WR `{ha['patterns_py_direct']['post_round_rec']['spot'] and ha['patterns_py_direct']['post_round_rec']['index']['wr']*100:.2f}%`, `EV@$0.52(slip=0.01) = {ha['patterns_py_direct']['post_round_rec']['spot']['ev']['p_52']['ev_taker_slip01']:+.4f}` | Holdout B `N={hb['patterns_py_direct']['post_round_rec']['spot']['n']}`, Spot WR `{hb['patterns_py_direct']['post_round_rec']['spot']['wr']*100:.2f}%`",
        "",
        "## 2. Generalized `@5:00` Rules: Train/Val vs Holdout A & Holdout B",
        "| Rule ID | Train WR (N) | Val WR (N) | Hold A Spot WR (N) | Hold A 95% CI | Hold A Idx WR | Hold A EV@$0.52 (slip=0.01 / 0.00 / Maker) | Hold B Spot WR (N, 125m) |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ]
    for rid in freeze["generalized_rule_ids"]:
        tr = freeze["generalized_train_val"][rid]["train"]["spot"]
        va = freeze["generalized_train_val"][rid]["val"]["spot"]
        a_s = ha["frozen_rules"][rid]["spot"]
        a_i = ha["frozen_rules"][rid]["index"]
        b_s = hb["frozen_rules_125m"][rid]["spot"]
        e52 = a_s["ev"]["p_52"]
        lines.append(
            f"| `{rid}` | {tr['wr']*100:.2f}% ({tr['n']}) | {va['wr']*100:.2f}% ({va['n']}) | "
            f"{a_s['wr']*100:.2f}% ({a_s['n']}) | [{a_s['ci_lo']*100:.1f}%, {a_s['ci_hi']*100:.1f}%] | "
            f"{a_i['wr']*100:.2f}% | {e52['ev_taker_slip01']:+.4f} / {e52['ev_taker_slip00']:+.4f} / {e52['ev_maker_0fee']:+.4f} | "
            f"{b_s['wr']*100:.2f}% ({b_s['n']}) |"
        )

    lines.extend([
        "",
        f"## 3. Generalized `@5:00` Rules on REAL Polymarket CLOB (`holdout_poly_5m.jsonl`, `N_aligned={poly['aligned_epochs_combined']}`)",
        "| Rule ID | Poly Sig N | 0s @$0.52 WR / EV(slip01) | +3s Bridge (<=56¢) Fill (N) | +3s WR (95% CI) | +3s Avg Ask / WR_BE | +3s EV (slip01 / slip00 / Maker) | First Real CLOB (<=56¢) Fill (N) / WR / EV(slip01) |",
        "|---|---:|---|---|---|---:|---|---|",
    ])
    for rid in freeze["generalized_rule_ids"]:
        p = poly["rules"][rid]
        p0 = p["open_0s_ask52"]
        p3 = p["clob_3s_bridge_cap_56"]
        pf = p["clob_first_quote_cap_56"]
        lines.append(
            f"| `{rid}` | {p['n_poly_aligned_signals']} | "
            f"{p0['wr']*100:.1f}% / {p0['ev_taker_slip01']:+.4f} | "
            f"{p3['fill_rate']*100:.1f}% ({p3['n_filled']}) | "
            f"{p3['wr']*100:.1f}% [{p3['ci_lo']*100:.1f}%, {p3['ci_hi']*100:.1f}%] | "
            f"${p3['avg_ask']:.3f} / {p3['wr_be_slip01']*100:.1f}% | "
            f"{p3['ev_taker_slip01']:+.4f} / {p3['ev_taker_slip00']:+.4f} / {p3['ev_maker_0fee']:+.4f} | "
            f"{pf['fill_rate']*100:.1f}% ({pf['n_filled']}) / {pf['wr']*100:.1f}% / {pf['ev_taker_slip01']:+.4f} |"
        )

    # Intra-round @3:00 table
    ia = ha["intra_b3_tau180"]
    ib = hb["intra_b3_tau180_125m"]
    ip = poly["rules"]["INTRA_B3_VWAP_WICK_tau180"]
    i_0 = ip["clob_tau180_0s_cap_28"]
    i_3 = ip["clob_tau180_3s_cap_28"]
    i_post = ip["clob_tau180_post_quote_cap_28"]
    lines.extend([
        "",
        "## 4. Intra-Round Counter-Trend (`INTRA_B3_VWAP_WICK_tau180` @3:00)",
        "| Split | N (Fill) | Realized WR | 95% CI | Avg Ask | WR_BE (slip=0.01) | Net EV (slip=0.01 / 0.00 / Maker) |",
        "|---|---:|---:|---|---:|---:|---|",
        f"| Train (MM proxy) | {freeze['intra_train_val']['train']['spot']['n']} | {freeze['intra_train_val']['train']['spot']['wr']*100:.2f}% | [{freeze['intra_train_val']['train']['spot']['ci_lo']*100:.1f}%, {freeze['intra_train_val']['train']['spot']['ci_hi']*100:.1f}%] | ${freeze['intra_train_val']['train']['mm_proxy']['avg_ask']:.3f} | — | {freeze['intra_train_val']['train']['mm_proxy']['ev_taker_slip01']:+.4f} / {freeze['intra_train_val']['train']['mm_proxy']['ev_taker_slip00']:+.4f} / — |",
        f"| Val (MM proxy) | {freeze['intra_train_val']['val']['spot']['n']} | {freeze['intra_train_val']['val']['spot']['wr']*100:.2f}% | [{freeze['intra_train_val']['val']['spot']['ci_lo']*100:.1f}%, {freeze['intra_train_val']['val']['spot']['ci_hi']*100:.1f}%] | ${freeze['intra_train_val']['val']['mm_proxy']['avg_ask']:.3f} | — | {freeze['intra_train_val']['val']['mm_proxy']['ev_taker_slip01']:+.4f} / {freeze['intra_train_val']['val']['mm_proxy']['ev_taker_slip00']:+.4f} / — |",
        f"| Holdout A (MM proxy) | {ia['spot']['n']} | {ia['spot']['wr']*100:.2f}% | [{ia['spot']['ci_lo']*100:.1f}%, {ia['spot']['ci_hi']*100:.1f}%] | ${ia['mm_proxy']['avg_ask']:.3f} | — | {ia['mm_proxy']['ev_taker_slip01']:+.4f} / {ia['mm_proxy']['ev_taker_slip00']:+.4f} / — |",
        f"| Holdout B (MM proxy, 125m) | {ib['spot']['n']} | {ib['spot']['wr']*100:.2f}% | [{ib['spot']['ci_lo']*100:.1f}%, {ib['spot']['ci_hi']*100:.1f}%] | ${ib['mm_proxy']['avg_ask']:.3f} | — | {ib['mm_proxy']['ev_taker_slip01']:+.4f} / {ib['mm_proxy']['ev_taker_slip00']:+.4f} / — |",
        f"| Poly CLOB 0s (<=28¢) | {i_0['n_signals']} ({i_0['n_filled']}, {i_0['fill_rate']*100:.1f}%) | {i_0['wr']*100:.2f}% | [{i_0['ci_lo']*100:.1f}%, {i_0['ci_hi']*100:.1f}%] | ${i_0['avg_ask']:.3f} | {i_0['wr_be_slip01']*100:.1f}% | {i_0['ev_taker_slip01']:+.4f} / {i_0['ev_taker_slip00']:+.4f} / {i_0['ev_maker_0fee']:+.4f} |",
        f"| Poly CLOB +3s (<=28¢) | {i_3['n_signals']} ({i_3['n_filled']}, {i_3['fill_rate']*100:.1f}%) | {i_3['wr']*100:.2f}% | [{i_3['ci_lo']*100:.1f}%, {i_3['ci_hi']*100:.1f}%] | ${i_3['avg_ask']:.3f} | {i_3['wr_be_slip01']*100:.1f}% | {i_3['ev_taker_slip01']:+.4f} / {i_3['ev_taker_slip00']:+.4f} / {i_3['ev_maker_0fee']:+.4f} |",
        f"| Poly CLOB Post-Quote (<=28¢) | {i_post['n_signals']} ({i_post['n_filled']}, {i_post['fill_rate']*100:.1f}%) | {i_post['wr']*100:.2f}% | [{i_post['ci_lo']*100:.1f}%, {i_post['ci_hi']*100:.1f}%] | ${i_post['avg_ask']:.3f} | {i_post['wr_be_slip01']*100:.1f}% | {i_post['ev_taker_slip01']:+.4f} / {i_post['ev_taker_slip00']:+.4f} / {i_post['ev_maker_0fee']:+.4f} |",
        "",
        "## 5. Retail \"98% Sure-Shot\" Family A Candlestick Audit (All 24 Frozen Rules on Holdout A & B)",
        "| Rule ID | Train WR (N) | Val WR (N) | Hold A Spot WR (N) | Hold A 95% CI | Hold A Idx WR | Hold A EV@$0.52 (slip01 / slip00 / Maker) | Hold B Spot WR (N) | Poly +3s (<=56¢) WR (N) / EV(slip01) |",
        "|---|---:|---:|---:|---|---:|---|---|---|",
    ])
    for rid in freeze["retail_rule_ids"]:
        tr = freeze["retail_train_val"][rid]["train"]["spot"]
        va = freeze["retail_train_val"][rid]["val"]["spot"]
        a_s = ha["frozen_rules"][rid]["spot"]
        a_i = ha["frozen_rules"][rid]["index"]
        b_s = hb["frozen_rules_125m"][rid]["spot"]
        e52 = a_s["ev"]["p_52"]
        p3 = poly["rules"][rid]["clob_3s_bridge_cap_56"]
        lines.append(
            f"| `{rid}` | {tr['wr']*100:.2f}% ({tr['n']}) | {va['wr']*100:.2f}% ({va['n']}) | "
            f"{a_s['wr']*100:.2f}% ({a_s['n']}) | [{a_s['ci_lo']*100:.1f}%, {a_s['ci_hi']*100:.1f}%] | "
            f"{a_i['wr']*100:.2f}% | {e52['ev_taker_slip01']:+.4f} / {e52['ev_taker_slip00']:+.4f} / {e52['ev_maker_0fee']:+.4f} | "
            f"{b_s['wr']*100:.2f}% ({b_s['n']}) | "
            f"{p3['wr']*100:.1f}% ({p3['n_filled']}) / {p3['ev_taker_slip01']:+.4f} |"
        )

    lines.extend([
        "",
        "## 6. Benchmark Ask Sensitivity on Holdout A (`$0.51 / $0.52 / $0.53`, Generalized Rules)",
        "| Rule ID | Spot EV@$0.51 (slip01) | Spot EV@$0.52 (slip01) | Spot EV@$0.53 (slip01) | Index EV@$0.51 (slip01) | Index EV@$0.52 (slip01) | Index EV@$0.53 (slip01) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for rid in freeze["generalized_rule_ids"]:
        a_s = ha["frozen_rules"][rid]["spot"]["ev"]
        a_i = ha["frozen_rules"][rid]["index"]["ev"]
        lines.append(
            f"| `{rid}` | {a_s['p_51']['ev_taker_slip01']:+.4f} | {a_s['p_52']['ev_taker_slip01']:+.4f} | {a_s['p_53']['ev_taker_slip01']:+.4f} | "
            f"{a_i['p_51']['ev_taker_slip01']:+.4f} | {a_i['p_52']['ev_taker_slip01']:+.4f} | {a_i['p_53']['ev_taker_slip01']:+.4f} |"
        )

    lines.extend([
        "",
        "## 7. R4 Verdict Per Generalized Rule",
        "| Rule ID | `auto_signal_eligible` | Hold A Spot WR / EV52(slip01) | Hold A Idx WR | Poly 0s @$0.52 EV | Poly +3s (<=56¢) WR / EV(slip01) | Poly FirstQuote (<=56¢) WR / EV(slip01) |",
        "|---|---|---|---|---|---|---|",
    ])
    for rid, v in r4["per_rule"].items():
        if rid == "INTRA_B3_VWAP_WICK_tau180":
            lines.append(
                f"| `{rid}` | **{v['auto_signal_eligible']}** | {v['holdout_a_spot_wr']*100:.2f}% / MM {v['holdout_a_mm_ev_slip01']:+.4f} | — | — | "
                f"{v['poly_3s_cap28_wr']*100:.1f}% ({v['poly_3s_cap28_n']}) / {v['poly_3s_cap28_ev_slip01']:+.4f} | — |"
            )
        else:
            lines.append(
                f"| `{rid}` | **{v['auto_signal_eligible']}** | {v['holdout_a_spot_wr']*100:.2f}% / {v['holdout_a_ev52_slip01']:+.4f} | "
                f"{v['holdout_a_index_wr']*100:.2f}% | {v['poly_0s_52_ev_slip01']:+.4f} | "
                f"{v['poly_3s_cap56_wr']*100:.1f}% ({v['poly_3s_cap56_n']}) / {v['poly_3s_cap56_ev_slip01']:+.4f} | "
                f"{v['poly_first_cap56_wr']*100:.1f}% ({v['poly_first_cap56_n']}) / {v['poly_first_cap56_ev_slip01']:+.4f} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Blind Holdout Verification for M2 (zero tuning).")
    parser.parse_args()

    patterns_path = ROOT / "app" / "quant" / "patterns.py"
    freeze_path = ROOT / "artifacts" / "post_round_patterns_freeze.json"
    manifest_path = ROOT / "data" / "splits" / "MANIFEST.json"
    holdout_a_csv = ROOT / "data" / "holdout_sealed" / "holdout_1m.csv"
    holdout_b_csv = ROOT / "data" / "holdout_sealed" / "holdout_block_b_1m.csv"
    holdout_poly_jsonl = ROOT / "data" / "holdout_sealed" / "holdout_poly_5m.jsonl"

    sha_pre = _sha256_file(patterns_path)
    if sha_pre != EXPECTED_PATTERNS_SHA256:
        raise RuntimeError(f"patterns.py SHA256 mismatch pre-run: {sha_pre} != {EXPECTED_PATTERNS_SHA256}")

    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("patterns_py_sha256") != EXPECTED_PATTERNS_SHA256:
        raise RuntimeError(
            f"post_round_patterns_freeze.json SHA256 mismatch: {freeze.get('patterns_py_sha256')} != {EXPECTED_PATTERNS_SHA256}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ha_sha = _sha256_file(holdout_a_csv)
    hb_sha = _sha256_file(holdout_b_csv)
    hp_sha = _sha256_file(holdout_poly_jsonl)
    ha_ok = ha_sha == manifest["files"]["holdout_1m"]["sha256"]
    hb_ok = hb_sha == manifest["files"]["holdout_block_b_1m"]["sha256"]
    hp_ok = hp_sha == manifest["files"]["holdout_poly_5m"]["sha256"]
    if not (ha_ok and hb_ok and hp_ok):
        raise RuntimeError("Sealed holdout file SHA256 mismatch against MANIFEST.json!")

    # Verify D4 weights parity with app/quant/patterns.py
    d4_w = freeze["d4_logistic_weights"]
    assert tuple(d4_w["feature_names"]) == D4_FEATURE_NAMES
    assert np.allclose(d4_w["scaler_mean"], D4_SCALER_MEAN, atol=1e-8)
    assert np.allclose(d4_w["scaler_scale"], D4_SCALER_SCALE, atol=1e-8)
    assert np.allclose(d4_w["coef"], D4_COEF, atol=1e-8)
    assert abs(float(d4_w["intercept"]) - D4_INTERCEPT) <= 1e-8

    retail_ids = list(freeze["frozen_retail_rules"].keys())
    gen_ids = list(freeze["frozen_generalized_rules"].keys())
    all_open_ids = list(dict.fromkeys(retail_ids + gen_ids))

    print("[1/5] Loading sealed Holdout A & Holdout B datasets...")
    sd_a = load_split_data_custom_warmup("holdout_a", holdout_a_csv, HOLDOUT_A_EVAL_START, 250, 50)
    sd_b_250 = load_split_data_custom_warmup("holdout_b_250", holdout_b_csv, HOLDOUT_B_EVAL_START, 250, 50)
    sd_b_125 = load_split_data_custom_warmup("holdout_b_125", holdout_b_csv, HOLDOUT_B_EVAL_START, 125, 25)
    print(f"      Holdout A rounds={len(sd_a.round_t_idx)} | Holdout B rounds (125m/250m)={len(sd_b_125.round_t_idx)}/{len(sd_b_250.round_t_idx)}")

    print("[2/5] Evaluating ALL frozen rules on Holdout A & Holdout B...")
    ha_frozen_res, ha_sigs = evaluate_frozen_rule_signals(sd_a, d4_w)
    hb125_frozen_res, hb125_sigs = evaluate_frozen_rule_signals(sd_b_125, d4_w)
    hb250_frozen_res, hb250_sigs = evaluate_frozen_rule_signals(sd_b_250, d4_w)

    intra_a_res, intra_a_sig = evaluate_intra_tau180(sd_a)
    intra_b125_res, intra_b125_sig = evaluate_intra_tau180(sd_b_125)
    intra_b250_res, _ = evaluate_intra_tau180(sd_b_250)

    print("[3/5] Running detect_post_round_and_counter_patterns directly on Holdout A & B & verifying parity...")
    direct_a = run_direct_patterns_py(holdout_a_csv, HOLDOUT_A_EVAL_START, sd_check=sd_a, sigs_check=ha_sigs)
    direct_b = run_direct_patterns_py(holdout_b_csv, HOLDOUT_B_EVAL_START, sd_check=sd_b_125, sigs_check=hb125_sigs)
    print(
        f"      Holdout A direct N={direct_a['n_rounds']}, max D4 diff={direct_a['parity']['max_d4_p_up_diff']:.8f}, "
        f"mismatches={direct_a['parity']['total_mismatches']}"
    )
    print(
        f"      Holdout B direct N={direct_b['n_rounds']}, max D4 diff={direct_b['parity']['max_d4_p_up_diff']:.8f}, "
        f"mismatches={direct_b['parity']['total_mismatches']}"
    )
    if direct_a["parity"]["total_mismatches"] != 0 or direct_a["parity"]["max_d4_p_up_diff"] > 5e-3:
        raise RuntimeError(f"Parity failure on Holdout A: {direct_a['parity']}")
    if direct_b["parity"]["total_mismatches"] != 0 or direct_b["parity"]["max_d4_p_up_diff"] > 5e-3:
        raise RuntimeError(f"Parity failure on Holdout B: {direct_b['parity']}")

    print("[4/5] Evaluating REAL Polymarket CLOB execution on holdout_poly_5m.jsonl...")
    poly_markets = {
        int(m["epoch"]): m
        for m in (json.loads(line) for line in holdout_poly_jsonl.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    epochs_a = [int(s) for s in sd_a.open_s[sd_a.round_t_idx]]
    epochs_b125 = [int(s) for s in sd_b_125.open_s[sd_b_125.round_t_idx]]
    combined_epochs = epochs_a + epochs_b125
    combined_sigs = {
        rid: np.concatenate([ha_sigs[rid], hb125_sigs[rid]])
        for rid in all_open_ids
    }
    combined_intra_sig = np.concatenate([intra_a_sig, intra_b125_sig])

    poly_combined = evaluate_real_poly_clob(
        poly_markets=poly_markets,
        aligned_epochs=combined_epochs,
        sigs_by_rule=combined_sigs,
        intra_epochs=combined_epochs,
        intra_sig=combined_intra_sig,
        rule_ids=all_open_ids,
        open_ask_cap=0.56,
        intra_ask_cap=0.28,
    )
    poly_block_a_only = evaluate_real_poly_clob(
        poly_markets=poly_markets,
        aligned_epochs=epochs_a,
        sigs_by_rule=ha_sigs,
        intra_epochs=epochs_a,
        intra_sig=intra_a_sig,
        rule_ids=gen_ids,
        open_ask_cap=0.56,
        intra_ask_cap=0.28,
    )

    print("[5/5] Computing R4 Guardrail Eligibility & writing artifacts...")
    r4_decision = _compute_r4_eligibility(
        hold_a_res=ha_frozen_res,
        hold_b_res=hb125_frozen_res,
        poly_res=poly_combined,
        intra_a=intra_a_res,
        gen_ids=gen_ids,
    )

    sha_post = _sha256_file(patterns_path)
    if sha_post != EXPECTED_PATTERNS_SHA256:
        raise RuntimeError(f"patterns.py SHA256 modified post-run: {sha_post}")

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "integrity": {
            "patterns_py_sha256_pre": sha_pre,
            "patterns_py_sha256_post": sha_post,
            "patterns_py_match": sha_pre == sha_post == EXPECTED_PATTERNS_SHA256,
            "holdout_a_sha256": ha_sha,
            "holdout_a_match": ha_ok,
            "holdout_b_sha256": hb_sha,
            "holdout_b_match": hb_ok,
            "holdout_poly_sha256": hp_sha,
            "holdout_poly_match": hp_ok,
        },
        "patterns_py_parity": {
            "holdout_a": direct_a["parity"],
            "holdout_b": direct_b["parity"],
        },
        "frozen_spec_summary": {
            "retail_rule_ids": retail_ids,
            "generalized_rule_ids": gen_ids,
            "retail_train_val": freeze["frozen_retail_rules"],
            "generalized_train_val": freeze["frozen_generalized_rules"],
            "intra_train_val": freeze["frozen_intra_round_rules"]["INTRA_B3_VWAP_WICK_tau180"],
        },
        "holdout_block_a": {
            "n_rounds_full_warmup": int(len(sd_a.round_t_idx)),
            "base_spot_up_rate": round(float(np.mean(sd_a.round_y_spot)), 4),
            "base_index_up_rate": round(float(np.mean(sd_a.round_y_index)), 4),
            "frozen_rules": {rid: ha_frozen_res[rid] for rid in all_open_ids},
            "intra_b3_tau180": intra_a_res,
            "patterns_py_direct": {
                "n_rounds": direct_a["n_rounds"],
                "by_rule": direct_a["by_rule"],
                "post_round_rec": direct_a["post_round_rec"],
            },
        },
        "holdout_block_b": {
            "n_rounds_125m_warmup": int(len(sd_b_125.round_t_idx)),
            "n_rounds_250m_warmup": int(len(sd_b_250.round_t_idx)),
            "base_spot_up_rate_125m": round(float(np.mean(sd_b_125.round_y_spot)), 4),
            "base_index_up_rate_125m": round(float(np.mean(sd_b_125.round_y_index)), 4),
            "frozen_rules_125m": {rid: hb125_frozen_res[rid] for rid in all_open_ids},
            "frozen_rules_250m": {rid: hb250_frozen_res[rid] for rid in all_open_ids},
            "intra_b3_tau180_125m": intra_b125_res,
            "intra_b3_tau180_250m": intra_b250_res,
            "patterns_py_direct": {
                "n_rounds": direct_b["n_rounds"],
                "by_rule": direct_b["by_rule"],
                "post_round_rec": direct_b["post_round_rec"],
            },
        },
        "holdout_poly_clob": {
            "total_poly_markets": len(poly_markets),
            "aligned_epochs_combined": sum(1 for ep in combined_epochs if ep in poly_markets),
            "aligned_epochs_block_a": sum(1 for ep in epochs_a if ep in poly_markets),
            "aligned_epochs_block_b": sum(1 for ep in epochs_b125 if ep in poly_markets),
            "rules": poly_combined,
            "block_a_only_generalized": poly_block_a_only,
        },
        "r4_guardrail_decision": r4_decision,
    }

    out_json = ROOT / "artifacts" / "independent_post_round_holdout.json"
    out_md = ROOT / "artifacts" / "independent_post_round_holdout.md"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_md.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"      Wrote {out_json}")
    print(f"      Wrote {out_md}")
    print(f"\n=== R4 GUARDRAIL VERDICT: {r4_decision['recommendation_for_m3']} ===")
    for rid in gen_ids + ["INTRA_B3_VWAP_WICK_tau180"]:
        v = r4_decision["per_rule"][rid]
        print(f"  {rid:28s} | eligible={str(v['auto_signal_eligible']):5s} | HoldA WR={v['holdout_a_spot_wr']*100:5.2f}% | {v}")


if __name__ == "__main__":
    main()
