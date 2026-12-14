from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backtest.data_loader import load_multifeed_csv, resample_klines
from app.backtest.simulator import build_round_checkpoints
from app.backtest.walk_forward import WalkForwardBacktester, compute_brier_and_ece
from app.models import BinanceSnapshot
from app.quant.binance_patterns import (
    _d5_predict_from_features,
    detect_binance_post_round_and_counter_patterns,
)
from app.quant.early_4m30 import evaluate_early_4m30
from app.quant.features import FeatureExtractor, compute_ewma_vol
from app.quant.patterns import (
    D4_COEF,
    D4_INTERCEPT,
    D4_SCALER_MEAN,
    D4_SCALER_SCALE,
    _sigmoid,
)
from app.quant.probability import ProbabilityModel
from app.quant.risk import wilson_ci
from research.discover_post_round_patterns import (
    EPS,
    SplitData,
    build_d4_feature_matrix,
    compute_ev_metrics,
    compute_taker_fee,
    evaluate_all_at_5m_open,
    load_split_data,
)
from research.train_binance_alpha import build_d5_binance_feature_matrix
from research.verify_post_round_holdout import (
    HOLDOUT_A_EVAL_START,
    HOLDOUT_B_EVAL_START,
    load_split_data_custom_warmup,
)


def _eval_binary_rule(
    sig: np.ndarray,
    y_up: np.ndarray,
    ask_price: float = 0.52,
    fee_rate: float = 0.05,
    slippage: float = 0.01,
) -> dict[str, Any]:
    active = sig != 0
    n = int(np.sum(active))
    if n == 0:
        return {
            "n": 0,
            "wins": 0,
            "wr": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "break_even_wr": round(ask_price + slippage + compute_taker_fee(ask_price, fee_rate), 4),
            "ev_post_fee": 0.0,
            "profit_factor": 0.0,
            "passes_r4_gate": False,
        }
    pred_up = sig[active] == 1
    wins_arr = np.where(pred_up, y_up[active] == 1, y_up[active] == 0)
    wins = int(np.sum(wins_arr))
    wr = wins / n
    ci_lo, ci_hi = wilson_ci(wins, n)
    cost = ask_price + slippage + compute_taker_fee(ask_price, fee_rate)
    ev = wr * 1.0 - cost
    gross_win = wins * (1.0 - cost)
    gross_loss = (n - wins) * cost
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    return {
        "n": n,
        "wins": wins,
        "wr": round(wr, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "break_even_wr": round(cost, 4),
        "ev_post_fee": round(ev, 4),
        "profit_factor": round(pf, 3),
        "passes_r4_gate": bool((ci_lo > cost) and (ev > 0.0) and (n >= 30)),
    }


def run_causality_probe() -> dict[str, Any]:
    val_csv = ROOT / "data" / "splits" / "val_1m.csv"
    spot_bars, fut_bars, idx_bars = load_multifeed_csv(val_csv)
    target_idx = min(len(spot_bars) - 20, 600)
    # Align to a 5m boundary close_time_ms + 1
    for j in range(target_idx, len(spot_bars) - 10):
        if spot_bars[j].open_time_ms % 300_000 == 0:
            target_idx = j
            break
    now_ms = spot_bars[target_idx].open_time_ms + 60_000  # 1m inside round

    fx = FeatureExtractor()
    pm = ProbabilityModel(ROOT / "artifacts" / "prob_model_weights.json")
    s5 = resample_klines(spot_bars, 5)
    s15 = resample_klines(spot_bars, 15)
    strike = spot_bars[target_idx].open
    spot_px = spot_bars[target_idx].close
    now_sec = now_ms / 1000.0

    clean_snap = BinanceSnapshot(
        spot_price=spot_px,
        futures_mark=spot_px,
        binance_index=spot_px,
        ts_ms=now_ms,
        klines_1m=spot_bars,
        klines_5m=s5,
        klines_15m=s15,
        fut_klines_1m=fut_bars,
        index_klines_1m=idx_bars,
    )
    clean_fv = fx.compute(binance=clean_snap, strike=strike, now_sec=now_sec)
    clean_prob = pm.predict(clean_fv)
    clean_scan = detect_binance_post_round_and_counter_patterns(
        bars_1m=spot_bars,
        fut_bars_1m=fut_bars,
        index_bars_1m=idx_bars,
        now_ms=now_ms,
        tau_sec=240.0,
        active_strike=strike,
        spot_price=spot_px,
        feat=clean_fv,
        settlement_venue="BINANCE_SPOT",
    )
    clean_early = evaluate_early_4m30(
        bars_1m=spot_bars,
        now_ms=now_ms,
        tau_sec=240.0,
        active_strike=strike,
        spot_price=spot_px,
        fut_bars_1m=fut_bars,
        index_bars_1m=idx_bars,
        feat=clean_fv,
    )

    # Corrupt ALL future bars >= now_ms heavily
    spot_mut = deepcopy(spot_bars)
    fut_mut = deepcopy(fut_bars)
    idx_mut = deepcopy(idx_bars)
    for arr in (spot_mut, fut_mut, idx_mut):
        for b in arr:
            if b.close_time_ms >= now_ms:
                b.open *= 1.35
                b.high *= 1.45
                b.low *= 0.65
                b.close *= 1.40
                b.volume *= 9.0
    s5_mut = resample_klines(spot_mut, 5)
    s15_mut = resample_klines(spot_mut, 15)

    mut_snap = BinanceSnapshot(
        spot_price=spot_px,
        futures_mark=spot_px,
        binance_index=spot_px,
        ts_ms=now_ms,
        klines_1m=spot_mut,
        klines_5m=s5_mut,
        klines_15m=s15_mut,
        fut_klines_1m=fut_mut,
        index_klines_1m=idx_mut,
    )
    mut_fv = fx.compute(binance=mut_snap, strike=strike, now_sec=now_sec)
    mut_prob = pm.predict(mut_fv)
    mut_scan = detect_binance_post_round_and_counter_patterns(
        bars_1m=spot_mut,
        fut_bars_1m=fut_mut,
        index_bars_1m=idx_mut,
        now_ms=now_ms,
        tau_sec=240.0,
        active_strike=strike,
        spot_price=spot_px,
        feat=mut_fv,
        settlement_venue="BINANCE_SPOT",
    )
    mut_early = evaluate_early_4m30(
        bars_1m=spot_mut,
        now_ms=now_ms,
        tau_sec=240.0,
        active_strike=strike,
        spot_price=spot_px,
        fut_bars_1m=fut_mut,
        index_bars_1m=idx_mut,
        feat=mut_fv,
    )

    def _numeric_diffs(a: Any, b: Any, path: str = "") -> list[float]:
        out: list[float] = []
        if isinstance(a, dict) and isinstance(b, dict):
            for k in a:
                if k in b and k not in ("eval_latency_ms",):
                    out.extend(_numeric_diffs(a[k], b[k], f"{path}.{k}"))
        elif isinstance(a, list) and isinstance(b, list):
            for idx_item, (xa, xb) in enumerate(zip(a, b)):
                out.extend(_numeric_diffs(xa, xb, f"{path}[{idx_item}]"))
        elif isinstance(a, (int, float)) and not isinstance(a, bool):
            out.append(abs(float(a) - float(b)))
        return out

    diffs = (
        _numeric_diffs(clean_fv.model_dump(), mut_fv.model_dump())
        + _numeric_diffs(clean_prob.model_dump(), mut_prob.model_dump())
        + _numeric_diffs(clean_scan.model_dump(), mut_scan.model_dump())
        + _numeric_diffs(clean_early.model_dump(), mut_early.model_dump())
    )
    max_diff = max(diffs) if diffs else 0.0
    return {
        "fields_checked": len(diffs),
        "max_abs_diff": float(max_diff),
        "strictly_zero_leak": bool(max_diff == 0.0 and clean_scan.post_round_rec.rule_id == mut_scan.post_round_rec.rule_id),
    }


def run_walk_forward_kill_switch_check() -> dict[str, Any]:
    train_csv = ROOT / "data" / "splits" / "train_1m.csv"
    val_csv = ROOT / "data" / "splits" / "val_1m.csv"
    tr_b, _, _ = load_multifeed_csv(train_csv)
    va_b, _, _ = load_multifeed_csv(val_csv)
    combined = sorted({b.open_time_ms: b for b in (tr_b + va_b)}.values(), key=lambda x: x.open_time_ms)
    wf = WalkForwardBacktester(n_folds=5, purge_gap_sec=3600)
    res = wf.run(combined, profile_name="ULTRA_STRICT", save_artifacts=False)
    oos = res["oos_aggregate"]
    raw_pnl = float(oos["net_pnl_usdt_1x"])
    kill = oos["with_kill_switches"]
    kill_pnl = float(kill["net_pnl_usdt"])
    ratio = (kill_pnl / raw_pnl) if raw_pnl > 0 else (1.0 if kill_pnl >= raw_pnl else 0.0)
    return {
        "oos_1x": {
            "signals": oos["signals"],
            "win_rate": oos["win_rate"],
            "profit_factor": oos["profit_factor"],
            "net_pnl_usdt": raw_pnl,
            "max_drawdown_pct": oos["max_drawdown_pct"],
        },
        "oos_with_kill_switches": kill,
        "kill_to_raw_ratio": round(ratio, 4),
        "passes_085_gate": bool(kill_pnl >= 0.85 * raw_pnl if raw_pnl > 0 else kill_pnl >= raw_pnl),
    }


def _d4_probs_from_sd(sd: SplitData) -> np.ndarray:
    X, _ = build_d4_feature_matrix(sd)
    Xs = np.clip((X - np.asarray(D4_SCALER_MEAN)) / np.maximum(np.asarray(D4_SCALER_SCALE), EPS), -4.5, 4.5)
    logits = Xs @ np.asarray(D4_COEF) + float(D4_INTERCEPT)
    return np.array([_sigmoid(float(v)) for v in logits], dtype=np.float64)


def _d5_probs_from_sd(sd: SplitData) -> tuple[np.ndarray, np.ndarray, float]:
    w_cfg = json.loads((ROOT / "artifacts" / "binance_d5_weights.json").read_text(encoding="utf-8"))
    X, _, casc = build_d5_binance_feature_matrix(sd)
    mu = np.asarray(w_cfg["scaler_mean"], dtype=np.float64)
    sc = np.maximum(np.asarray(w_cfg["scaler_scale"], dtype=np.float64), EPS)
    coef = np.asarray(w_cfg["coef"], dtype=np.float64)
    intercept = float(w_cfg["intercept"])
    thr = float(w_cfg["confidence_threshold"])
    Xs = np.clip((np.nan_to_num(X, nan=0.0) - mu) / sc, -4.5, 4.5)
    p = np.array([_sigmoid(float(v)) for v in (Xs @ coef + intercept)], dtype=np.float64)
    return p, casc, thr


def _eval_intra_b3_ct(sd: SplitData) -> dict[str, Any]:
    """Evaluate @3:00 (tau=180s -> t+2 closed bars inside 5m round) INTRA_B3_VWAP_WICK_tau180 with & without cascade filter."""
    idx_m2 = sd.round_t_idx + 1  # end of 2nd 1m bar (@3:00 remaining)
    sig_no_guard = np.zeros(len(sd.round_t_idx), dtype=np.int8)
    sig_with_guard = np.zeros(len(sd.round_t_idx), dtype=np.int8)
    for k, (t0, j) in enumerate(zip(sd.round_t_idx, idx_m2)):
        if j >= len(sd.c) or sd.atr14[j] <= EPS:
            continue
        strike = float(sd.o[t0])
        disp_atr = (float(sd.c[j]) - strike) / float(sd.atr14[j])
        zw60 = float(sd.z_vwap60[j])
        lw_j, uw_j, abs_j = float(sd.lw[j]), float(sd.uw[j]), float(sd.abs_body[j])
        atr_ratio_pre = float(sd.atr14[t0 - 1] / max(sd.atr100[t0 - 1], EPS))
        atr_ratio_now = float(sd.atr14[j] / max(sd.atr100[j], EPS))
        is_casc = (atr_ratio_pre >= 2.2) or (atr_ratio_now >= 2.2)
        dir_v = 0
        if zw60 <= -2.0 and disp_atr <= -1.0 and lw_j >= 1.5 * abs_j:
            dir_v = 1
        elif zw60 >= 2.0 and disp_atr >= 1.0 and uw_j >= 1.5 * abs_j:
            dir_v = -1
        if dir_v != 0:
            sig_no_guard[k] = dir_v
            if not is_casc:
                sig_with_guard[k] = dir_v
    return {
        "no_cascade_guard_spot_at_28c": _eval_binary_rule(sig_no_guard, sd.round_y_spot, ask_price=0.28),
        "with_cascade_guard_spot_at_28c": _eval_binary_rule(sig_with_guard, sd.round_y_spot, ask_price=0.28),
        "with_cascade_guard_spot_at_25c": _eval_binary_rule(sig_with_guard, sd.round_y_spot, ask_price=0.25),
        "with_cascade_guard_index_at_28c": _eval_binary_rule(sig_with_guard, sd.round_y_index, ask_price=0.28),
        "with_cascade_guard_index_at_25c": _eval_binary_rule(sig_with_guard, sd.round_y_index, ask_price=0.25),
    }


def _eval_split_rules(name: str, sd: SplitData) -> dict[str, Any]:
    i1 = sd.round_t_idx - 1
    atr_stretch = (sd.c[i1] - sd.ema20[i1]) / np.maximum(sd.atr14[i1], EPS)
    up_240 = (sd.z_vwap240[i1] <= -2.0) & (atr_stretch <= -2.0)
    dn_240 = (sd.z_vwap240[i1] >= 2.0) & (atr_stretch >= 2.0)
    up_rev = up_240 & ((sd.sgn[i1] > 0) | (sd.lw[i1] > 1.5 * sd.abs_body[i1]))
    dn_rev = dn_240 & ((sd.sgn[i1] < 0) | (sd.uw[i1] > 1.5 * sd.abs_body[i1]))
    sigs = {
        "B3_VWAP240_Z2.0_S2.0_REV": np.where(up_rev, 1, np.where(dn_rev, -1, 0)).astype(np.int8)
    }
    p_d4 = _d4_probs_from_sd(sd)
    c_d4 = np.maximum(p_d4, 1.0 - p_d4)
    sigs["D4_LOGIT_CONF_56"] = np.where(c_d4 >= 0.56, np.where(p_d4 >= 0.5, 1, -1), 0).astype(np.int8)
    sigs["D4_LOGIT_CONF_58"] = np.where(c_d4 >= 0.58, np.where(p_d4 >= 0.5, 1, -1), 0).astype(np.int8)

    p_d5, casc_d5, thr_d5 = _d5_probs_from_sd(sd)
    c_d5 = np.maximum(p_d5, 1.0 - p_d5)
    sigs["D5_BINANCE_SELECTIVE"] = np.where((c_d5 >= thr_d5) & (~casc_d5), np.where(p_d5 >= 0.5, 1, -1), 0).astype(np.int8)

    rules_to_audit = [
        "B3_VWAP240_Z2.0_S2.0_REV",
        "D4_LOGIT_CONF_56",
        "D4_LOGIT_CONF_58",
        "D5_BINANCE_SELECTIVE",
    ]
    out: dict[str, Any] = {"split": name, "n_rounds": int(len(sd.round_y_spot)), "rules": {}}
    for rid in rules_to_audit:
        s = sigs[rid]
        spot_0s = _eval_binary_rule(s, sd.round_y_spot, ask_price=0.52)
        idx_0s = _eval_binary_rule(s, sd.round_y_index, ask_price=0.52)
        # Latency +2s/+3s model: conservative Binance entry implied prob moves to $0.54 (+2s) / $0.55 (+3s)
        spot_2s = _eval_binary_rule(s, sd.round_y_spot, ask_price=0.54)
        spot_3s = _eval_binary_rule(s, sd.round_y_spot, ask_price=0.55)
        idx_2s = _eval_binary_rule(s, sd.round_y_index, ask_price=0.54)
        idx_3s = _eval_binary_rule(s, sd.round_y_index, ask_price=0.55)
        out["rules"][rid] = {
            "spot_0s_p52": spot_0s,
            "index_0s_p52": idx_0s,
            "spot_2s_p54": spot_2s,
            "spot_3s_p55": spot_3s,
            "index_2s_p54": idx_2s,
            "index_3s_p55": idx_3s,
            "dual_venue_r4_eligible": bool(spot_0s["passes_r4_gate"] and idx_0s["passes_r4_gate"]),
        }
    out["intra_ct_tau180"] = _eval_intra_b3_ct(sd)
    return out


def _eval_holdout_a_early_4m30() -> dict[str, Any]:
    ha_csv = ROOT / "data" / "holdout_sealed" / "holdout_1m.csv"
    bars, fut, idx = load_multifeed_csv(ha_csv)
    by_open = {b.open_time_ms: b for b in bars}
    epochs = sorted({b.open_time_ms // 1000 for b in bars if (b.open_time_ms % 300_000 == 0) and (b.open_time_ms // 1000 >= HOLDOUT_A_EVAL_START)})
    idx_by_open = {b.open_time_ms: b for b in idx}

    # Pre-index sliding list lookups
    open_list = [b.open_time_ms for b in bars]
    fut_open = [b.open_time_ms for b in fut]
    idx_open = [b.open_time_ms for b in idx]
    import bisect

    stats = {
        "SNIPER_4M30_CT_BLOWOFF_WICK": {"n": 0, "spot_w": 0, "idx_w": 0},
        "SNIPER_4M30_CONT_CLEAN_EDGE": {"n": 0, "spot_w": 0, "idx_w": 0},
    }
    for ep in epochs:
        start_ms = ep * 1000
        end_ms = start_ms + 240_000
        # 5th bar is end_ms (open at 4m mark) for 5m close check
        close_bar = by_open.get(end_ms)
        open_bar = by_open.get(start_ms)
        if not close_bar or not open_bar:
            continue
        now_ms = start_ms + 60_000  # @4:00 (240s remaining)
        p_b = bisect.bisect_right(open_list, now_ms)
        if p_b < 150:
            continue
        lo_b = max(0, p_b - 320)
        p_f = bisect.bisect_right(fut_open, now_ms)
        p_i = bisect.bisect_right(idx_open, now_ms)
        res = evaluate_early_4m30(
            bars_1m=bars[lo_b:p_b],
            now_ms=now_ms,
            tau_sec=240.0,
            active_strike=open_bar.open,
            spot_price=open_bar.close,
            fut_bars_1m=fut[max(0, p_f - 320):p_f],
            index_bars_1m=idx[max(0, p_i - 320):p_i],
        )
        if not res.is_valid or not res.setups:
            continue
        y_spot = 1 if close_bar.close >= open_bar.open else 0
        io = idx_by_open.get(start_ms)
        ic = idx_by_open.get(end_ms)
        y_idx = 1 if (io and ic and ic.close >= io.open) else y_spot
        for st in res.setups:
            if not st.triggered or st.setup_id not in stats:
                continue
            stats[st.setup_id]["n"] += 1
            win_s = (st.direction == "UP" and y_spot == 1) or (st.direction == "DOWN" and y_spot == 0)
            win_i = (st.direction == "UP" and y_idx == 1) or (st.direction == "DOWN" and y_idx == 0)
            stats[st.setup_id]["spot_w"] += int(win_s)
            stats[st.setup_id]["idx_w"] += int(win_i)

    out: dict[str, Any] = {}
    for sid, d in stats.items():
        n = d["n"]
        ws = d["spot_w"]
        wi = d["idx_w"]
        ask = 0.21 if "CT" in sid else 0.56
        cost = ask + 0.01 + compute_taker_fee(ask, 0.05)
        wr_s = ws / n if n else 0.0
        wr_i = wi / n if n else 0.0
        ci_s = wilson_ci(ws, n) if n else (0.0, 0.0)
        out[sid] = {
            "n": n,
            "spot_wins": ws,
            "spot_wr": round(wr_s, 4),
            "spot_ci_lo": round(ci_s[0], 4),
            "spot_ci_hi": round(ci_s[1], 4),
            "idx_wr": round(wr_i, 4),
            "eval_ask": ask,
            "ev_spot_post_fee": round(wr_s - cost, 4) if n else 0.0,
        }
    return out


def _eval_holdout_a_calibration() -> dict[str, Any]:
    ha_csv = ROOT / "data" / "holdout_sealed" / "holdout_1m.csv"
    bars, fut, idx = load_multifeed_csv(ha_csv)
    cps = [
        cp
        for cp in build_round_checkpoints(
            bars, resample_klines(bars, 5), resample_klines(bars, 15), fut_bars_1m=fut or None, index_bars_1m=idx or None
        )
        if cp.epoch >= HOLDOUT_A_EVAL_START
    ]
    model = ProbabilityModel(ROOT / "artifacts" / "prob_model_weights.json")
    horizons: dict[str, Any] = {}
    for m in (1, 2, 3, 4):
        tau = (5 - m) * 60
        sub = [cp for cp in cps if cp.checkpoint_m == m]
        p_v4 = [model.predict(cp.features).p_cal_up for cp in sub]
        p_phys = [model.predict(cp.features).p_phys_up for cp in sub]
        p_naive = [0.75 if cp.features.spot_price >= cp.strike else 0.25 for cp in sub]
        y_t = [cp.y_up for cp in sub]
        bv4, ev4 = compute_brier_and_ece(p_v4, y_t)
        bph, eph = compute_brier_and_ece(p_phys, y_t)
        bna, ena = compute_brier_and_ece(p_naive, y_t)
        horizons[f"tau_{tau}s"] = {
            "n": len(sub),
            "v4_cal_brier": bv4,
            "v4_cal_ece": ev4,
            "phys_brier": bph,
            "phys_ece": eph,
            "naive_brier": bna,
        }
    return horizons


def run_latency_benchmark() -> dict[str, Any]:
    """Measure LiveRunner 1Hz recompute_now p50/p95/max (<50ms) and @5:00 close-to-lock (<150ms)."""
    import asyncio
    import tempfile
    from app.config import Settings
    from app.engine.live_runner import LiveRunner
    from app.models import KlineBar, PolymarketSnapshot
    from app.storage.db import DatabaseRepository

    spot_bars, fut_bars, idx_bars = load_multifeed_csv(ROOT / "data" / "splits" / "val_1m.csv")
    slice_1m = spot_bars[:420]
    slice_fut = fut_bars[:420]
    slice_idx = idx_bars[:420]
    slice_5m = resample_klines(slice_1m, 5)
    rollover_ms = ((slice_1m[-1].close_time_ms + 1) // 300_000) * 300_000
    epoch = rollover_ms // 1000

    class _BenchBinance:
        def __init__(self, t_ms: int) -> None:
            self._ms = t_ms
        def get_snapshot(self, now_ms: int | None = None) -> BinanceSnapshot:
            px = slice_1m[-1].close
            return BinanceSnapshot(
                spot_price=px, futures_mark=px + 2.0, binance_index=px, ts_ms=now_ms or self._ms,
                klines_1m=slice_1m, klines_5m=slice_5m, fut_klines_1m=slice_fut, index_klines_1m=slice_idx,
                spot_connected=True, futures_connected=True, feed_age_ms=20,
            )

    class _BenchPoly:
        def get_snapshot(self, ep: int, **kwargs: Any) -> PolymarketSnapshot:
            return PolymarketSnapshot(epoch=ep, slug=f"btc-5m-{ep}", status="ACTIVE", up_best_ask=0.52, down_best_ask=0.49, feed_age_ms=25)

    async def _bench() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cfg = Settings(data_dir=td_p / "d", artifacts_dir=ROOT / "artifacts", db_path=td_p / "bench.db")
            tick_ms = [rollover_ms + 50]
            runner = LiveRunner(
                settings=cfg,
                binance_feed=_BenchBinance(tick_ms[0]),
                poly_feed=_BenchPoly(),
                db=DatabaseRepository(cfg.db_path),
                enable_live_feeds=False,
                now_fn=lambda: tick_ms[0],
            )
            await runner.db.initialize()
            try:
                # Warmup cache once
                await runner.recompute_now(broadcast=False)
                # @5:00 close-to-lock fresh rollover recompute (busting scan cache via new close_ms / epoch)
                t_lock_start = time.perf_counter()
                tick_ms[0] = rollover_ms + 10
                runner.pipeline.pattern_scan_cache.clear()
                await runner.recompute_now(broadcast=False)
                close_to_lock_ms = (time.perf_counter() - t_lock_start) * 1000.0

                lat_samples: list[float] = []
                for k in range(30):
                    tick_ms[0] = rollover_ms + (k + 1) * 1000
                    t1 = time.perf_counter()
                    await runner.recompute_now(broadcast=False)
                    lat_samples.append((time.perf_counter() - t1) * 1000.0)
                arr = np.asarray(lat_samples, dtype=np.float64)
                return {
                    "samples": len(lat_samples),
                    "p50_ms": round(float(np.percentile(arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(arr, 95)), 2),
                    "max_ms": round(float(np.max(arr)), 2),
                    "close_to_lock_ms": round(close_to_lock_ms, 2),
                    "passes_50ms_loop": bool(float(np.percentile(arr, 95)) < 50.0),
                    "passes_150ms_rollover": bool(close_to_lock_ms < 150.0),
                }
            finally:
                await runner.db.close()

    return asyncio.run(_bench())


def main() -> None:
    t0 = time.perf_counter()
    print("[1/6] Causality Probe...")
    causality = run_causality_probe()
    print(f"  max_abs_diff={causality['max_abs_diff']}, zero_leak={causality['strictly_zero_leak']}")

    print("[2/6] 5-Fold Purged Walk-Forward Kill-Switch Check (Train+Val)...")
    wf_check = run_walk_forward_kill_switch_check()
    print(
        f"  Raw PnL=${wf_check['oos_1x']['net_pnl_usdt']:+.2f} vs Kill PnL=${wf_check['oos_with_kill_switches']['net_pnl_usdt']:+.2f} "
        f"(ratio={wf_check['kill_to_raw_ratio']:.3f}, pass={wf_check['passes_085_gate']})"
    )

    print("[3/6] Blind Holdout A & B Spot/Index Audit (ZERO fitting)...")
    ha_sd = load_split_data("HOLDOUT_A", ROOT / "data" / "holdout_sealed" / "holdout_1m.csv", HOLDOUT_A_EVAL_START)
    hb_sd = load_split_data_custom_warmup(
        "HOLDOUT_B", ROOT / "data" / "holdout_sealed" / "holdout_block_b_1m.csv", HOLDOUT_B_EVAL_START, min_t_bars=90, min_prev5_bars=18
    )
    ha_res = _eval_split_rules("Holdout_A", ha_sd)
    hb_res = _eval_split_rules("Holdout_B", hb_sd)
    for rid, r in ha_res["rules"].items():
        sp = r["spot_0s_p52"]
        ix = r["index_0s_p52"]
        print(
            f"  [Holdout A] {rid}: Spot {sp['wr']*100:.2f}% (N={sp['n']}, CI_lo={sp['ci_lo']*100:.1f}%, EV={sp['ev_post_fee']:+.4f}) | "
            f"Index {ix['wr']*100:.2f}% (CI_lo={ix['ci_lo']*100:.1f}%, EV={ix['ev_post_fee']:+.4f}) -> DualVenuePass={r['dual_venue_r4_eligible']}"
        )

    print("[4/6] Blind Holdout A Early @4:00 Audit...")
    early_ha = _eval_holdout_a_early_4m30()
    print(" ", json.dumps(early_ha, indent=2))

    print("[5/6] Blind Holdout A Mid-Round Calibration...")
    calib_ha = _eval_holdout_a_calibration()
    print(" ", json.dumps(calib_ha, indent=2))

    print("[6/6] Live Hot-Loop & Rollover Latency Benchmark...")
    latency_bench = run_latency_benchmark()
    print(" ", json.dumps(latency_bench, indent=2))

    metrics = {
        "causality_probe": causality,
        "walk_forward_kill_switch": wf_check,
        "holdout_a": ha_res,
        "holdout_b": hb_res,
        "holdout_a_early_4m30": early_ha,
        "holdout_a_midround_calibration": calib_ha,
        "latency_benchmark": latency_bench,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = ROOT / "artifacts" / "binance_upgrade_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
