from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backtest.data_loader import load_multifeed_csv, resample_klines
from app.backtest.simulator import build_round_checkpoints
from app.backtest.walk_forward import compute_brier_and_ece
from app.quant.probability import ProbabilityModel
from app.quant.risk import wilson_ci
from research.discover_post_round_patterns import (
    EPS,
    SplitData,
    TRAIN_EVAL_START,
    VAL_EVAL_START,
    build_d4_feature_matrix,
    compute_ev_metrics,
    load_split_data,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


def build_d5_binance_feature_matrix(sd: SplitData) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build strictly causal Binance @5:00 feature matrix (<= t-1) plus regime mask."""
    X_d4, names_d4 = build_d4_feature_matrix(sd)
    t = sd.round_t_idx
    i1 = t - 1
    i2 = t - 2

    n1 = len(sd.c)
    sigma = np.full(n1, 0.0008, dtype=np.float64)
    log_c = np.log(np.maximum(sd.c, EPS))
    r1 = np.zeros(n1, dtype=np.float64)
    r1[1:] = log_c[1:] - log_c[:-1]
    rv5_sq = np.empty(n1, dtype=np.float64)
    rv5_sq[:] = 0.0008 ** 2
    for idx in range(5, n1):
        sigma[idx] = max(0.00025, float(np.sqrt(np.mean(r1[max(0, idx - 30) : idx + 1] ** 2))))
        rv5_sq[idx] = max(0.00015 ** 2, float(np.mean(r1[max(1, idx - 4) : idx + 1] ** 2)))
    fast_vr = np.clip(np.sqrt(rv5_sq) / np.maximum(sigma, 1e-6), 0.25, 3.5)

    atr_ratio = sd.atr14 / np.maximum(sd.atr100, EPS)
    vol_ratio = np.clip(atr_ratio, 0.3, 3.5)

    # Efficiency ratio over 15m strictly <= i1
    er15 = np.zeros(n1, dtype=np.float64)
    for idx in range(16, n1):
        net15 = abs(sd.c[idx] - sd.c[idx - 15])
        path15 = float(np.sum(np.abs(np.diff(sd.c[idx - 15 : idx + 1]))))
        er15[idx] = min(1.0, max(0.0, net15 / max(path15, EPS)))

    # Basis & futures-spot spread velocity strictly <= i1
    fut_spread = np.log(np.maximum(sd.fc, EPS) / np.maximum(sd.c, EPS))
    fut_minus_spot_z = np.zeros(len(i1), dtype=np.float64)
    d_basis_1m = np.zeros(len(i1), dtype=np.float64)
    d_basis_3m = np.zeros(len(i1), dtype=np.float64)
    for k, idx in enumerate(i1):
        lo = max(0, idx - 59)
        med = float(np.median(fut_spread[lo : idx + 1]))
        fut_minus_spot_z[k] = max(-4.0, min(4.0, (fut_spread[idx] - med) / max(sigma[idx], 0.00025)))
        d_basis_1m[k] = max(-4.0, min(4.0, (sd.bs[idx] - sd.bs[max(0, idx - 1)]) / 3.0))
        d_basis_3m[k] = max(-4.0, min(4.0, (sd.bs[idx] - sd.bs[max(0, idx - 3)]) / 4.0))

    # VWAP wick rejection signed features (causal <= i1)
    uw_r = sd.uw / np.maximum(sd.rng, EPS)
    lw_r = sd.lw / np.maximum(sd.rng, EPS)

    def _rej(zw_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(i1), dtype=np.float64)
        for k, idx in enumerate(i1):
            zwv = float(zw_arr[idx])
            rvv = min(3.0, max(0.2, float(sd.rvol20[idx])))
            if zwv >= 1.5 and uw_r[idx] >= 0.25:
                out[k] = -min(3.5, zwv * float(uw_r[idx]) * math.sqrt(rvv))
            elif zwv <= -1.5 and lw_r[idx] >= 0.25:
                out[k] = min(3.5, abs(zwv) * float(lw_r[idx]) * math.sqrt(rvv))
        return out

    vwap_rej_60 = _rej(sd.z_vwap60)
    vwap_rej_240 = _rej(sd.z_vwap240)

    # Regime flags matching classify_market_regime
    sig_bps = sigma[i1] * 10000.0
    vr_i1 = vol_ratio[i1]
    fvr_i1 = fast_vr[i1]
    er_i1 = er15[i1]
    r1z_i1 = np.abs(r1[i1]) / np.maximum(sigma[i1], 0.00025)
    rsig_i1 = sd.rng[i1] / np.maximum(sigma[i1] * sd.c[i1], EPS)

    is_cascade = (
        (vr_i1 >= 1.55)
        | (fvr_i1 >= 2.0)
        | (r1z_i1 >= 2.6)
        | (rsig_i1 >= 2.8)
    ).astype(np.float64)
    is_chop = (
        (is_cascade < 0.5)
        & ((sig_bps < 4.5) | (er_i1 < 0.16))
    ).astype(np.float64)

    cvd_div_1m = np.clip(sd.z_vd1[i1] - sd.z_fvd1[i1], -4.0, 4.0)
    tbr_s_c = np.clip(sd.tbr_spot[i1] - 0.5, -0.5, 0.5)
    tbr_f_c = np.clip(sd.tbr_fut[i1] - 0.5, -0.5, 0.5)

    extra_cols = [
        ("d_basis_1m", d_basis_1m),
        ("d_basis_3m", d_basis_3m),
        ("fut_minus_spot_z", fut_minus_spot_z),
        ("cvd_div_1m", cvd_div_1m),
        ("vwap_wick_rej_60", vwap_rej_60),
        ("vwap_wick_rej_240", vwap_rej_240),
        ("er_15m", er_i1),
        ("vol_ratio", vr_i1),
        ("fast_vol_ratio", fvr_i1),
        ("tbr_spot_c", tbr_s_c),
        ("tbr_fut_c", tbr_f_c),
        ("regime_is_chop", is_chop),
        ("regime_is_cascade", is_cascade),
    ]
    X_extra = np.column_stack([np.nan_to_num(v, nan=0.0) for _, v in extra_cols])
    X_all = np.hstack([X_d4, X_extra])
    names_all = names_d4 + [n for n, _ in extra_cols]
    return X_all, names_all, (is_cascade > 0.5)


def train_and_select_d5(train_sd: SplitData, val_sd: SplitData) -> dict[str, Any]:
    """Fit regularized D5 Binance Selective model strictly on Train & tune threshold ONLY on Val."""
    X_tr, feat_names, casc_tr = build_d5_binance_feature_matrix(train_sd)
    X_va, feat_names_va, casc_va = build_d5_binance_feature_matrix(val_sd)
    assert feat_names == feat_names_va

    y_tr = train_sd.round_y_spot
    y_va = val_sd.round_y_spot

    # 5-fold purged walk-forward inside train_1m to select C cleanly without touching val/holdout
    n_tr = len(y_tr)
    purge = 72  # 6 hours of 5m rounds
    fold_span = max(1, (n_tr - int(n_tr * 0.35)) // 5)
    start_tr = int(n_tr * 0.35)

    best_c = 0.008
    best_cv_brier = 999.0
    c_grid = (0.002, 0.004, 0.008, 0.015, 0.03)
    for c_val in c_grid:
        oof_p = []
        oof_y = []
        for f in range(5):
            va_lo = start_tr + f * fold_span
            va_hi = n_tr if f == 4 else min(n_tr, va_lo + fold_span)
            tr_hi = max(50, va_lo - purge)
            scaler = StandardScaler()
            Xs_tr = np.clip(scaler.fit_transform(X_tr[:tr_hi]), -4.5, 4.5)
            Xs_va = np.clip(scaler.transform(X_tr[va_lo:va_hi]), -4.5, 4.5)
            clf = LogisticRegression(C=c_val, penalty="l2", max_iter=1000, solver="lbfgs")
            clf.fit(Xs_tr, y_tr[:tr_hi])
            oof_p.extend(clf.predict_proba(Xs_va)[:, 1].tolist())
            oof_y.extend(y_tr[va_lo:va_hi].tolist())
        brier, _ = compute_brier_and_ece(oof_p, oof_y)
        print(f"  [Train-5CV] C={c_val:.4f} -> OOF Brier={brier:.6f}")
        if brier < best_cv_brier:
            best_cv_brier = brier
            best_c = c_val

    scaler_full = StandardScaler()
    Xs_full = np.clip(scaler_full.fit_transform(X_tr), -4.5, 4.5)
    clf_full = LogisticRegression(C=best_c, penalty="l2", max_iter=1000, solver="lbfgs")
    clf_full.fit(Xs_full, y_tr)

    Xs_val = np.clip(scaler_full.transform(X_va), -4.5, 4.5)
    p_val_raw = clf_full.predict_proba(Xs_val)[:, 1]
    val_brier, val_ece = compute_brier_and_ece(p_val_raw.tolist(), y_va.tolist())
    print(f"  [Val] Selected C={best_c:.4f} -> Val Brier={val_brier:.6f}, ECE={val_ece:.6f}")

    # Selective abstention threshold evaluation strictly on VAL (non-cascade only)
    conf_val = np.maximum(p_val_raw, 1.0 - p_val_raw)
    pred_dir_val = np.where(p_val_raw >= 0.5, 1, 0)
    val_table: list[dict[str, Any]] = []
    chosen_thr = 0.58
    best_score = -999.0
    for thr in (0.55, 0.56, 0.57, 0.58, 0.59, 0.60, 0.61):
        mask = (conf_val >= thr) & (~casc_va)
        n_sig = int(np.sum(mask))
        wins = int(np.sum(pred_dir_val[mask] == y_va[mask]))
        m = compute_ev_metrics(wins, n_sig)
        ev52 = m["ev"]["p_52"]["ev_taker_slip01"]
        ci_lo = m["ci_lo"]
        print(
            f"  [Val Selective] thr>={thr:.2f} (no-cascade): n={n_sig:4d} ({n_sig/len(y_va)*100:4.1f}% cov), "
            f"WR={m['wr']*100:5.2f}% CI=[{ci_lo*100:4.1f}%, {m['ci_hi']*100:4.1f}%], EV@$0.52={ev52:+.4f}"
        )
        val_table.append({"threshold": thr, **m})
        # Prefer threshold in 56%..60% with high Wilson CI_lo * sqrt(n) and WR >= 58%
        score = (m["wr"] - 0.5425) * math.sqrt(max(n_sig, 0)) if n_sig >= 120 else -10.0
        if thr >= 0.56 and score > best_score:
            best_score = score
            chosen_thr = thr

    payload = {
        "model_version": "binance-d5-selective-v1",
        "trained_on": "data/splits/train_1m.csv ONLY",
        "validated_on": "data/splits/val_1m.csv ONLY",
        "selected_C": best_c,
        "train_cv_brier": best_cv_brier,
        "val_brier": val_brier,
        "val_ece": val_ece,
        "confidence_threshold": chosen_thr,
        "exclude_cascade": True,
        "feature_names": feat_names,
        "scaler_mean": [round(float(x), 8) for x in scaler_full.mean_],
        "scaler_scale": [round(float(x), 8) for x in scaler_full.scale_],
        "coef": [round(float(x), 8) for x in clf_full.coef_[0]],
        "intercept": round(float(clf_full.intercept_[0]), 8),
        "val_selective_table": val_table,
    }
    return payload


def evaluate_and_calibrate_midround() -> dict[str, Any]:
    """Compare v4 ProbabilityModel vs Spot>=Strike & refit/validate strictly on Train+Val."""
    train_csv = ROOT / "data" / "splits" / "train_1m.csv"
    val_csv = ROOT / "data" / "splits" / "val_1m.csv"
    train_bars, train_fut, train_idx = load_multifeed_csv(train_csv)
    val_bars, val_fut, val_idx = load_multifeed_csv(val_csv)

    train_cps = [
        cp for cp in build_round_checkpoints(
            train_bars, resample_klines(train_bars, 5), resample_klines(train_bars, 15),
            fut_bars_1m=train_fut or None, index_bars_1m=train_idx or None,
        )
        if cp.epoch >= TRAIN_EVAL_START
    ]
    val_cps = [
        cp for cp in build_round_checkpoints(
            val_bars, resample_klines(val_bars, 5), resample_klines(val_bars, 15),
            fut_bars_1m=val_fut or None, index_bars_1m=val_idx or None,
        )
        if cp.epoch >= VAL_EVAL_START
    ]

    v4_path = ROOT / "artifacts" / "prob_model_weights.json"
    v4_model = ProbabilityModel(v4_path)
    out_summary: dict[str, Any] = {"val_horizons": {}}
    for m in (1, 2, 3, 4):
        tau_sec = (5 - m) * 60
        sub = [cp for cp in val_cps if cp.checkpoint_m == m]
        p_v4 = [v4_model.predict(cp.features).p_cal_up for cp in sub]
        p_phys = [v4_model.predict(cp.features).p_phys_up for cp in sub]
        y_true = [cp.y_up for cp in sub]
        b_v4, e_v4 = compute_brier_and_ece(p_v4, y_true)
        b_ph, e_ph = compute_brier_and_ece(p_phys, y_true)
        acc_spot_dir = sum(1 for cp in sub if (1 if cp.features.z_dist >= 0 else 0) == cp.y_up) / max(len(sub), 1)
        acc_v4_dir = sum(1 for pv, yt in zip(p_v4, y_true) if (1 if pv >= 0.5 else 0) == yt) / max(len(sub), 1)
        out_summary["val_horizons"][f"tau_{tau_sec}s"] = {
            "n": len(sub),
            "baseline_phys_brier": b_ph,
            "v4_brier": b_v4,
            "baseline_phys_ece": e_ph,
            "v4_ece": e_v4,
            "baseline_spot_dir_acc": round(acc_spot_dir, 4),
            "v4_dir_acc": round(acc_v4_dir, 4),
        }
        print(
            f"  [Val Mid-Round tau={tau_sec}s] Phys Brier={b_ph:.5f} (dir {acc_spot_dir*100:.2f}%) | "
            f"Model v4 Brier={b_v4:.5f} (dir {acc_v4_dir*100:.2f}%, ECE={e_v4:.5f})"
        )
    return out_summary


def main() -> None:
    train_csv = ROOT / "data" / "splits" / "train_1m.csv"
    val_csv = ROOT / "data" / "splits" / "val_1m.csv"
    print("[1/3] Loading Train & Val splits ONLY (holdout_sealed untouched)...")
    train_sd = load_split_data("TRAIN", train_csv, TRAIN_EVAL_START)
    val_sd = load_split_data("VAL", val_csv, VAL_EVAL_START)

    print("[2/3] Training D5 Binance Selective @5:00 model on Train & selecting on Val...")
    d5_payload = train_and_select_d5(train_sd, val_sd)
    d5_path = ROOT / "artifacts" / "binance_d5_weights.json"
    d5_path.write_text(json.dumps(d5_payload, indent=2), encoding="utf-8")
    print(f"Saved frozen D5 weights -> {d5_path} (sha256={_sha256_file(d5_path)})")

    print("[3/3] Checking Mid-Round calibration across tau=240s,180s,120s,60s on Val...")
    cal_summary = evaluate_and_calibrate_midround()
    cal_path = ROOT / "artifacts" / "binance_alpha_train_val_summary.json"
    cal_path.write_text(
        json.dumps({"d5_model_sha256": _sha256_file(d5_path), "d5_threshold": d5_payload["confidence_threshold"], **cal_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved Train/Val summary -> {cal_path}")


if __name__ == "__main__":
    main()
