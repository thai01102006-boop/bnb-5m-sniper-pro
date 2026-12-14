from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backtest.data_loader import load_multifeed_csv, resample_klines
from app.backtest.simulator import build_round_checkpoints, make_mm_quote_proxy
from app.models import KlineBar, PolymarketSnapshot
from app.quant.probability import ProbabilityModel, _student_t5_cdf
from app.quant.risk import wilson_ci
from app.quant.signals import compute_effective_cost
from research.discover_post_round_patterns import (
    BENCHMARK_ASKS,
    EPS,
    FEE_RATE,
    SplitData,
    TRAIN_EVAL_START,
    VAL_EVAL_START,
    compute_taker_fee,
    load_split_data,
)

# STRICT SCIENTIFIC GATE: ONLY Train, Val, and live diagnostic DB.
TRAIN_CSV = ROOT / "data" / "splits" / "train_1m.csv"
VAL_CSV = ROOT / "data" / "splits" / "val_1m.csv"
DB_PATH = ROOT / "data" / "btc_sniper.db"
ARTIFACTS_DIR = ROOT / "artifacts"

EARLY_4M30_FEATURE_NAMES: tuple[str, ...] = (
    "z_dist",
    "z_t5_logit",
    "z_vol_ratio",
    "ret_1m_z",
    "ret_2m_z",
    "ret_3m_z",
    "ret_5m_z",
    "ret_15m_z",
    "ret_prev5_z",
    "clv_1m",
    "clv_prev5",
    "wick_net",
    "body_ratio",
    "z_clv",
    "z_opp_wick",
    "z_ntvi_align",
    "blowoff_signed",
    "z_vwap60",
    "z_vwap240",
    "rsi2_c",
    "rsi14_c",
    "pct_b20_c",
    "streak_1m",
    "streak_5m",
    "mtf",
    "er_15m",
    "spot_ntvi_1m",
    "fut_ntvi_1m",
    "z_vd1",
    "z_fvd1",
    "z_vd5",
    "z_fvd5",
    "z_bs60",
    "ig_bps",
    "fut_lead_1m",
    "idx_lead_1m",
    "idx_minus_spot_z",
    "fut_minus_spot_z",
    "d_basis_1m",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_m1_feature_table(name: str, csv_path: Path, eval_start: int) -> pd.DataFrame:
    """Build strictly causal @4:00 (m=1) feature table from 1m multifeed CSV."""
    sd: SplitData = load_split_data(name, csv_path, eval_start)
    spot_bars, fut_bars, idx_bars = load_multifeed_csv(csv_path)
    bars_5m = resample_klines(spot_bars, 5)
    bars_15m = resample_klines(spot_bars, 15)
    cps = build_round_checkpoints(
        spot_bars,
        bars_5m,
        bars_15m,
        checkpoints_m=(1,),
        fut_bars_1m=fut_bars,
        index_bars_1m=idx_bars,
    )
    cp_by_ep = {cp.epoch: cp for cp in cps if cp.epoch >= eval_start}
    pm = ProbabilityModel(weights_path=ARTIFACTS_DIR / "prob_model_weights.json")

    rows: list[dict[str, Any]] = []
    for r_i in range(len(sd.round_t_idx)):
        t = int(sd.round_t_idx[r_i])
        ep = int(sd.open_s[t])
        cp = cp_by_ep.get(ep)
        if cp is None:
            continue
        p5 = int(sd.round_prev5_idx[r_i])
        fv = cp.features
        pr = pm.predict(fv)

        poly0 = make_mm_quote_proxy(fv.spot_price, cp.strike, fv.tau_min, cp.sigma_lagged, ep, 1.0)
        poly0_15x = make_mm_quote_proxy(fv.spot_price, cp.strike, fv.tau_min, cp.sigma_lagged, ep, 1.5)
        next_px = cp.next_1m_close if cp.next_1m_close is not None else fv.spot_price
        poly3 = make_mm_quote_proxy(
            fv.spot_price + (next_px - fv.spot_price) * (3.0 / 60.0),
            cp.strike,
            (240.0 - 3.0) / 60.0,
            cp.sigma_lagged,
            ep,
            1.0,
        )
        poly5 = make_mm_quote_proxy(
            fv.spot_price + (next_px - fv.spot_price) * (5.0 / 60.0),
            cp.strike,
            (240.0 - 5.0) / 60.0,
            cp.sigma_lagged,
            ep,
            1.0,
        )
        poly8 = make_mm_quote_proxy(
            fv.spot_price + (next_px - fv.spot_price) * (8.0 / 60.0),
            cp.strike,
            (240.0 - 8.0) / 60.0,
            cp.sigma_lagged,
            ep,
            1.0,
        )

        b_rng = max(float(sd.rng[t]), 1e-9)
        clv1 = ((float(sd.c[t]) - float(sd.l[t])) - (float(sd.h[t]) - float(sd.c[t]))) / b_rng
        uw_ratio = float(sd.uw[t]) / b_rng
        lw_ratio = float(sd.lw[t]) / b_rng
        body_rat = float(sd.abs_body[t]) / b_rng
        wick_net = lw_ratio - uw_ratio

        b5_rng = max(float(sd.b5_rng[p5]), 1e-9)
        clv_prev5 = (
            (float(sd.b5_c[p5]) - float(sd.b5_l[p5])) - (float(sd.b5_h[p5]) - float(sd.b5_c[p5]))
        ) / b5_rng
        ret_prev5_z = (float(sd.b5_c[p5]) - float(sd.b5_o[p5])) / max(
            float(sd.b5_c[p5]) * fv.sigma_1m * math.sqrt(5.0), 1e-9
        )
        opp_wick_ratio = uw_ratio if float(sd.c[t]) >= float(sd.o[t]) else lw_ratio
        dir_move = 1.0 if float(sd.c[t]) >= float(sd.o[t]) else -1.0
        ntvi_align = dir_move * (fv.fut_ntvi_1m + fv.spot_ntvi_1m) * 0.5
        idx_spot_align = (1.0 if fv.z_dist >= 0 else -1.0) * fv.idx_minus_spot_z
        p_t5 = _student_t5_cdf(fv.z_dist)
        z_t5_logit = math.log(p_t5 / (1.0 - p_t5))
        z_vol_ratio = fv.z_dist / max(0.5, min(2.0, fv.vol_ratio))
        zw60 = float(sd.z_vwap60[t])
        blowoff_signed = uw_ratio if zw60 >= 1.5 else (-lw_ratio if zw60 <= -1.5 else 0.0)

        rows.append(
            {
                "epoch": ep,
                "t_idx": t,
                "y": cp.y_up,
                "y_idx": int(sd.round_y_index[r_i]),
                "p_up_base": pr.p_cal_up,
                "p_phys": pr.p_phys_up,
                "z_dist": fv.z_dist,
                "abs_z": abs(fv.z_dist),
                "z_t5_logit": z_t5_logit,
                "z_vol_ratio": z_vol_ratio,
                "sigma_bps": fv.sigma_1m * 10000.0,
                "vol_ratio": fv.vol_ratio,
                "er_15m": fv.er_15m,
                "mtf": fv.mtf_score,
                "strike_dist_usd": fv.strike_dist_usd,
                "ret_1m_z": fv.ret_1m_z,
                "ret_2m_z": fv.ret_2m_z,
                "ret_3m_z": fv.ret_3m_z,
                "ret_5m_z": fv.ret_5m_z,
                "ret_15m_z": fv.ret_15m_z,
                "ret_prev5_z": ret_prev5_z,
                "clv_1m": clv1,
                "clv_prev5": clv_prev5,
                "uw_ratio": uw_ratio,
                "lw_ratio": lw_ratio,
                "wick_net": wick_net,
                "body_ratio": body_rat,
                "opp_wick_ratio": opp_wick_ratio,
                "z_clv": fv.z_dist * abs(clv1),
                "z_opp_wick": fv.z_dist * opp_wick_ratio,
                "z_ntvi_align": fv.z_dist * ntvi_align,
                "blowoff_signed": blowoff_signed,
                "rvol20": float(sd.rvol20[t]),
                "z_vwap60": zw60,
                "z_vwap240": float(sd.z_vwap240[t]),
                "rsi2": float(sd.rsi2[t]),
                "rsi2_c": (float(sd.rsi2[t]) - 50.0) / 50.0,
                "rsi14_c": (float(sd.rsi14[t]) - 50.0) / 50.0,
                "pct_b20": float(sd.pct_b20[t]),
                "pct_b20_c": float(sd.pct_b20[t]) - 0.5,
                "streak_1m": int(sd.streak_1m[t]),
                "streak_5m": int(sd.b5_streak[p5]),
                "spot_ntvi_1m": fv.spot_ntvi_1m,
                "fut_ntvi_1m": fv.fut_ntvi_1m,
                "z_vd1": float(sd.z_vd1[t]),
                "z_fvd1": float(sd.z_fvd1[t]),
                "z_vd5": float(sd.z_vd5[t]),
                "z_fvd5": float(sd.z_fvd5[t]),
                "z_bs60": float(sd.z_bs60[t]),
                "ig_bps": float(sd.ig[t]),
                "fut_lead_1m": fv.fut_lead_1m,
                "idx_lead_1m": fv.idx_lead_1m,
                "idx_minus_spot_z": fv.idx_minus_spot_z,
                "fut_minus_spot_z": fv.fut_minus_spot_z,
                "d_basis_1m": fv.d_basis_1m,
                "ntvi_align": ntvi_align,
                "idx_spot_align": idx_spot_align,
                "up_ask0": poly0.up_best_ask,
                "dn_ask0": poly0.down_best_ask,
                "up_ask0_15x": poly0_15x.up_best_ask,
                "dn_ask0_15x": poly0_15x.down_best_ask,
                "up_ask3": poly3.up_best_ask,
                "dn_ask3": poly3.down_best_ask,
                "up_ask5": poly5.up_best_ask,
                "dn_ask5": poly5.down_best_ask,
                "up_ask8": poly8.up_best_ask,
                "dn_ask8": poly8.down_best_ask,
            }
        )
    return pd.DataFrame(rows)


def _clip_feature_matrix(df: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    X = df[list(names)].fillna(0.0).to_numpy(dtype=np.float64).copy()
    for j, col in enumerate(names):
        if col == "ig_bps":
            X[:, j] = np.clip(X[:, j], -15.0, 15.0)
        elif col in ("streak_1m", "streak_5m"):
            X[:, j] = np.clip(X[:, j], -10.0, 10.0)
        else:
            X[:, j] = np.clip(X[:, j], -4.5, 4.5)
    return X


def fit_early_4m30_logit(df_tr: pd.DataFrame, C: float = 0.008) -> dict[str, Any]:
    """Fit L2 Logistic Regression strictly on Train @4:00 (m=1)."""
    X_tr = _clip_feature_matrix(df_tr, EARLY_4M30_FEATURE_NAMES)
    y_tr = df_tr["y"].to_numpy(dtype=np.int32)
    scaler = StandardScaler()
    X_trs = scaler.fit_transform(X_tr)
    clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
    clf.fit(X_trs, y_tr)
    return {
        "feature_names": list(EARLY_4M30_FEATURE_NAMES),
        "C": C,
        "scaler_mean": [round(float(x), 8) for x in scaler.mean_],
        "scaler_scale": [round(float(x), 8) for x in scaler.scale_],
        "coef": [round(float(x), 8) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 8),
    }


def predict_from_weights(df: pd.DataFrame, w: dict[str, Any]) -> np.ndarray:
    X = _clip_feature_matrix(df, w["feature_names"])
    mu = np.asarray(w["scaler_mean"], dtype=np.float64)
    sc = np.maximum(np.asarray(w["scaler_scale"], dtype=np.float64), EPS)
    coef = np.asarray(w["coef"], dtype=np.float64)
    intercept = float(w["intercept"])
    logits = np.clip(intercept + ((X - mu) / sc) @ coef, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-logits))


def diagnose_failure_patterns(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    chart_ok = ((df["z_dist"] >= 0).astype(int) == df["y"]).astype(int)
    n_total = len(df)
    segments = [
        ("all_chart_baseline", pd.Series(True, index=df.index)),
        ("chop_near_strike_z_lt_0.25", df["abs_z"] < 0.25),
        ("chop_tight_usd_lt_15", df["strike_dist_usd"] < 15.0),
        ("low_sigma_lt_4bps", df["sigma_bps"] < 4.0),
        ("clear_strike_z_ge_0.35", df["abs_z"] >= 0.35),
        ("blowoff_wick_opp_ge_0.40_z_ge_0.35", (df["abs_z"] >= 0.35) & (df["opp_wick_ratio"] >= 0.40)),
        ("clean_body_opp_lt_0.25_clv_ge_0.40", (df["abs_z"] >= 0.35) & (df["opp_wick_ratio"] < 0.25) & (df["clv_1m"].abs() >= 0.40)),
        ("ntvi_divergence_le_neg0.20", (df["abs_z"] >= 0.35) & (df["ntvi_align"] <= -0.20)),
        ("ntvi_aligned_ge_pos0.20", (df["abs_z"] >= 0.35) & (df["ntvi_align"] >= 0.20)),
        ("index_spot_diverge_le_neg0.5", (df["abs_z"] >= 0.35) & (df["idx_spot_align"] <= -0.50)),
    ]
    out: dict[str, dict[str, Any]] = {}
    for key, mask in segments:
        n = int(mask.sum())
        wins = int(chart_ok[mask].sum()) if n > 0 else 0
        lo, hi = wilson_ci(wins, n)
        out[key] = {
            "n": n,
            "pct_of_rounds": round(n / max(1, n_total), 4),
            "wins": wins,
            "wr": round(wins / max(1, n), 4),
            "ci_lo": lo,
            "ci_hi": hi,
        }
    return out


def diagnose_live_db(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {"available": False}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    rows = [
        dict(r)
        for r in cur.execute(
            """
            SELECT rp.*, rd.binance_open_strike, rd.polymarket_strike
            FROM round_predictions rp
            LEFT JOIN rounds rd ON rp.epoch = rd.epoch
            WHERE rp.outcome IN ('UP','DOWN') AND rp.pred_dir_240 IN ('UP','DOWN')
            ORDER BY rp.epoch ASC
            """
        ).fetchall()
    ]
    n_all = len(rows)
    w_all = sum(1 for r in rows if r["correct_240"] == 1)
    lo_all, hi_all = wilson_ci(w_all, n_all)

    losses = [r for r in rows if r["correct_240"] == 0]
    early_flip_180 = sum(
        1 for r in losses if r.get("pred_dir_180") in ("UP", "DOWN") and r["pred_dir_180"] != r["pred_dir_240"]
    )
    low_conf = sum(
        1 for r in losses if r.get("p_up_240") is not None and max(r["p_up_240"], 1.0 - r["p_up_240"]) < 0.65
    )

    # Anti-whipsaw sub-minute replay on market_ticks inside [epoch+60s, epoch+90s]
    lock_results: dict[str, Any] = {}
    for conf_thr in (0.64, 0.66, 0.68):
        kept_w, kept_n = 0, 0
        evs: list[float] = []
        for r in rows:
            ep = int(r["epoch"])
            s_ms = ep * 1000
            ticks = [
                dict(t)
                for t in cur.execute(
                    "SELECT ts_ms, spot_price, futures_mark, up_mid, down_mid, p_cal_up "
                    "FROM market_ticks WHERE epoch=? AND ts_ms BETWEEN ? AND ? ORDER BY ts_ms ASC",
                    (ep, s_ms + 60_000, s_ms + 90_000),
                ).fetchall()
            ]
            locked_dir = None
            locked_ask = None
            consec = 0
            last_cand = None
            for t in ticks:
                p = t["p_cal_up"]
                if p is None:
                    continue
                d = "UP" if p >= 0.5 else "DOWN"
                c = max(p, 1.0 - p)
                if c >= conf_thr:
                    consec = (consec + 1) if (d == last_cand) else 1
                    last_cand = d
                    if consec >= 2 or c >= 0.72:
                        locked_dir = d
                        mid = t["up_mid"] if d == "UP" else t["down_mid"]
                        locked_ask = (mid + 0.01) if mid is not None else None
                        break
                else:
                    consec = 0
                    last_cand = None
            if locked_dir is None:
                continue
            kept_n += 1
            won = locked_dir == r["outcome"]
            kept_w += int(won)
            if locked_ask is not None and 0.02 <= locked_ask <= 0.98:
                _, _, eff = compute_effective_cost(locked_ask, FEE_RATE, 0.01)
                evs.append((1.0 - eff) if won else -eff)
        lo_k, hi_k = wilson_ci(kept_w, kept_n)
        lock_results[f"conf_{int(round(conf_thr*100))}"] = {
            "n": kept_n,
            "wins": kept_w,
            "coverage": round(kept_n / max(1, n_all), 4),
            "wr": round(kept_w / max(1, kept_n), 4),
            "ci_lo": lo_k,
            "ci_hi": hi_k,
            "poly_ev_post_fee": round(float(np.mean(evs)), 4) if evs else None,
            "n_ev": len(evs),
        }

    total_ticks = cur.execute("SELECT COUNT(*) FROM market_ticks").fetchone()[0]
    total_settled = cur.execute("SELECT COUNT(*) FROM round_predictions WHERE outcome IN ('UP','DOWN')").fetchone()[0]
    conn.close()
    return {
        "available": True,
        "settled_rounds": int(total_settled),
        "market_ticks": int(total_ticks),
        "baseline_240": {
            "n": n_all,
            "wins": w_all,
            "wr": round(w_all / max(1, n_all), 4),
            "ci_lo": lo_all,
            "ci_hi": hi_all,
        },
        "loss_breakdown": {
            "total_losses": len(losses),
            "early_flip_by_180": early_flip_180,
            "low_conf_lt_0.65": low_conf,
        },
        "anti_whipsaw_replay": lock_results,
    }


def eval_setup_df(df: pd.DataFrame, sig: np.ndarray) -> dict[str, Any]:
    m = sig != 0
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "wins": 0, "wr": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    sub = df[m]
    s = sig[m]
    won = ((s == 1) & (sub["y"] == 1)) | ((s == -1) & (sub["y"] == 0))
    won_idx = ((s == 1) & (sub["y_idx"] == 1)) | ((s == -1) & (sub["y_idx"] == 0))
    wins = int(won.sum())
    lo, hi = wilson_ci(wins, n)

    def _ev(col_up: str, col_dn: str) -> tuple[float, float, float]:
        asks = np.where(s == 1, sub[col_up].to_numpy(), sub[col_dn].to_numpy())
        fees = FEE_RATE * asks * (1.0 - asks)
        effs = asks + fees + 0.01
        evs = np.where(won, 1.0 - effs, -effs)
        uevs = np.where(won, (1.0 - effs) / effs, -1.0)
        return round(float(np.mean(asks)), 4), round(float(np.mean(evs)), 4), round(float(np.mean(uevs)), 4)

    a0, ev0, u0 = _ev("up_ask0", "dn_ask0")
    _, ev3, u3 = _ev("up_ask3", "dn_ask3")
    _, ev5, u5 = _ev("up_ask5", "dn_ask5")
    _, ev8, u8 = _ev("up_ask8", "dn_ask8")
    _, ev15, u15 = _ev("up_ask0_15x", "dn_ask0_15x")
    return {
        "n": n,
        "wins": wins,
        "wr": round(wins / n, 4),
        "ci_lo": lo,
        "ci_hi": hi,
        "index_wr": round(float(won_idx.mean()), 4),
        "mean_ask_0s": a0,
        "ev_0s": ev0,
        "unit_roi_0s": u0,
        "ev_3s": ev3,
        "unit_roi_3s": u3,
        "ev_5s": ev5,
        "unit_roi_5s": u5,
        "ev_8s": ev8,
        "unit_roi_8s": u8,
        "ev_15x_spread": ev15,
        "unit_roi_15x": u15,
    }


def setup_cont_clean_edge(df: pd.DataFrame, p_col: str = "p_4m30") -> np.ndarray:
    e_up = df["up_ask0"] + FEE_RATE * df["up_ask0"] * (1.0 - df["up_ask0"]) + 0.01
    e_dn = df["dn_ask0"] + FEE_RATE * df["dn_ask0"] * (1.0 - df["dn_ask0"]) + 0.01
    ok_up = (
        (df[p_col] >= 0.68)
        & (df["z_dist"] >= 0.25)
        & (df["clv_1m"] >= 0.20)
        & (df["uw_ratio"] <= 0.28)
        & (df["z_vwap60"] <= 2.0)
        & (df["ntvi_align"] >= -0.10)
        & ((df[p_col] - e_up) >= 0.05)
        & (df["up_ask0"] <= 0.72)
    )
    ok_dn = (
        ((1.0 - df[p_col]) >= 0.68)
        & (df["z_dist"] <= -0.25)
        & (df["clv_1m"] <= -0.20)
        & (df["lw_ratio"] <= 0.28)
        & (df["z_vwap60"] >= -2.0)
        & (df["ntvi_align"] >= -0.10)
        & (((1.0 - df[p_col]) - e_dn) >= 0.05)
        & (df["dn_ask0"] <= 0.72)
    )
    return np.where(ok_up, 1, np.where(ok_dn, -1, 0)).astype(np.int8)


def setup_ct_blowoff_wick(df: pd.DataFrame) -> np.ndarray:
    ok_dn = (
        (df["z_dist"] >= 0.40)
        & ((df["z_vwap60"] >= 1.40) | (df["pct_b20"] >= 0.92))
        & (df["uw_ratio"] >= 0.38)
        & (df["dn_ask0"] <= 0.30)
    )
    ok_up = (
        (df["z_dist"] <= -0.40)
        & ((df["z_vwap60"] <= -1.40) | (df["pct_b20"] <= 0.08))
        & (df["lw_ratio"] >= 0.38)
        & (df["up_ask0"] <= 0.30)
    )
    return np.where(ok_up, 1, np.where(ok_dn, -1, 0)).astype(np.int8)


def eval_lock_filter(df: pd.DataFrame, p_col: str = "p_4m30", conf_thr: float = 0.66) -> dict[str, Any]:
    p = df[p_col].to_numpy()
    conf = np.maximum(p, 1.0 - p)
    pred = (p >= 0.5).astype(int)
    clean_mask = (
        (conf >= conf_thr)
        & (df["abs_z"].to_numpy() >= 0.25)
        & (df["opp_wick_ratio"].to_numpy() < 0.35)
        & (df["ntvi_align"].to_numpy() > -0.25)
    )
    n = int(clean_mask.sum())
    wins = int((pred[clean_mask] == df["y"].to_numpy()[clean_mask]).sum()) if n > 0 else 0
    lo, hi = wilson_ci(wins, n)
    return {
        "n": n,
        "total": len(df),
        "coverage": round(n / max(1, len(df)), 4),
        "wins": wins,
        "wr": round(wins / max(1, n), 4),
        "ci_lo": lo,
        "ci_hi": hi,
    }


def verify_runtime_and_parity(df_val: pd.DataFrame, val_csv: Path) -> dict[str, Any]:
    from app.quant.early_4m30 import evaluate_early_4m30

    spot_bars, fut_bars, idx_bars = load_multifeed_csv(val_csv)
    spot_by_open = {b.open_time_ms: i for i, b in enumerate(spot_bars)}
    fut_by_open = {b.open_time_ms: i for i, b in enumerate(fut_bars)}
    idx_by_open = {b.open_time_ms: i for i, b in enumerate(idx_bars)}

    sample = df_val.iloc[::20].head(120)
    max_p_diff = 0.0
    cont_matches = 0
    ct_matches = 0
    latencies: list[float] = []

    sig_cont_vec = setup_cont_clean_edge(df_val, "p_4m30")
    sig_ct_vec = setup_ct_blowoff_wick(df_val)
    vec_cont_map = dict(zip(df_val["epoch"].astype(int), sig_cont_vec))
    vec_ct_map = dict(zip(df_val["epoch"].astype(int), sig_ct_vec))

    # Warmup once before timing
    if len(sample) > 0:
        r0 = sample.iloc[0]
        ep0 = int(r0["epoch"])
        i0 = spot_by_open[ep0 * 1000]
        evaluate_early_4m30(
            bars_1m=spot_bars[max(0, i0 - 520) : i0 + 1],
            now_ms=ep0 * 1000 + 60_000,
            tau_sec=240.0,
            active_strike=float(spot_bars[i0].open),
            spot_price=float(spot_bars[i0].close),
        )

    for row in sample.to_dict(orient="records"):
        ep = int(row["epoch"])
        now_ms = ep * 1000 + 60_000
        open_ms = ep * 1000
        i_s = spot_by_open[open_ms]
        i_f = fut_by_open[open_ms]
        i_i = idx_by_open[open_ms]
        b1 = spot_bars[max(0, i_s - 520) : i_s + 1]
        f1 = fut_bars[max(0, i_f - 520) : i_f + 1]
        i1 = idx_bars[max(0, i_i - 520) : i_i + 1]

        poly = PolymarketSnapshot(
            epoch=ep,
            slug=f"btc-updown-5m-{ep}",
            up_best_ask=float(row["up_ask0"]),
            up_best_bid=max(0.01, float(row["up_ask0"]) - 0.02),
            down_best_ask=float(row["dn_ask0"]),
            down_best_bid=max(0.01, float(row["dn_ask0"]) - 0.02),
            status="ACTIVE",
        )
        t0 = time.perf_counter()
        res = evaluate_early_4m30(
            bars_1m=b1,
            now_ms=now_ms,
            tau_sec=240.0,
            active_strike=float(b1[-1].open),
            spot_price=float(b1[-1].close),
            fut_bars_1m=f1,
            index_bars_1m=i1,
            poly=poly,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        max_p_diff = max(max_p_diff, abs(res.p_up_4m30 - float(row["p_4m30"])))

        by_id = {s.setup_id: s for s in res.setups if s.triggered}
        c_rt = 1 if ("SNIPER_4M30_CONT_CLEAN_EDGE" in by_id and by_id["SNIPER_4M30_CONT_CLEAN_EDGE"].direction == "UP") else (
            -1 if ("SNIPER_4M30_CONT_CLEAN_EDGE" in by_id and by_id["SNIPER_4M30_CONT_CLEAN_EDGE"].direction == "DOWN") else 0
        )
        if c_rt == int(vec_cont_map[ep]):
            cont_matches += 1
        t_rt = 1 if ("SNIPER_4M30_CT_BLOWOFF_WICK" in by_id and by_id["SNIPER_4M30_CT_BLOWOFF_WICK"].direction == "UP") else (
            -1 if ("SNIPER_4M30_CT_BLOWOFF_WICK" in by_id and by_id["SNIPER_4M30_CT_BLOWOFF_WICK"].direction == "DOWN") else 0
        )
        if t_rt == int(vec_ct_map[ep]):
            ct_matches += 1

    return {
        "samples_checked": len(sample),
        "max_p_up_4m30_diff": round(max_p_diff, 6),
        "cont_parity_rate": round(cont_matches / max(1, len(sample)), 4),
        "ct_parity_rate": round(ct_matches / max(1, len(sample)), 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 4),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 4),
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    tr_base = summary["train_baseline"]
    va_base = summary["val_baseline"]
    tr_lock = summary["train_lock_filter"]
    va_lock = summary["val_lock_filter"]
    db = summary["db_diagnostics"]
    s_cont_tr = summary["setups"]["SNIPER_4M30_CONT_CLEAN_EDGE"]["train"]
    s_cont_va = summary["setups"]["SNIPER_4M30_CONT_CLEAN_EDGE"]["val"]
    s_ct_tr = summary["setups"]["SNIPER_4M30_CT_BLOWOFF_WICK"]["train"]
    s_ct_va = summary["setups"]["SNIPER_4M30_CT_BLOWOFF_WICK"]["val"]
    par = summary.get("parity_and_runtime") or {}

    lines = [
        "# Tối ưu & Chẩn đoán Mốc `@4p–3p30s` (`Train` + `Val` + `btc_sniper.db`)",
        "",
        f"- **Thời điểm đóng băng**: `{summary['frozen_at_utc']}`",
        f"- **Phạm vi dữ liệu**: `data/splits/train_1m.csv` (`{summary['train_rounds']:,}` phiên), `data/splits/val_1m.csv` (`{summary['val_rounds']:,}` phiên), và `data/btc_sniper.db` (`{db.get('settled_rounds', 0)}` phiên chốt, `{db.get('market_ticks', 0):,}` ticks). *Holdout sealed hoàn toàn không chạm tới.*",
        f"- **Module thực thi nhân quả**: `{summary['early_4m30_py_path']}` (SHA256: `{summary['early_4m30_py_sha256']}`)",
        "",
        "## 1. Chẩn đoán Mẫu hình Thất bại `@4p–3p30s`",
        "",
        "| Phân khúc thất bại / lọc nhiễu (`@4:00` Chart Baseline) | Train (`11,204`) | Val (`5,672`) |",
        "|---|---:|---:|",
    ]
    labels = {
        "all_chart_baseline": "Toàn bộ phiên (`Chart >= Strike`)",
        "chop_near_strike_z_lt_0.25": "Chop sát Strike (`|z_dist| < 0.25`)",
        "chop_tight_usd_lt_15": "Khoảng cách hẹp (`< $15`)",
        "blowoff_wick_opp_ge_0.40_z_ge_0.35": "Râu nến xả ngược phút 1 (`opp_wick >= 40%`)",
        "ntvi_divergence_le_neg0.20": "Phân kỳ dòng tiền Taker (`NTVI_align <= -0.20`)",
        "clean_body_opp_lt_0.25_clv_ge_0.40": "Thân nến phút 1 sạch (`opp_wick < 25%, |CLV| >= 0.40`)",
        "ntvi_aligned_ge_pos0.20": "Dòng tiền Taker đồng pha (`NTVI_align >= +0.20`)",
    }
    for k, lbl in labels.items():
        t_d = summary["failure_anatomy_train"][k]
        v_d = summary["failure_anatomy_val"][k]
        lines.append(
            f"| {lbl} | `{t_d['wr']*100:.2f}%` (`n={t_d['n']:,}`) | `{v_d['wr']*100:.2f}%` (`n={v_d['n']:,}`) |"
        )

    if db.get("available"):
        db_b = db["baseline_240"]
        db_l = db["anti_whipsaw_replay"]["conf_66"]
        lb = db["loss_breakdown"]
        lines.extend([
            "",
            f"### Đối chiếu Live Forward DB (`data/btc_sniper.db`)",
            f"- **Baseline `@4p–3p30` DB**: `{db_b['wins']}/{db_b['n']} = {db_b['wr']*100:.2f}%` (CI `[{db_b['ci_lo']*100:.1f}%, {db_b['ci_hi']*100:.1f}%]`).",
            f"- **Phân rã {lb['total_losses']} phiên thua**: `{lb['early_flip_by_180']}` phiên đảo hướng ngay trước `@3:00` (early flip trap), `{lb['low_conf_lt_0.65']}` phiên có `conf < 65%` (chop sát Strike).",
            f"- **Bộ lọc Anti-Whipsaw DB (`conf >= 66%` + xác nhận >=2 ticks / >=72%)**: `{db_l['wins']}/{db_l['n']} = {db_l['wr']*100:.2f}%` (`cov={db_l['coverage']*100:.1f}%`, Poly EV sau phí `{db_l['poly_ev_post_fee']:+.4f}/share`).",
        ])

    lines.extend([
        "",
        "## 2. Kết quả Hiệu chỉnh Xác suất & Bộ lọc Anti-Whipsaw `@4p–3p30`",
        "",
        "| Mô hình / Bộ lọc (`m=1`, `@4p–3p30`) | Train WR / Brier | Val WR / Brier | Độ phủ |",
        "|---|---:|---:|---:|",
        f"| Baseline Chart (`Spot >= Strike`) | `{tr_base['chart_wr']*100:.2f}%` | `{va_base['chart_wr']*100:.2f}%` | `100.0%` |",
        f"| Baseline `bayes-multifeed-t5-v4` | `{tr_base['base_wr']*100:.2f}%` (Brier `{tr_base['base_brier']:.4f}`) | `{va_base['base_wr']*100:.2f}%` (Brier `{va_base['base_brier']:.4f}`) | `100.0%` |",
        f"| **New `early-4m30-l2-v1` (toàn tập)** | **`{tr_base['new_wr']*100:.2f}%`** (Brier **`{tr_base['new_brier']:.4f}`**) | **`{va_base['new_wr']*100:.2f}%`** (Brier **`{va_base['new_brier']:.4f}`**) | `100.0%` |",
        f"| **Anti-Whipsaw Lock (`conf>=66%` + lọc râu/chop/NTVI)** | **`{tr_lock['wr']*100:.2f}%`** (`n={tr_lock['n']:,}`) | **`{va_lock['wr']*100:.2f}%`** (`n={va_lock['n']:,}`) | `{tr_lock['coverage']*100:.1f}% / {va_lock['coverage']*100:.1f}%` |",
        "",
        "## 3. Các Kèo Sniper `@4p–3p30` Chọn lọc (EV dương sau phí trên Train & Val)",
        "",
        "| Kèo Sniper (`SNIPER_4M30_*`) | Tập | Số lệnh (`N`) | Win Rate (Wilson 95% CI) | Index WR | Ask TB | Net EV `0s` (ROI) | Net EV `+5s` | Net EV `1.5x spr` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| `SNIPER_4M30_CONT_CLEAN_EDGE` | Train | `{s_cont_tr['n']}` | `{s_cont_tr['wr']*100:.1f}%` `[{s_cont_tr['ci_lo']*100:.0f}-{s_cont_tr['ci_hi']*100:.0f}%]` | `{s_cont_tr['index_wr']*100:.1f}%` | `${s_cont_tr['mean_ask_0s']:.2f}` | `{s_cont_tr['ev_0s']:+.4f}` (`{s_cont_tr['unit_roi_0s']*100:+.1f}%`) | `{s_cont_tr['ev_5s']:+.4f}` | `{s_cont_tr['ev_15x_spread']:+.4f}` |",
        f"| `SNIPER_4M30_CONT_CLEAN_EDGE` | Val | `{s_cont_va['n']}` | `{s_cont_va['wr']*100:.1f}%` `[{s_cont_va['ci_lo']*100:.0f}-{s_cont_va['ci_hi']*100:.0f}%]` | `{s_cont_va['index_wr']*100:.1f}%` | `${s_cont_va['mean_ask_0s']:.2f}` | `{s_cont_va['ev_0s']:+.4f}` (`{s_cont_va['unit_roi_0s']*100:+.1f}%`) | `{s_cont_va['ev_5s']:+.4f}` | `{s_cont_va['ev_15x_spread']:+.4f}` |",
        f"| `SNIPER_4M30_CT_BLOWOFF_WICK` | Train | `{s_ct_tr['n']}` | `{s_ct_tr['wr']*100:.1f}%` `[{s_ct_tr['ci_lo']*100:.0f}-{s_ct_tr['ci_hi']*100:.0f}%]` | `{s_ct_tr['index_wr']*100:.1f}%` | `${s_ct_tr['mean_ask_0s']:.2f}` | `{s_ct_tr['ev_0s']:+.4f}` (`{s_ct_tr['unit_roi_0s']*100:+.1f}%`) | `{s_ct_tr['ev_5s']:+.4f}` | `{s_ct_tr['ev_15x_spread']:+.4f}` |",
        f"| `SNIPER_4M30_CT_BLOWOFF_WICK` | Val | `{s_ct_va['n']}` | `{s_ct_va['wr']*100:.1f}%` `[{s_ct_va['ci_lo']*100:.0f}-{s_ct_va['ci_hi']*100:.0f}%]` | `{s_ct_va['index_wr']*100:.1f}%` | `${s_ct_va['mean_ask_0s']:.2f}` | `{s_ct_va['ev_0s']:+.4f}` (`{s_ct_va['unit_roi_0s']*100:+.1f}%`) | `{s_ct_va['ev_5s']:+.4f}` | `{s_ct_va['ev_15x_spread']:+.4f}` |",
    ])

    if par:
        lines.extend([
            "",
            "## 4. Kiểm định Tương đương (Parity) & Hiệu năng Runtime",
            f"- **Max `|p_up_4m30 - vector|` (`n={par['samples_checked']}`)**: `{par['max_p_up_4m30_diff']}`",
            f"- **Setup Parity Rate (`CONT` / `CT`)**: `{par['cont_parity_rate']*100:.1f}%` / `{par['ct_parity_rate']*100:.1f}%`",
            f"- **Latency (`mean` / `p95`)**: `{par['mean_latency_ms']:.4f} ms` / `{par['p95_latency_ms']:.4f} ms` (mục tiêu < 2.0 ms: {'ĐẠT' if par['p95_latency_ms'] < 2.0 else 'CHƯA ĐẠT ở p95'})",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize & freeze @4p-3p30 model strictly on Train/Val + DB.")
    parser.add_argument("--freeze", action="store_true", help="Verify parity/runtime with app/quant/early_4m30.py and write SHA256 freeze.")
    args = parser.parse_args()

    df_tr = build_m1_feature_table("train", TRAIN_CSV, TRAIN_EVAL_START)
    df_va = build_m1_feature_table("val", VAL_CSV, VAL_EVAL_START)
    weights = fit_early_4m30_logit(df_tr, C=0.008)

    df_tr["p_4m30"] = predict_from_weights(df_tr, weights)
    df_va["p_4m30"] = predict_from_weights(df_va, weights)

    def _base_metrics(df: pd.DataFrame) -> dict[str, float]:
        y = df["y"].to_numpy()
        p_b = df["p_up_base"].to_numpy()
        p_n = df["p_4m30"].to_numpy()
        return {
            "chart_wr": round(float(((df["z_dist"].to_numpy() >= 0).astype(int) == y).mean()), 4),
            "base_wr": round(float(((p_b >= 0.5).astype(int) == y).mean()), 4),
            "base_brier": round(float(np.mean((p_b - y) ** 2)), 4),
            "new_wr": round(float(((p_n >= 0.5).astype(int) == y).mean()), 4),
            "new_brier": round(float(np.mean((p_n - y) ** 2)), 4),
        }

    tr_lock = eval_lock_filter(df_tr, "p_4m30", conf_thr=0.66)
    va_lock = eval_lock_filter(df_va, "p_4m30", conf_thr=0.66)
    db_diag = diagnose_live_db(DB_PATH)

    cont_tr = eval_setup_df(df_tr, setup_cont_clean_edge(df_tr, "p_4m30"))
    cont_va = eval_setup_df(df_va, setup_cont_clean_edge(df_va, "p_4m30"))
    ct_tr = eval_setup_df(df_tr, setup_ct_blowoff_wick(df_tr))
    ct_va = eval_setup_df(df_va, setup_ct_blowoff_wick(df_va))

    early_py = ROOT / "app" / "quant" / "early_4m30.py"
    early_sha = _sha256_file(early_py) if early_py.exists() else ""
    parity = verify_runtime_and_parity(df_va, VAL_CSV) if (args.freeze and early_py.exists()) else {}

    summary: dict[str, Any] = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "discovery_scope": "data/splits/train_1m.csv + data/splits/val_1m.csv + data/btc_sniper.db ONLY (holdout_sealed untouched)",
        "train_eval_start_epoch": TRAIN_EVAL_START,
        "val_eval_start_epoch": VAL_EVAL_START,
        "train_rounds": len(df_tr),
        "val_rounds": len(df_va),
        "early_4m30_py_path": "app/quant/early_4m30.py",
        "early_4m30_py_sha256": early_sha,
        "model_version": "early-4m30-l2-v1",
        "weights": weights,
        "lock_filter_config": {
            "conf_threshold": 0.66,
            "min_abs_z_dist": 0.25,
            "max_opp_wick_ratio": 0.35,
            "min_ntvi_align": -0.25,
            "max_strike_gap_usd": 50.0,
            "subminute_min_stable_ticks": 2,
        },
        "train_baseline": _base_metrics(df_tr),
        "val_baseline": _base_metrics(df_va),
        "train_lock_filter": tr_lock,
        "val_lock_filter": va_lock,
        "failure_anatomy_train": diagnose_failure_patterns(df_tr),
        "failure_anatomy_val": diagnose_failure_patterns(df_va),
        "db_diagnostics": db_diag,
        "setups": {
            "SNIPER_4M30_CONT_CLEAN_EDGE": {
                "family": "CONTINUATION",
                "min_prob": 0.68,
                "min_edge": 0.05,
                "max_share_ask": 0.72,
                "train": cont_tr,
                "val": cont_va,
            },
            "SNIPER_4M30_CT_BLOWOFF_WICK": {
                "family": "COUNTER_TREND",
                "max_share_ask": 0.30,
                "min_opp_wick_ratio": 0.38,
                "train": ct_tr,
                "val": ct_va,
            },
        },
        "parity_and_runtime": parity,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    freeze_path = ARTIFACTS_DIR / "early_4m30_freeze.json"
    freeze_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path = ARTIFACTS_DIR / "optimize_4m30_train_val.md"
    write_markdown_report(summary, report_path)

    print(json.dumps({
        "train_baseline": summary["train_baseline"],
        "val_baseline": summary["val_baseline"],
        "train_lock_filter": tr_lock,
        "val_lock_filter": va_lock,
        "cont_tr": cont_tr,
        "cont_va": cont_va,
        "ct_tr": ct_tr,
        "ct_va": ct_va,
        "parity": parity,
        "sha256": early_sha,
    }, indent=2))


if __name__ == "__main__":
    main()
