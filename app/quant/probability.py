from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge

from app.models import FeatureVector, KlineBar, ProbEstimate

if TYPE_CHECKING:
    from app.backtest.simulator import RoundCheckpoint


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _student_t5_cdf(x: float) -> float:
    """Exact closed-form CDF for Student-t with df=5."""
    u = float(x) / math.sqrt(5.0)
    denom = 1.0 + u * u
    val = 0.5 + (math.atan(u) + (u / denom) * (1.0 + 2.0 / (3.0 * denom))) / math.pi
    return max(1e-6, min(1.0 - 1e-6, val))


def _logit(p: float) -> float:
    p_c = max(0.002, min(0.998, p))
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-x))


DRIFT_FEATURE_NAMES: tuple[str, ...] = (
    "idx_minus_spot_z",
    "fut_minus_spot_z",
    "basis_dev_60m",
    "d_basis_1m",
    "d_basis_3m",
    "fut_lead_1m",
    "fut_lead_3m",
    "idx_lead_1m",
    "ret_1m_z",
    "ret_2m_z",
    "ret_3m_z",
    "ret_5m_z",
    "ret_10m_z",
    "ret_15m_z",
    "ret_30m_z",
    "spot_ntvi_1m",
    "spot_ntvi_3m",
    "fut_ntvi_1m",
    "fut_ntvi_3m",
    "fut_ntvi_5m",
    "fut_ntvi_15m",
    "fut_cvd_z1m",
    "fut_cvd_z3m",
    "clv_1m",
    "fut_clv_1m",
    "wick_asym",
    "vwap_z15m",
    "rev_1m_chop",
    "fut_flow_vol",
    "flow_price_div",
)

VOL_FEATURE_NAMES: tuple[str, ...] = (
    "fast_vol_ratio",
    "bar_range_sigma_ratio",
    "range3_sigma",
    "log_fut_vol_mult",
    "vol_ratio",
    "er_15m",
    "abs_ret_1m_z",
    "abs_ret_5m_z",
    "abs_fut_cvd_z1m",
    "utc_sin",
    "utc_cos",
    "utc_sin2",
    "utc_cos2",
)


def drift_feature_row(fv: FeatureVector) -> list[float]:
    return [
        float(fv.idx_minus_spot_z),
        float(fv.fut_minus_spot_z),
        float(fv.basis_dev_60m),
        float(fv.d_basis_1m),
        float(fv.d_basis_3m),
        float(fv.fut_lead_1m),
        float(fv.fut_lead_3m),
        float(fv.idx_lead_1m),
        float(fv.ret_1m_z),
        float(fv.ret_2m_z),
        float(fv.ret_3m_z),
        float(fv.ret_5m_z),
        float(fv.ret_10m_z),
        float(fv.ret_15m_z),
        float(fv.ret_30m_z),
        float(fv.spot_ntvi_1m),
        float(fv.spot_ntvi_3m),
        float(fv.fut_ntvi_1m),
        float(fv.fut_ntvi_3m),
        float(fv.fut_ntvi_5m),
        float(fv.fut_ntvi_15m),
        float(fv.fut_cvd_z1m),
        float(fv.fut_cvd_z3m),
        float(fv.clv_1m),
        float(fv.fut_clv_1m),
        float(fv.wick_asym),
        float(fv.vwap_z15m),
        float(fv.ret_1m_z) * (1.0 - max(0.0, min(1.0, float(fv.er_15m)))),
        float(fv.fut_ntvi_1m) * math.log1p(max(0.2, float(fv.fut_vol_mult))),
        float(fv.fut_cvd_z1m) - float(fv.ret_1m_z),
    ]


def vol_feature_row(fv: FeatureVector) -> list[float]:
    utc_sec = (int(fv.ts_ms // 1000) % 86400) if fv.ts_ms > 0 else (int(fv.utc_hour) * 3600)
    ang = 2.0 * math.pi * (utc_sec / 86400.0)
    return [
        float(fv.fast_vol_ratio),
        max(0.0, min(6.0, float(fv.bar_range_sigma_ratio))),
        float(fv.range3_sigma),
        math.log1p(max(0.2, float(fv.fut_vol_mult))),
        max(0.3, min(3.5, float(fv.vol_ratio))),
        max(0.0, min(1.0, float(fv.er_15m))),
        abs(float(fv.ret_1m_z)),
        abs(float(fv.ret_5m_z)),
        abs(float(fv.fut_cvd_z1m)),
        math.sin(ang),
        math.cos(ang),
        math.sin(2.0 * ang),
        math.cos(2.0 * ang),
    ]


def feature_row(fv: FeatureVector) -> list[float]:
    p_phys = _norm_cdf(fv.z_dist)
    z_logit = _logit(max(0.01, min(0.99, p_phys)))
    z_tau = z_logit / math.sqrt(max(fv.tau_min, 0.25))
    mtf_norm = fv.mtf_score / 3.0
    cvd_norm = max(-4.0, min(4.0, fv.cvd_zscore_60s)) / 4.0
    wick_diff = max(-4.0, min(4.0, fv.wick_rejection_up - fv.wick_rejection_down)) / 4.0
    obi = max(-1.0, min(1.0, fv.obi_blended))
    lead = max(-3.0, min(3.0, fv.lead_lag_z)) / 3.0
    return [z_logit, z_tau, mtf_norm, cvd_norm, wick_diff, obi, lead]


def _build_bar_matrices_for_fit(
    spot_bars: list[KlineBar],
    fut_bars: list[KlineBar],
    index_bars: list[KlineBar],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal 1m drift/vol feature matrices matching FeatureExtractor parity."""
    from app.quant.features import compute_ewma_vol

    n = len(spot_bars)
    fut_by_t = {b.open_time_ms: b for b in fut_bars}
    idx_by_t = {b.open_time_ms: b for b in index_bars}

    c = np.asarray([b.close for b in spot_bars], dtype=np.float64)
    o = np.asarray([b.open for b in spot_bars], dtype=np.float64)
    h = np.asarray([b.high for b in spot_bars], dtype=np.float64)
    l = np.asarray([b.low for b in spot_bars], dtype=np.float64)
    v = np.maximum(np.asarray([b.volume for b in spot_bars], dtype=np.float64), 1e-8)
    s_del = np.asarray([b.taker_delta for b in spot_bars], dtype=np.float64)
    ts_open = np.asarray([b.open_time_ms for b in spot_bars], dtype=np.int64)

    fc = np.asarray(
        [fut_by_t[t].close if t in fut_by_t else c[i] for i, t in enumerate(ts_open)],
        dtype=np.float64,
    )
    fh = np.asarray(
        [fut_by_t[t].high if t in fut_by_t else h[i] for i, t in enumerate(ts_open)],
        dtype=np.float64,
    )
    fl = np.asarray(
        [fut_by_t[t].low if t in fut_by_t else l[i] for i, t in enumerate(ts_open)],
        dtype=np.float64,
    )
    fv = np.maximum(
        np.asarray(
            [fut_by_t[t].volume if t in fut_by_t else v[i] for i, t in enumerate(ts_open)],
            dtype=np.float64,
        ),
        1e-8,
    )
    f_del = np.asarray(
        [fut_by_t[t].taker_delta if t in fut_by_t else s_del[i] for i, t in enumerate(ts_open)],
        dtype=np.float64,
    )
    ic = np.asarray(
        [idx_by_t[t].close if t in idx_by_t else c[i] for i, t in enumerate(ts_open)],
        dtype=np.float64,
    )

    log_c = np.log(np.maximum(c, 1e-9))
    log_fc = np.log(np.maximum(fc, 1e-9))
    log_ic = np.log(np.maximum(ic, 1e-9))

    sigma = np.full(n, 0.0008, dtype=np.float64)
    for i in range(5, n):
        sigma[i] = compute_ewma_vol(c[max(0, i - 60) : i + 1], lam=0.94, sigma_min=0.00025)

    def _nr(arr_log: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        out[k:] = (arr_log[k:] - arr_log[:-k]) / (sigma[k:] * math.sqrt(float(k)))
        return np.clip(out, -5.0, 5.0)

    r1_s, r2_s, r3_s = _nr(log_c, 1), _nr(log_c, 2), _nr(log_c, 3)
    r5_s, r10_s, r15_s, r30_s = _nr(log_c, 5), _nr(log_c, 10), _nr(log_c, 15), _nr(log_c, 30)
    r1_f, r3_f, r1_i = _nr(log_fc, 1), _nr(log_fc, 3), _nr(log_ic, 1)

    idx_minus_spot_z = np.zeros(n, dtype=np.float64)
    fut_minus_spot_z = np.zeros(n, dtype=np.float64)
    basis_dev_60m = np.zeros(n, dtype=np.float64)
    d_basis_1m = np.zeros(n, dtype=np.float64)
    d_basis_3m = np.zeros(n, dtype=np.float64)

    basis_bps = ((fc - ic) / np.maximum(ic, 1.0)) * 10_000.0
    idx_spread = log_ic - log_c
    fut_spread = log_fc - log_c
    for i in range(5, n):
        lo = max(0, i - 59)
        idx_minus_spot_z[i] = max(-4.0, min(4.0, (idx_spread[i] - float(np.median(idx_spread[lo : i + 1]))) / sigma[i]))
        fut_minus_spot_z[i] = max(-4.0, min(4.0, (fut_spread[i] - float(np.median(fut_spread[lo : i + 1]))) / sigma[i]))
        basis_dev_60m[i] = max(-4.0, min(4.0, (basis_bps[i] - float(np.median(basis_bps[lo : i + 1]))) / 5.0))
        d_basis_1m[i] = max(-4.0, min(4.0, (basis_bps[i] - basis_bps[i - 1]) / 3.0))
        d_basis_3m[i] = max(-4.0, min(4.0, (basis_bps[i] - basis_bps[i - 3]) / 4.0))

    fut_lead_1m = np.clip(r1_f - r1_s, -4.0, 4.0)
    fut_lead_3m = np.clip(r3_f - r3_s, -4.0, 4.0)
    idx_lead_1m = np.clip(r1_i - r1_s, -4.0, 4.0)

    def _roll_ntvi(del_arr: np.ndarray, vol_arr: np.ndarray, win: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - win + 1)
            vv = float(np.sum(vol_arr[lo : i + 1]))
            out[i] = max(-1.0, min(1.0, float(np.sum(del_arr[lo : i + 1])) / vv)) if vv > 1e-8 else 0.0
        return out

    s_ntvi_1 = _roll_ntvi(s_del, v, 1)
    s_ntvi_3 = _roll_ntvi(s_del, v, 3)
    f_ntvi_1 = _roll_ntvi(f_del, fv, 1)
    f_ntvi_3 = _roll_ntvi(f_del, fv, 3)
    f_ntvi_5 = _roll_ntvi(f_del, fv, 5)
    f_ntvi_15 = _roll_ntvi(f_del, fv, 15)

    f_cvd_z1 = np.zeros(n, dtype=np.float64)
    f_cvd_z3 = np.zeros(n, dtype=np.float64)
    f_vol_mult = np.ones(n, dtype=np.float64)
    vwap_z15 = np.zeros(n, dtype=np.float64)
    er_15 = np.zeros(n, dtype=np.float64)
    vol_ratio = np.ones(n, dtype=np.float64)
    fast_vol_ratio = np.ones(n, dtype=np.float64)
    range_sig = np.clip((h - l) / np.maximum(sigma * c, 1e-9), 0.0, 6.0)
    range3_sig = np.ones(n, dtype=np.float64)

    for i in range(5, n):
        lo20 = max(0, i - 20)
        ref_d = f_del[lo20:i]
        ref_v = fv[lo20:i]
        f_std20 = max(float(np.std(ref_d, ddof=1)) if len(ref_d) > 1 else 1.0, 1e-4)
        f_vmean = max(float(np.mean(ref_v)), 1e-4)
        f_cvd_z1[i] = max(-4.0, min(4.0, f_del[i] / f_std20))
        sum3 = float(np.sum(f_del[max(0, i - 2) : i + 1]))
        f_cvd_z3[i] = max(-4.0, min(4.0, sum3 / (f_std20 * math.sqrt(3.0))))
        f_vol_mult[i] = max(0.2, min(5.0, fv[i] / f_vmean))

        lo15 = max(0, i - 14)
        v15 = float(np.sum(fv[lo15 : i + 1]))
        if v15 > 1e-8:
            tp = (fh[lo15 : i + 1] + fl[lo15 : i + 1] + fc[lo15 : i + 1]) / 3.0
            vw = float(np.sum(tp * fv[lo15 : i + 1]) / v15)
            vwap_z15[i] = max(-4.0, min(4.0, math.log(max(fc[i], 1e-9) / max(vw, 1e-9)) / (sigma[i] * math.sqrt(15.0))))

        if i >= 15:
            net15 = abs(c[i] - c[i - 15])
            path15 = float(np.sum(np.abs(np.diff(c[i - 15 : i + 1]))))
            er_15[i] = max(0.0, min(1.0, net15 / max(path15, 1e-9)))
            vol_ratio[i] = max(0.3, min(3.5, sigma[i] / max(sigma[max(0, i - 5)], 0.00025)))

        r5_sl = np.diff(log_c[max(0, i - 5) : i + 1])
        rv5 = max(0.00015, math.sqrt(float(np.mean(r5_sl ** 2)))) if len(r5_sl) > 0 else sigma[i]
        fast_vol_ratio[i] = max(0.25, min(3.5, rv5 / sigma[i]))
        range3_sig[i] = float(np.mean(range_sig[max(0, i - 2) : i + 1]))

    rng = np.maximum(h - l, 1e-6)
    clv_1 = np.clip(((c - l) - (h - c)) / rng, -1.0, 1.0)
    frng = np.maximum(fh - fl, 1e-6)
    f_clv_1 = np.clip(((fc - fl) - (fh - fc)) / frng, -1.0, 1.0)
    wick_asym = np.clip(((np.minimum(o, c) - l) - (h - np.maximum(o, c))) / rng, -1.0, 1.0)

    X_drift = np.column_stack(
        [
            idx_minus_spot_z,
            fut_minus_spot_z,
            basis_dev_60m,
            d_basis_1m,
            d_basis_3m,
            fut_lead_1m,
            fut_lead_3m,
            idx_lead_1m,
            r1_s,
            r2_s,
            r3_s,
            r5_s,
            r10_s,
            r15_s,
            r30_s,
            s_ntvi_1,
            s_ntvi_3,
            f_ntvi_1,
            f_ntvi_3,
            f_ntvi_5,
            f_ntvi_15,
            f_cvd_z1,
            f_cvd_z3,
            clv_1,
            f_clv_1,
            wick_asym,
            vwap_z15,
            r1_s * (1.0 - er_15),
            f_ntvi_1 * np.log1p(f_vol_mult),
            f_cvd_z1 - r1_s,
        ]
    )

    utc_sec = (ts_open // 1000) % 86400
    ang = 2.0 * math.pi * (utc_sec / 86400.0)
    X_vol = np.column_stack(
        [
            fast_vol_ratio,
            range_sig,
            range3_sig,
            np.log1p(f_vol_mult),
            vol_ratio,
            er_15,
            np.abs(r1_s),
            np.abs(r5_s),
            np.abs(f_cvd_z1),
            np.sin(ang),
            np.cos(ang),
            np.sin(2.0 * ang),
            np.cos(2.0 * ang),
        ]
    )
    return X_drift, X_vol, log_c, sigma, ts_open


class ProbabilityModel:
    """Bayes-MMSE multi-feed Student-t5 predictor with legacy L2-logistic fallback."""

    def __init__(self, weights_path: Optional[str | Path] = None) -> None:
        # Legacy L2 logistic fields (used by WalkForwardBacktester on 7-feature X & Spot-only tests)
        self.mode: Literal["legacy_l2", "bayes_t5_v4"] = "legacy_l2"
        self.coef: list[float] = [1.02, 0.20, 0.0, 0.10, 0.06, 0.08, 0.05]
        self.intercept: float = 0.0
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0
        self.model_version: str = "brownian-prior-v2"
        self.oos_brier: Optional[float] = None

        # Multi-horizon Bayes-MMSE drift + heteroskedastic Student-t5 parameters (k = 1,2,3,4 min)
        self.horizons: dict[int, dict[str, Any]] = {}

        if weights_path is not None:
            p = Path(weights_path)
            if p.exists():
                self.load_weights(p)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_version: str = "walkforward-l2-platt-v2",
        C: float = 0.25,
    ) -> "ProbabilityModel":
        """Fit constrained L2 logistic model (coef[mtf_norm] >= 0) + zero-bias Platt scaling strictly IS."""
        self.mode = "legacy_l2"
        if len(X) < 30:
            return self

        n = len(X)
        split = int(n * 0.80)
        if split >= 20 and (n - split) >= 10:
            X_base, y_base = X[:split], y[:split]
            X_platt, y_platt = X[split:], y[split:]
        else:
            X_base, y_base = X, y
            X_platt, y_platt = X, y

        n_b = max(len(X_base), 1)
        n_feat = X_base.shape[1]
        y_b = np.asarray(y_base, dtype=np.float64)

        def _obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = X_base @ w
            loss = float(np.mean(np.logaddexp(0.0, logits) - y_b * logits))
            reg = (0.5 / (C * n_b)) * float(np.dot(w, w))
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
            grad = (X_base.T @ (probs - y_b)) / n_b + (1.0 / (C * n_b)) * w
            return loss + reg, grad

        w0 = np.zeros(n_feat, dtype=np.float64)
        if n_feat >= 1:
            w0[0] = 1.0
        if n_feat >= 2:
            w0[1] = 0.15
        bounds = [(0.0, None) if i == 2 else (None, None) for i in range(n_feat)]

        res = minimize(
            _obj_grad,
            w0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 1000, "ftol": 1e-10},
        )
        coef_arr = np.asarray(res.x, dtype=np.float64)
        if n_feat > 5 and np.allclose(X_base[:, 5], 0.0):
            coef_arr[5] = 0.08
        if n_feat > 6 and np.allclose(X_base[:, 6], 0.0):
            coef_arr[6] = 0.05

        self.coef = [float(v) for v in coef_arr]
        self.intercept = 0.0

        raw_logits = X_platt @ coef_arr
        if len(np.unique(y_platt)) == 2:
            platt = LogisticRegression(C=1.0, fit_intercept=False, max_iter=500, solver="lbfgs")
            platt.fit(raw_logits.reshape(-1, 1), y_platt)
            a = float(platt.coef_[0][0])
            if 0.50 <= a <= 1.50:
                self.platt_a = a
                self.platt_b = 0.0
            else:
                self.platt_a = 1.0
                self.platt_b = 0.0
        self.model_version = model_version
        return self

    def fit_multifeed(
        self,
        spot_bars: list[KlineBar],
        fut_bars: list[KlineBar],
        index_bars: list[KlineBar],
        train_checkpoints: list["RoundCheckpoint"],
        eval_start_epoch: int,
        model_version: str = "bayes-multifeed-t5-v4",
    ) -> "ProbabilityModel":
        """Fit zero-bias peg-demeaned Bayes-MMSE drift + heteroskedastic t5 model strictly on Train."""
        # Fit legacy fallback weights too for compatibility
        if len(train_checkpoints) >= 30:
            X_leg = np.asarray([feature_row(cp.features) for cp in train_checkpoints], dtype=np.float64)
            y_leg = np.asarray([cp.y_up for cp in train_checkpoints], dtype=np.int32)
            self.fit(X_leg, y_leg, model_version=model_version, C=0.25)

        X_drift, X_vol, log_c, sigma, ts_open = _build_bar_matrices_for_fit(
            spot_bars, fut_bars, index_bars
        )
        tr_start = max(80, int(np.searchsorted(ts_open, eval_start_epoch * 1000)))
        n_bars = len(spot_bars)

        horizons: dict[int, dict[str, Any]] = {}
        for k in (1, 2, 3, 4):
            valid_end = n_bars - k
            idxs = np.arange(tr_start, valid_end)
            yk = np.clip(
                (log_c[idxs + k] - log_c[idxs]) / (sigma[idxs] * math.sqrt(float(k))),
                -4.5,
                4.5,
            )
            yk_scale = np.clip(np.abs(yk) / 0.79788456, 0.25, 3.5)

            Xd_sub = X_drift[idxs]
            rms = np.sqrt(np.mean(Xd_sub ** 2, axis=0)) + 1e-8
            reg_d = Ridge(alpha=12000.0, fit_intercept=False)
            reg_d.fit(Xd_sub / rms, yk)

            reg_v = Ridge(alpha=1500.0, fit_intercept=True)
            reg_v.fit(X_vol[idxs], yk_scale)

            horizons[k] = {
                "drift_rms": [float(v) for v in rms],
                "drift_coef": [float(v) for v in reg_d.coef_],
                "vol_coef": [float(v) for v in reg_v.coef_],
                "vol_intercept": float(reg_v.intercept_),
                "platt_a": 1.15,
            }

        # Calibrate horizon Platt scaling strictly on training RoundCheckpoints (zero intercept)
        self.horizons = horizons
        self.mode = "bayes_t5_v4"
        self.model_version = model_version

        for m in (1, 2, 3, 4):
            k = 5 - m
            cps_m = [cp for cp in train_checkpoints if cp.checkpoint_m == m]
            if len(cps_m) < 50:
                continue
            h_cfg = self.horizons[k]
            rms_arr = np.asarray(h_cfg["drift_rms"], dtype=np.float64)
            w_d = np.asarray(h_cfg["drift_coef"], dtype=np.float64)
            w_v = np.asarray(h_cfg["vol_coef"], dtype=np.float64)
            b_v = float(h_cfg["vol_intercept"])

            logits_k = []
            y_k = []
            for cp in cps_m:
                xd = np.asarray(drift_feature_row(cp.features), dtype=np.float64)
                xv = np.asarray(vol_feature_row(cp.features), dtype=np.float64)
                mu_hat = float(np.dot(xd / rms_arr, w_d))
                s_hat = max(0.55, min(2.50, b_v + float(np.dot(xv, w_v))))
                p_t5 = _student_t5_cdf((cp.features.z_dist + mu_hat) / s_hat)
                logits_k.append([_logit(p_t5)])
                y_k.append(cp.y_up)
            y_arr = np.asarray(y_k, dtype=np.int32)
            if len(np.unique(y_arr)) == 2:
                cal = LogisticRegression(C=1.0, fit_intercept=False, max_iter=500)
                cal.fit(np.asarray(logits_k, dtype=np.float64), y_arr)
                a = float(cal.coef_[0][0])
                h_cfg["platt_a"] = max(0.65, min(1.50, a))
        return self

    def _predict_horizon_params(self, fv: FeatureVector) -> tuple[float, float, float, list[float]]:
        """Interpolate (mu_drift_z, vol_scale, platt_a, weighted_drift_contribs) across k=1..4."""
        tau_c = max(1.0, min(4.0, float(fv.tau_min)))
        k_lo = int(math.floor(tau_c))
        k_hi = int(math.ceil(tau_c))
        alpha = tau_c - k_lo

        xd = drift_feature_row(fv)
        xv = vol_feature_row(fv)

        def _eval_k(k: int) -> tuple[float, float, float, list[float]]:
            cfg = self.horizons.get(k) or next(iter(self.horizons.values()))
            rms = cfg["drift_rms"]
            w_d = cfg["drift_coef"]
            w_v = cfg["vol_coef"]
            contribs = [(x / max(r, 1e-8)) * w for x, r, w in zip(xd, rms, w_d)]
            mu_val = float(sum(contribs))
            s_val = float(cfg["vol_intercept"]) + sum(x * w for x, w in zip(xv, w_v))
            s_val = max(0.55, min(2.50, s_val))
            pa = float(cfg.get("platt_a", 1.0))
            return mu_val, s_val, pa, contribs

        mu_lo, s_lo, pa_lo, c_lo = _eval_k(k_lo)
        if k_hi == k_lo:
            return mu_lo, s_lo, pa_lo, c_lo
        mu_hi, s_hi, pa_hi, c_hi = _eval_k(k_hi)
        mu = (1.0 - alpha) * mu_lo + alpha * mu_hi
        s = (1.0 - alpha) * s_lo + alpha * s_hi
        pa = (1.0 - alpha) * pa_lo + alpha * pa_hi
        contribs = [(1.0 - alpha) * a + alpha * b for a, b in zip(c_lo, c_hi)]
        return mu, s, pa, contribs

    @staticmethod
    def _top_drivers_vi(
        fv: FeatureVector,
        contribs: list[float],
        cvd_live_contrib: float = 0.0,
        obi_live_contrib: float = 0.0,
        lead_live_contrib: float = 0.0,
    ) -> list[str]:
        """Summarize top causal microstructure groups driving mu_drift_z in Vietnamese."""
        # Indices in DRIFT_FEATURE_NAMES:
        # 0..7: cross-venue Futures/Index lead & basis | 8..14: MTF momentum |
        # 15..22: Taker NTVI/CVD | 23..29: Candle CLV, VWAP & Exhaustion
        groups = [
            ("Futures/Index dẫn nhịp", sum(contribs[0:8]) + lead_live_contrib),
            ("Động lượng đa khung", sum(contribs[8:15])),
            ("Dòng tiền Taker Futures", sum(contribs[15:23])),
            ("Cấu trúc nến & VWAP", sum(contribs[23:30])),
        ]
        if abs(cvd_live_contrib) >= 0.005:
            groups.append(("CVD 15s đột biến", cvd_live_contrib))
        if abs(obi_live_contrib) >= 0.005 or abs(fv.obi_blended) >= 0.08:
            groups.append(("Sổ lệnh L2 OBI", obi_live_contrib or (0.08 * fv.obi_blended)))
        groups.sort(key=lambda item: abs(item[1]), reverse=True)
        out: list[str] = []
        for label, val in groups[:3]:
            if abs(val) < 0.004:
                continue
            arrow = "↑" if val >= 0 else "↓"
            out.append(f"{label} {arrow}{abs(val) * 100:.1f}%")
        return out

    def predict(self, fv: FeatureVector) -> ProbEstimate:
        p_phys_up = max(0.005, min(0.995, _norm_cdf(fv.z_dist)))
        chart_dir: Literal["UP", "DOWN"] = "UP" if fv.z_dist >= 0 else "DOWN"
        if not fv.is_valid:
            return ProbEstimate(
                p_phys_up=0.5,
                p_cal_up=0.5,
                p_cal_down=0.5,
                confidence_band=(0.45, 0.55),
                model_version=self.model_version,
                oos_brier=self.oos_brier,
                mu_drift_z=0.0,
                vol_scale=1.0,
                ai_dir=chart_dir,
                chart_dir=chart_dir,
                counter_chart=False,
                drivers_vi=[],
            )

        mu_drift = 0.0
        vol_scale = 1.0
        drivers_vi: list[str] = []

        if self.mode == "bayes_t5_v4" and self.horizons:
            mu_bar, vol_scale, platt_a, contribs = self._predict_horizon_params(fv)
            # Live WebSocket sub-minute microstructure fusion (zero impact on historical 1m Holdout parity)
            cvd_accel = max(-1.0, min(1.0, (float(fv.cvd_zscore_15s) - float(fv.cvd_zscore_60s)) / 2.5))
            obi_c = max(-1.0, min(1.0, float(fv.obi_blended)))
            lead_c = max(-1.0, min(1.0, float(fv.lead_lag_z) / 2.5))
            wick_live = (
                max(-1.0, min(1.0, float(fv.wick_up_range) - float(fv.wick_down_range)))
                if float(fv.bar_range_sigma_ratio) >= 0.6 and (abs(obi_c) > 1e-4 or abs(cvd_accel) > 1e-4)
                else 0.0
            )
            cvd_live_contrib = 0.09 * cvd_accel
            obi_live_contrib = 0.08 * obi_c
            lead_live_contrib = 0.07 * lead_c
            mu_live = cvd_live_contrib + obi_live_contrib + lead_live_contrib + 0.05 * wick_live
            mu_drift = max(-1.25, min(1.25, mu_bar + mu_live))
            z_eff = (fv.z_dist + mu_drift) / max(0.55, min(2.50, vol_scale))
            p_t5 = _student_t5_cdf(z_eff)
            cal_logit = platt_a * _logit(p_t5)
            p_cal_up = max(0.005, min(0.995, _sigmoid(cal_logit)))
            drivers_vi = self._top_drivers_vi(
                fv,
                contribs,
                cvd_live_contrib=cvd_live_contrib,
                obi_live_contrib=obi_live_contrib,
                lead_live_contrib=lead_live_contrib,
            )
        else:
            row = feature_row(fv)
            raw_logit = self.intercept + sum(w * x for w, x in zip(self.coef, row))
            cal_logit = self.platt_a * raw_logit + self.platt_b
            p_cal_up = max(0.005, min(0.995, _sigmoid(cal_logit)))

        p_cal_down = max(0.005, min(0.995, 1.0 - p_cal_up))
        ai_dir: Literal["UP", "DOWN"] = "UP" if p_cal_up >= 0.5 else "DOWN"
        counter_chart = ai_dir != chart_dir

        half_band = min(0.12, 0.025 + 0.015 * math.sqrt(max(fv.tau_min, 0.25)))
        band = (
            round(max(0.005, p_cal_up - half_band), 4),
            round(min(0.995, p_cal_up + half_band), 4),
        )
        return ProbEstimate(
            p_phys_up=round(p_phys_up, 4),
            p_cal_up=round(p_cal_up, 4),
            p_cal_down=round(p_cal_down, 4),
            confidence_band=band,
            model_version=self.model_version,
            oos_brier=self.oos_brier,
            mu_drift_z=round(mu_drift, 4),
            vol_scale=round(vol_scale, 3),
            ai_dir=ai_dir,
            chart_dir=chart_dir,
            counter_chart=counter_chart,
            drivers_vi=drivers_vi,
        )

    def save_weights(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "mode": self.mode,
            "coef": self.coef,
            "intercept": self.intercept,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "model_version": self.model_version,
            "oos_brier": self.oos_brier,
        }
        if self.mode == "bayes_t5_v4" and self.horizons:
            payload["drift_features"] = list(DRIFT_FEATURE_NAMES)
            payload["vol_features"] = list(VOL_FEATURE_NAMES)
            payload["horizons"] = {str(k): v for k, v in self.horizons.items()}
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_weights(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.coef = [float(x) for x in data.get("coef", [1.02, 0.20, 0.0, 0.10, 0.06, 0.08, 0.05])]
        if len(self.coef) > 5 and abs(self.coef[5]) < 1e-12:
            self.coef[5] = 0.08
        if len(self.coef) > 6 and abs(self.coef[6]) < 1e-12:
            self.coef[6] = 0.05
        self.intercept = float(data.get("intercept", 0.0))
        self.platt_a = float(data.get("platt_a", 1.0))
        self.platt_b = float(data.get("platt_b", 0.0))
        self.model_version = str(data.get("model_version", "loaded-v1"))
        self.oos_brier = data.get("oos_brier")

        raw_h = data.get("horizons")
        if data.get("mode") == "bayes_t5_v4" and isinstance(raw_h, dict) and raw_h:
            self.mode = "bayes_t5_v4"
            self.horizons = {
                int(k): {
                    "drift_rms": [float(x) for x in v["drift_rms"]],
                    "drift_coef": [float(x) for x in v["drift_coef"]],
                    "vol_coef": [float(x) for x in v["vol_coef"]],
                    "vol_intercept": float(v["vol_intercept"]),
                    "platt_a": float(v.get("platt_a", 1.0)),
                }
                for k, v in raw_h.items()
            }
        else:
            self.mode = "legacy_l2"
            self.horizons = {}
