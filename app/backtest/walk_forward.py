from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

from app.backtest.data_loader import load_or_fetch_binance_1m, resample_klines
from app.backtest.simulator import RoundCheckpoint, build_round_checkpoints, simulate_checkpoints
from app.config import get_settings
from app.models import KlineBar
from app.quant.probability import ProbabilityModel, feature_row


def compute_brier_and_ece(
    preds: list[float],
    trues: list[int],
    n_bins: int = 10,
) -> tuple[float, float]:
    if not preds:
        return 0.25, 0.0
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(trues, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))

    ece = 0.0
    n = len(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(avg_conf - avg_acc)
    return round(brier, 6), round(ece, 6)


class WalkForwardBacktester:
    """Purged Walk-Forward Cross-Validation Engine (zero look-ahead)."""

    def __init__(
        self,
        n_folds: int = 5,
        purge_gap_sec: int = 3600,
    ) -> None:
        self.n_folds = n_folds
        self.purge_gap_sec = purge_gap_sec

    def _generate_folds(
        self,
        checkpoints: list[RoundCheckpoint],
    ) -> list[tuple[list[RoundCheckpoint], list[RoundCheckpoint]]]:
        epochs = sorted({cp.epoch for cp in checkpoints})
        if len(epochs) < self.n_folds * 40:
            raise ValueError(f"Insufficient rounds ({len(epochs)}) for {self.n_folds} folds")

        # Reserve initial 40% as minimum IS history, split remaining 60% into n_folds OOS blocks
        min_train_idx = int(len(epochs) * 0.40)
        rem = len(epochs) - min_train_idx
        fold_size = max(1, rem // self.n_folds)

        folds: list[tuple[list[RoundCheckpoint], list[RoundCheckpoint]]] = []
        for f in range(self.n_folds):
            oos_start_idx = min_train_idx + f * fold_size
            oos_end_idx = (
                len(epochs)
                if f == self.n_folds - 1
                else min(len(epochs), oos_start_idx + fold_size)
            )
            if oos_start_idx >= len(epochs):
                break
            oos_start_epoch = epochs[oos_start_idx]
            oos_end_epoch = epochs[oos_end_idx - 1]
            is_end_epoch = oos_start_epoch - self.purge_gap_sec

            is_cps = [cp for cp in checkpoints if cp.epoch <= is_end_epoch]
            oos_cps = [
                cp for cp in checkpoints if oos_start_epoch <= cp.epoch <= oos_end_epoch
            ]
            if is_cps and oos_cps:
                folds.append((is_cps, oos_cps))
        return folds

    def run(
        self,
        bars_1m: list[KlineBar],
        profile_name: Literal["ULTRA_STRICT", "STANDARD"] = "ULTRA_STRICT",
        save_artifacts: bool = True,
        artifacts_dir: Optional[Path] = None,
        checkpoints: Optional[list[RoundCheckpoint]] = None,
    ) -> dict[str, Any]:
        if checkpoints is None:
            bars_5m = resample_klines(bars_1m, 5)
            bars_15m = resample_klines(bars_1m, 15)
            checkpoints = build_round_checkpoints(bars_1m, bars_5m, bars_15m)
        folds = self._generate_folds(checkpoints)

        fold_results: list[dict[str, Any]] = []
        all_oos_preds: list[float] = []
        all_oos_trues: list[int] = []
        all_is_preds: list[float] = []
        all_is_trues: list[int] = []

        agg_oos_1x = {
            "rounds": 0,
            "hours": 0.0,
            "signals": 0,
            "wins": 0,
            "losses": 0,
            "mode_a_signals": 0,
            "mode_a_wins": 0,
            "mode_a_gross_win": 0.0,
            "mode_a_gross_loss": 0.0,
            "mode_a_net_pnl": 0.0,
            "mode_a_unit_sum": 0.0,
            "mode_b_signals": 0,
            "mode_b_wins": 0,
            "mode_b_gross_win": 0.0,
            "mode_b_gross_loss": 0.0,
            "mode_b_net_pnl": 0.0,
            "mode_b_unit_sum": 0.0,
            "mode_b_mult_sum": 0.0,
            "mode_b_pos_folds": 0,
            "gross_win": 0.0,
            "gross_loss": 0.0,
            "net_pnl": 0.0,
            "max_dd": 0.0,
        }
        agg_oos_15x = {"signals": 0, "wins": 0, "net_pnl": 0.0, "gross_win": 0.0, "gross_loss": 0.0}
        agg_oos_20x = {"signals": 0, "wins": 0, "net_pnl": 0.0, "gross_win": 0.0, "gross_loss": 0.0}
        agg_oos_d3 = {"signals": 0, "invalidated": 0, "wins": 0, "mode_a_signals": 0, "mode_a_wins": 0, "mode_a_net_pnl": 0.0, "mode_a_gw": 0.0, "mode_a_gl": 0.0, "net_pnl": 0.0, "gross_win": 0.0, "gross_loss": 0.0}
        agg_oos_d8 = {"signals": 0, "invalidated": 0, "wins": 0, "mode_a_signals": 0, "mode_a_wins": 0, "mode_a_net_pnl": 0.0, "mode_a_gw": 0.0, "mode_a_gl": 0.0, "net_pnl": 0.0, "gross_win": 0.0, "gross_loss": 0.0}
        agg_oos_kill = {"signals": 0, "blocked": 0, "wins": 0, "net_pnl": 0.0, "gross_win": 0.0, "gross_loss": 0.0, "max_dd": 0.0}

        last_model: Optional[ProbabilityModel] = None

        for idx, (is_cps, oos_cps) in enumerate(folds, start=1):
            X_is = np.asarray([feature_row(cp.features) for cp in is_cps], dtype=np.float64)
            y_is = np.asarray([cp.y_up for cp in is_cps], dtype=np.int32)

            model = ProbabilityModel()
            model.fit(X_is, y_is, model_version=f"walkforward-l2-platt-v2-f{idx}", C=0.25)
            last_model = model

            is_sim = simulate_checkpoints(is_cps, model, profile_name=profile_name, slippage_mult=1.0)
            oos_sim_1x = simulate_checkpoints(oos_cps, model, profile_name=profile_name, slippage_mult=1.0)
            oos_sim_15x = simulate_checkpoints(oos_cps, model, profile_name=profile_name, slippage_mult=1.5)
            oos_sim_20x = simulate_checkpoints(oos_cps, model, profile_name=profile_name, slippage_mult=2.0)
            oos_sim_d3 = simulate_checkpoints(oos_cps, model, profile_name=profile_name, slippage_mult=1.0, latency_sec=3.0)
            oos_sim_d8 = simulate_checkpoints(oos_cps, model, profile_name=profile_name, slippage_mult=1.0, latency_sec=8.0)
            oos_sim_kill = simulate_checkpoints(oos_cps, model, profile_name=profile_name, slippage_mult=1.0, use_default_risk=True)

            is_brier, is_ece = compute_brier_and_ece(is_sim["preds_up"], is_sim["trues_up"])
            oos_brier, oos_ece = compute_brier_and_ece(oos_sim_1x["preds_up"], oos_sim_1x["trues_up"])

            all_is_preds.extend(is_sim["preds_up"])
            all_is_trues.extend(is_sim["trues_up"])
            all_oos_preds.extend(oos_sim_1x["preds_up"])
            all_oos_trues.extend(oos_sim_1x["trues_up"])

            # Verify zero IS/OOS overlap
            max_is_epoch = max(cp.epoch for cp in is_cps)
            min_oos_epoch = min(cp.epoch for cp in oos_cps)
            purge_sec_actual = min_oos_epoch - max_is_epoch

            fold_results.append(
                {
                    "fold": idx,
                    "is_rounds": is_sim["total_rounds"],
                    "oos_rounds": oos_sim_1x["total_rounds"],
                    "purge_gap_sec": purge_sec_actual,
                    "is": {
                        "signals": is_sim["signals"],
                        "signals_per_hour": is_sim["signals_per_hour"],
                        "win_rate": is_sim["win_rate"],
                        "mode_a_signals": is_sim["mode_a_signals"],
                        "mode_a_win_rate": is_sim["mode_a_win_rate"],
                        "mode_b_signals": is_sim["mode_b_signals"],
                        "mode_b_win_rate": is_sim["mode_b_win_rate"],
                        "profit_factor": is_sim["profit_factor"],
                        "net_pnl_usdt": is_sim["net_pnl_usdt"],
                        "brier": is_brier,
                        "ece": is_ece,
                    },
                    "oos_1x": {
                        "signals": oos_sim_1x["signals"],
                        "signals_per_hour": oos_sim_1x["signals_per_hour"],
                        "win_rate": oos_sim_1x["win_rate"],
                        "mode_a_signals": oos_sim_1x["mode_a_signals"],
                        "mode_a_win_rate": oos_sim_1x["mode_a_win_rate"],
                        "mode_b_signals": oos_sim_1x["mode_b_signals"],
                        "mode_b_win_rate": oos_sim_1x["mode_b_win_rate"],
                        "mode_b_net_pnl": oos_sim_1x["mode_b_net_pnl"],
                        "profit_factor": oos_sim_1x["profit_factor"],
                        "net_pnl_usdt": oos_sim_1x["net_pnl_usdt"],
                        "expectancy_usdt": oos_sim_1x["expectancy_usdt"],
                        "max_drawdown_pct": oos_sim_1x["max_drawdown_pct"],
                        "brier": oos_brier,
                        "ece": oos_ece,
                    },
                    "oos_1_5x_net_pnl": oos_sim_15x["net_pnl_usdt"],
                    "oos_2_0x_net_pnl": oos_sim_20x["net_pnl_usdt"],
                    "oos_delay_3s_net_pnl": oos_sim_d3["net_pnl_usdt"],
                    "oos_delay_8s_net_pnl": oos_sim_d8["net_pnl_usdt"],
                    "oos_with_kill_net_pnl": oos_sim_kill["net_pnl_usdt"],
                }
            )

            agg_oos_1x["rounds"] += int(oos_sim_1x["total_rounds"])
            agg_oos_1x["hours"] += float(oos_sim_1x["total_hours"])
            agg_oos_1x["signals"] += int(oos_sim_1x["signals"])
            agg_oos_1x["wins"] += int(oos_sim_1x["wins"])
            agg_oos_1x["losses"] += int(oos_sim_1x["losses"])
            ma_cnt = int(oos_sim_1x["mode_a_signals"])
            mb_cnt = int(oos_sim_1x["mode_b_signals"])
            agg_oos_1x["mode_a_signals"] += ma_cnt
            agg_oos_1x["mode_a_wins"] += int(oos_sim_1x["mode_a_wins"])
            agg_oos_1x["mode_a_gross_win"] += float(oos_sim_1x["mode_a_gross_win"])
            agg_oos_1x["mode_a_gross_loss"] += float(oos_sim_1x["mode_a_gross_loss"])
            agg_oos_1x["mode_a_net_pnl"] += float(oos_sim_1x["mode_a_net_pnl"])
            agg_oos_1x["mode_a_unit_sum"] += float(oos_sim_1x["mode_a_unit_return"]) * ma_cnt
            agg_oos_1x["mode_b_signals"] += mb_cnt
            agg_oos_1x["mode_b_wins"] += int(oos_sim_1x["mode_b_wins"])
            agg_oos_1x["mode_b_gross_win"] += float(oos_sim_1x["mode_b_gross_win"])
            agg_oos_1x["mode_b_gross_loss"] += float(oos_sim_1x["mode_b_gross_loss"])
            agg_oos_1x["mode_b_net_pnl"] += float(oos_sim_1x["mode_b_net_pnl"])
            agg_oos_1x["mode_b_unit_sum"] += float(oos_sim_1x["mode_b_unit_return"]) * mb_cnt
            agg_oos_1x["mode_b_mult_sum"] += float(oos_sim_1x["mode_b_avg_multiplier"]) * mb_cnt
            if float(oos_sim_1x["mode_b_net_pnl"]) > 0:
                agg_oos_1x["mode_b_pos_folds"] += 1
            agg_oos_1x["gross_win"] += float(oos_sim_1x["gross_win_usdt"])
            agg_oos_1x["gross_loss"] += float(oos_sim_1x["gross_loss_usdt"])
            agg_oos_1x["net_pnl"] += float(oos_sim_1x["net_pnl_usdt"])
            agg_oos_1x["max_dd"] = max(agg_oos_1x["max_dd"], float(oos_sim_1x["max_drawdown_pct"]))

            agg_oos_15x["signals"] += int(oos_sim_15x["signals"])
            agg_oos_15x["wins"] += int(oos_sim_15x["wins"])
            agg_oos_15x["net_pnl"] += float(oos_sim_15x["net_pnl_usdt"])
            agg_oos_15x["gross_win"] += float(oos_sim_15x["gross_win_usdt"])
            agg_oos_15x["gross_loss"] += float(oos_sim_15x["gross_loss_usdt"])

            agg_oos_20x["signals"] += int(oos_sim_20x["signals"])
            agg_oos_20x["wins"] += int(oos_sim_20x["wins"])
            agg_oos_20x["net_pnl"] += float(oos_sim_20x["net_pnl_usdt"])
            agg_oos_20x["gross_win"] += float(oos_sim_20x["gross_win_usdt"])
            agg_oos_20x["gross_loss"] += float(oos_sim_20x["gross_loss_usdt"])

            for agg_d, sim_d in ((agg_oos_d3, oos_sim_d3), (agg_oos_d8, oos_sim_d8)):
                agg_d["signals"] += int(sim_d["signals"])
                agg_d["invalidated"] += int(sim_d["latency_invalidated"])
                agg_d["wins"] += int(sim_d["wins"])
                agg_d["mode_a_signals"] += int(sim_d["mode_a_signals"])
                agg_d["mode_a_wins"] += int(sim_d["mode_a_wins"])
                agg_d["mode_a_net_pnl"] += float(sim_d["mode_a_net_pnl"])
                agg_d["mode_a_gw"] += float(sim_d["mode_a_gross_win"])
                agg_d["mode_a_gl"] += float(sim_d["mode_a_gross_loss"])
                agg_d["net_pnl"] += float(sim_d["net_pnl_usdt"])
                agg_d["gross_win"] += float(sim_d["gross_win_usdt"])
                agg_d["gross_loss"] += float(sim_d["gross_loss_usdt"])

            agg_oos_kill["signals"] += int(oos_sim_kill["signals"])
            agg_oos_kill["blocked"] += int(oos_sim_kill["risk_blocked"])
            agg_oos_kill["wins"] += int(oos_sim_kill["wins"])
            agg_oos_kill["net_pnl"] += float(oos_sim_kill["net_pnl_usdt"])
            agg_oos_kill["gross_win"] += float(oos_sim_kill["gross_win_usdt"])
            agg_oos_kill["gross_loss"] += float(oos_sim_kill["gross_loss_usdt"])
            agg_oos_kill["max_dd"] = max(agg_oos_kill["max_dd"], float(oos_sim_kill["max_drawdown_pct"]))

        agg_is_brier, agg_is_ece = compute_brier_and_ece(all_is_preds, all_is_trues)
        agg_oos_brier, agg_oos_ece = compute_brier_and_ece(all_oos_preds, all_oos_trues)

        oos_sigs = agg_oos_1x["signals"]
        oos_hours = max(agg_oos_1x["hours"], 1e-6)
        oos_wr = (agg_oos_1x["wins"] / oos_sigs) if oos_sigs > 0 else 0.0
        ma_sigs = agg_oos_1x["mode_a_signals"]
        mb_sigs = agg_oos_1x["mode_b_signals"]
        ma_wr = (agg_oos_1x["mode_a_wins"] / ma_sigs) if ma_sigs > 0 else 0.0
        mb_wr = (agg_oos_1x["mode_b_wins"] / mb_sigs) if mb_sigs > 0 else 0.0

        def _pf(gw: float, gl: float) -> float:
            return round(gw / gl, 4) if gl > 1e-9 else (round(gw, 4) if gw > 0 else 0.0)

        exact_oos_pf = _pf(agg_oos_1x["gross_win"], agg_oos_1x["gross_loss"])
        true_avg_fold_pf = round(
            sum(float(f["oos_1x"]["profit_factor"]) for f in fold_results)
            / max(len(fold_results), 1),
            4,
        )
        pf_15x = _pf(agg_oos_15x["gross_win"], agg_oos_15x["gross_loss"])
        pf_20x = _pf(agg_oos_20x["gross_win"], agg_oos_20x["gross_loss"])

        summary = {
            "profile": profile_name,
            "data_bars_1m": len(bars_1m),
            "total_checkpoints": len(checkpoints),
            "n_folds": len(fold_results),
            "purge_gap_sec": self.purge_gap_sec,
            "is_aggregate": {
                "brier": agg_is_brier,
                "ece": agg_is_ece,
            },
            "oos_aggregate": {
                "rounds": agg_oos_1x["rounds"],
                "hours": round(oos_hours, 2),
                "signals": oos_sigs,
                "signals_per_hour": round(oos_sigs / oos_hours, 3),
                "wins": agg_oos_1x["wins"],
                "losses": agg_oos_1x["losses"],
                "win_rate": round(oos_wr, 4),
                "mode_a_signals": ma_sigs,
                "mode_a_wins": agg_oos_1x["mode_a_wins"],
                "mode_a_win_rate": round(ma_wr, 4),
                "mode_a_profit_factor": _pf(agg_oos_1x["mode_a_gross_win"], agg_oos_1x["mode_a_gross_loss"]),
                "mode_a_net_pnl_usdt": round(agg_oos_1x["mode_a_net_pnl"], 2),
                "mode_a_unit_return": round(agg_oos_1x["mode_a_unit_sum"] / ma_sigs, 4) if ma_sigs > 0 else 0.0,
                "mode_b_signals": mb_sigs,
                "mode_b_wins": agg_oos_1x["mode_b_wins"],
                "mode_b_win_rate": round(mb_wr, 4),
                "mode_b_profit_factor": _pf(agg_oos_1x["mode_b_gross_win"], agg_oos_1x["mode_b_gross_loss"]),
                "mode_b_net_pnl_usdt": round(agg_oos_1x["mode_b_net_pnl"], 2),
                "mode_b_unit_return": round(agg_oos_1x["mode_b_unit_sum"] / mb_sigs, 4) if mb_sigs > 0 else 0.0,
                "mode_b_avg_multiplier": round(agg_oos_1x["mode_b_mult_sum"] / mb_sigs, 2) if mb_sigs > 0 else 0.0,
                "mode_b_positive_folds": agg_oos_1x["mode_b_pos_folds"],
                "profit_factor": exact_oos_pf,
                "aggregate_profit_factor": exact_oos_pf,
                "avg_fold_profit_factor": true_avg_fold_pf,
                "positive_folds": sum(1 for f in fold_results if float(f["oos_1x"]["net_pnl_usdt"]) > 0),
                "net_pnl_usdt_1x": round(agg_oos_1x["net_pnl"], 2),
                "expectancy_usdt_1x": round(agg_oos_1x["net_pnl"] / oos_sigs, 4) if oos_sigs > 0 else 0.0,
                "max_drawdown_pct": round(agg_oos_1x["max_dd"], 2),
                "brier": agg_oos_brier,
                "ece": agg_oos_ece,
                "slippage_1_5x": {
                    "signals": agg_oos_15x["signals"],
                    "win_rate": round(agg_oos_15x["wins"] / agg_oos_15x["signals"], 4)
                    if agg_oos_15x["signals"] > 0
                    else 0.0,
                    "profit_factor": pf_15x,
                    "net_pnl_usdt": round(agg_oos_15x["net_pnl"], 2),
                },
                "slippage_2_0x": {
                    "signals": agg_oos_20x["signals"],
                    "win_rate": round(agg_oos_20x["wins"] / agg_oos_20x["signals"], 4)
                    if agg_oos_20x["signals"] > 0
                    else 0.0,
                    "profit_factor": pf_20x,
                    "net_pnl_usdt": round(agg_oos_20x["net_pnl"], 2),
                },
                "latency_3s": {
                    "signals": agg_oos_d3["signals"],
                    "invalidated": agg_oos_d3["invalidated"],
                    "win_rate": round(agg_oos_d3["wins"] / agg_oos_d3["signals"], 4) if agg_oos_d3["signals"] > 0 else 0.0,
                    "mode_a_signals": agg_oos_d3["mode_a_signals"],
                    "mode_a_win_rate": round(agg_oos_d3["mode_a_wins"] / agg_oos_d3["mode_a_signals"], 4) if agg_oos_d3["mode_a_signals"] > 0 else 0.0,
                    "mode_a_profit_factor": _pf(agg_oos_d3["mode_a_gw"], agg_oos_d3["mode_a_gl"]),
                    "mode_a_net_pnl_usdt": round(agg_oos_d3["mode_a_net_pnl"], 2),
                    "profit_factor": _pf(agg_oos_d3["gross_win"], agg_oos_d3["gross_loss"]),
                    "net_pnl_usdt": round(agg_oos_d3["net_pnl"], 2),
                },
                "latency_8s": {
                    "signals": agg_oos_d8["signals"],
                    "invalidated": agg_oos_d8["invalidated"],
                    "win_rate": round(agg_oos_d8["wins"] / agg_oos_d8["signals"], 4) if agg_oos_d8["signals"] > 0 else 0.0,
                    "mode_a_signals": agg_oos_d8["mode_a_signals"],
                    "mode_a_win_rate": round(agg_oos_d8["mode_a_wins"] / agg_oos_d8["mode_a_signals"], 4) if agg_oos_d8["mode_a_signals"] > 0 else 0.0,
                    "mode_a_profit_factor": _pf(agg_oos_d8["mode_a_gw"], agg_oos_d8["mode_a_gl"]),
                    "mode_a_net_pnl_usdt": round(agg_oos_d8["mode_a_net_pnl"], 2),
                    "profit_factor": _pf(agg_oos_d8["gross_win"], agg_oos_d8["gross_loss"]),
                    "net_pnl_usdt": round(agg_oos_d8["net_pnl"], 2),
                },
                "with_kill_switches": {
                    "signals": agg_oos_kill["signals"],
                    "risk_blocked": agg_oos_kill["blocked"],
                    "win_rate": round(agg_oos_kill["wins"] / agg_oos_kill["signals"], 4) if agg_oos_kill["signals"] > 0 else 0.0,
                    "profit_factor": _pf(agg_oos_kill["gross_win"], agg_oos_kill["gross_loss"]),
                    "net_pnl_usdt": round(agg_oos_kill["net_pnl"], 2),
                    "max_drawdown_pct": round(agg_oos_kill["max_dd"], 2),
                },
            },
            "folds": fold_results,
        }

        if save_artifacts:
            settings = get_settings()
            art_dir = artifacts_dir or settings.artifacts_dir
            art_dir.mkdir(parents=True, exist_ok=True)
            if last_model is not None:
                last_model.oos_brier = agg_oos_brier
                last_model.model_version = "walkforward-l2-platt-v2"
                last_model.save_weights(art_dir / "prob_model_weights.json")

            json_path = art_dir / "backtest_walkforward.json"
            json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            md_path = art_dir / "backtest_report.md"
            md_path.write_text(self._render_markdown(summary), encoding="utf-8")

        return summary

    @staticmethod
    def _render_markdown(summary: dict[str, Any]) -> str:
        oos = summary["oos_aggregate"]
        wk = oos.get("with_kill_switches", {})
        l3 = oos.get("latency_3s", {})
        l8 = oos.get("latency_8s", {})
        lines = [
            "# BTC 5m Sniper Pro — Purged Walk-Forward Backtest Report",
            "",
            f"- **Profile**: `{summary['profile']}`",
            f"- **Real Historical 1m Bars**: `{summary['data_bars_1m']}`",
            f"- **Causal Checkpoints Evaluated**: `{summary['total_checkpoints']}`",
            f"- **Walk-Forward Folds**: `{summary['n_folds']}` (Purge Gap: `{summary['purge_gap_sec']}s`)",
            "",
            "## Out-of-Sample (OOS) Aggregate Performance",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| OOS 5m Rounds | {oos['rounds']} ({oos['hours']} hrs) |",
            f"| Total Signals | {oos['signals']} ({oos['signals_per_hour']}/hr) |",
            f"| Combined Win Rate | {oos['win_rate'] * 100:.2f}% ({oos['wins']}W / {oos['losses']}L) |",
            f"| Mode A (Sniper) | {oos['mode_a_signals']} signals, WR {oos['mode_a_win_rate'] * 100:.2f}%, Unit Ret {oos.get('mode_a_unit_return', 0)*100:+.2f}%, PF {oos.get('mode_a_profit_factor', 0):.2f} |",
            f"| Mode B (Reversal) | {oos['mode_b_signals']} signals, WR {oos['mode_b_win_rate'] * 100:.2f}%, Unit Ret {oos.get('mode_b_unit_return', 0)*100:+.2f}%, Avg Mult {oos.get('mode_b_avg_multiplier', 0):.2f}x, PF {oos.get('mode_b_profit_factor', 0):.2f} ({oos.get('mode_b_positive_folds', 0)}/5 pos folds) |",
            f"| Aggregate Profit Factor | {oos['aggregate_profit_factor']:.2f} ({oos.get('positive_folds', 0)}/5 positive folds) |",
            f"| Avg Fold Profit Factor | {oos['avg_fold_profit_factor']:.2f} |",
            f"| Net PnL (1.0x Slippage, $100 start/fold) | ${oos['net_pnl_usdt_1x']:+.2f} (EV ${oos['expectancy_usdt_1x']:+.3f}/trade) |",
            f"| Net PnL (1.5x Slippage Stress) | ${oos['slippage_1_5x']['net_pnl_usdt']:+.2f} (PF {oos['slippage_1_5x']['profit_factor']:.2f}, {oos['slippage_1_5x']['signals']} trades) |",
            f"| Net PnL (2.0x Slippage Stress) | ${oos['slippage_2_0x']['net_pnl_usdt']:+.2f} (PF {oos['slippage_2_0x'].get('profit_factor', 0):.2f}, {oos['slippage_2_0x']['signals']} trades) |",
            f"| With Default Kill-Switches (0.15x Kelly / 3% Cap) | ${wk.get('net_pnl_usdt', 0):+.2f} (PF {wk.get('profit_factor', 0):.2f}, {wk.get('signals', 0)} trades, {wk.get('risk_blocked', 0)} blocked, MaxDD {wk.get('max_drawdown_pct', 0):.2f}%) |",
            f"| Execution Delay Stress (3s) | ${l3.get('net_pnl_usdt', 0):+.2f} (PF {l3.get('profit_factor', 0):.2f}, {l3.get('signals', 0)} filled / {l3.get('invalidated', 0)} >P_max; Mode A WR {l3.get('mode_a_win_rate', 0)*100:.1f}%, PF {l3.get('mode_a_profit_factor', 0):.2f}, ${l3.get('mode_a_net_pnl_usdt', 0):+.2f}) |",
            f"| Execution Delay Stress (8s) | ${l8.get('net_pnl_usdt', 0):+.2f} (PF {l8.get('profit_factor', 0):.2f}, {l8.get('signals', 0)} filled / {l8.get('invalidated', 0)} >P_max; Mode A WR {l8.get('mode_a_win_rate', 0)*100:.1f}%, PF {l8.get('mode_a_profit_factor', 0):.2f}, ${l8.get('mode_a_net_pnl_usdt', 0):+.2f}) |",
            f"| Max Drawdown | {oos['max_drawdown_pct']:.2f}% |",
            f"| OOS Brier Score | {oos['brier']:.5f} (IS: {summary['is_aggregate']['brier']:.5f}) |",
            f"| OOS ECE (10-bin) | {oos['ece']:.5f} (IS: {summary['is_aggregate']['ece']:.5f}) |",
            "",
            "## Per-Fold IS vs OOS Comparison",
            "",
            "| Fold | IS Rounds | OOS Rounds | Purge (s) | IS WR | OOS WR | OOS Sig/hr | OOS PF | OOS PnL (1x) | OOS PnL (1.5x) | OOS Kill PnL | OOS Brier |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for f in summary["folds"]:
            is_d = f["is"]
            o_d = f["oos_1x"]
            lines.append(
                f"| {f['fold']} | {f['is_rounds']} | {f['oos_rounds']} | {f['purge_gap_sec']} | "
                f"{is_d['win_rate']*100:.1f}% | {o_d['win_rate']*100:.1f}% | {o_d['signals_per_hour']:.2f} | "
                f"{o_d['profit_factor']:.2f} | ${o_d['net_pnl_usdt']:+.2f} | ${f['oos_1_5x_net_pnl']:+.2f} | "
                f"${f.get('oos_with_kill_net_pnl', o_d['net_pnl_usdt']):+.2f} | {o_d['brier']:.5f} |"
            )
        lines.append("")
        return "\n".join(lines)
