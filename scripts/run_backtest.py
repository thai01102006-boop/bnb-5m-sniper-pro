from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backtest.data_loader import (
    load_klines_csv,
    load_multifeed_csv,
    load_or_fetch_binance_1m,
    resample_klines,
)
from app.backtest.simulator import build_round_checkpoints, simulate_checkpoints
from app.backtest.walk_forward import WalkForwardBacktester, compute_brier_and_ece
from app.config import get_settings
from app.quant.probability import ProbabilityModel, feature_row

TRAIN_EVAL_START = 1791417600  # 2026-10-08T00:00:00Z
VAL_EVAL_START = 1794808800    # 2026-11-16T06:00:00Z


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_train_val_calibration_and_freeze(
    folds: int = 5,
    profile: str = "ULTRA_STRICT",
) -> None:
    settings = get_settings()
    splits_dir = settings.data_dir / "splits"
    train_csv = splits_dir / "train_1m.csv"
    val_csv = splits_dir / "val_1m.csv"
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError(
            f"Missing split files ({train_csv}, {val_csv}). Run scripts/acquire_dataset.py first."
        )

    print("[1/4] Loading Train & Val multi-feed splits ONLY (Holdout untouched)...")
    train_bars, train_fut, train_idx = load_multifeed_csv(train_csv)
    val_bars, val_fut, val_idx = load_multifeed_csv(val_csv)

    train_cps_all = build_round_checkpoints(
        train_bars,
        resample_klines(train_bars, 5),
        resample_klines(train_bars, 15),
        fut_bars_1m=train_fut or None,
        index_bars_1m=train_idx or None,
    )
    train_cps = [cp for cp in train_cps_all if cp.epoch >= TRAIN_EVAL_START]

    val_cps_all = build_round_checkpoints(
        val_bars,
        resample_klines(val_bars, 5),
        resample_klines(val_bars, 15),
        fut_bars_1m=val_fut or None,
        index_bars_1m=val_idx or None,
    )
    val_cps = [cp for cp in val_cps_all if cp.epoch >= VAL_EVAL_START]
    print(f"      Train checkpoints: {len(train_cps)} | Val checkpoints: {len(val_cps)}")

    print("[2/4] Fitting Bayes-MMSE Multi-Feed Student-t5 ProbabilityModel strictly on Train...")
    model = ProbabilityModel()
    model.fit_multifeed(
        spot_bars=train_bars,
        fut_bars=train_fut,
        index_bars=train_idx,
        train_checkpoints=train_cps,
        eval_start_epoch=TRAIN_EVAL_START,
        model_version="bayes-multifeed-t5-v4",
    )

    # Evaluate per-checkpoint accuracy & Brier vs z_dist>=0 baseline on Val
    for m in (1, 2, 3, 4):
        sub = [cp for cp in val_cps if cp.checkpoint_m == m]
        preds_ai = [model.predict(cp.features) for cp in sub]
        acc_chart = sum(1 for cp in sub if (1 if cp.features.z_dist >= 0 else 0) == cp.y_up) / max(len(sub), 1)
        acc_ai = sum(1 for cp, p in zip(sub, preds_ai) if (1 if p.p_cal_up >= 0.5 else 0) == cp.y_up) / max(len(sub), 1)
        b_chart, _ = compute_brier_and_ece([p.p_phys_up for p in preds_ai], [cp.y_up for cp in sub])
        b_ai, _ = compute_brier_and_ece([p.p_cal_up for p in preds_ai], [cp.y_up for cp in sub])
        print(f"      Val m={m} (tau={5-m}m): Chart={acc_chart*100:.2f}% (Brier {b_chart:.5f}) -> AI={acc_ai*100:.2f}% (Brier {b_ai:.5f})")

    # Evaluate on Val split
    val_sim_1x = simulate_checkpoints(val_cps, model, profile_name=profile, slippage_mult=1.0)
    val_sim_d3 = simulate_checkpoints(val_cps, model, profile_name=profile, slippage_mult=1.0, latency_sec=3.0)
    val_sim_d8 = simulate_checkpoints(val_cps, model, profile_name=profile, slippage_mult=1.0, latency_sec=8.0)
    val_brier, val_ece = compute_brier_and_ece(val_sim_1x["preds_up"], val_sim_1x["trues_up"])
    model.oos_brier = val_brier
    weights_path = settings.artifacts_dir / "prob_model_weights.json"
    model.save_weights(weights_path)
    print(f"      Saved weights to {weights_path} (Val Brier={val_brier:.6f}, ECE={val_ece:.6f})")

    print(f"[3/4] Running {folds}-fold Purged Walk-Forward CV on Train+Val ({profile})...")
    combined_cps = train_cps + val_cps
    wf = WalkForwardBacktester(n_folds=folds, purge_gap_sec=3600)
    summary = wf.run(
        train_bars + val_bars,
        profile_name=profile,
        save_artifacts=False,
        checkpoints=combined_cps,
    )
    summary["split_mode"] = "train_val_only"
    summary["train_checkpoints"] = len(train_cps)
    summary["val_checkpoints"] = len(val_cps)
    summary["val_frozen_eval"] = {
        "rounds": val_sim_1x["total_rounds"],
        "signals": val_sim_1x["signals"],
        "wins": val_sim_1x["wins"],
        "losses": val_sim_1x["losses"],
        "win_rate": val_sim_1x["win_rate"],
        "mode_a_signals": val_sim_1x["mode_a_signals"],
        "mode_a_wins": val_sim_1x["mode_a_wins"],
        "mode_a_win_rate": val_sim_1x["mode_a_win_rate"],
        "mode_a_net_pnl": val_sim_1x["mode_a_net_pnl"],
        "mode_b_signals": val_sim_1x["mode_b_signals"],
        "mode_b_wins": val_sim_1x["mode_b_wins"],
        "mode_b_win_rate": val_sim_1x["mode_b_win_rate"],
        "mode_b_net_pnl": val_sim_1x["mode_b_net_pnl"],
        "profit_factor": val_sim_1x["profit_factor"],
        "net_pnl_usdt": val_sim_1x["net_pnl_usdt"],
        "latency_3s_net_pnl": val_sim_d3["net_pnl_usdt"],
        "latency_8s_net_pnl": val_sim_d8["net_pnl_usdt"],
        "brier": val_brier,
        "ece": val_ece,
    }

    bt_json = settings.artifacts_dir / "backtest_walkforward.json"
    bt_md = settings.artifacts_dir / "backtest_report.md"
    bt_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    bt_md.write_text(wf._render_markdown(summary), encoding="utf-8")

    # Also compute STANDARD summary on Val for completeness
    val_std = simulate_checkpoints(val_cps, model, profile_name="STANDARD", slippage_mult=1.0)

    print("[4/4] Writing artifacts/strategy_freeze.json...")
    freeze_files = {
        "app/config.py": ROOT / "app" / "config.py",
        "app/quant/probability.py": ROOT / "app" / "quant" / "probability.py",
        "app/quant/signals.py": ROOT / "app" / "quant" / "signals.py",
        "app/quant/features.py": ROOT / "app" / "quant" / "features.py",
        "artifacts/prob_model_weights.json": weights_path,
    }
    freeze_payload = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calibration_scope": "train_1m.csv + val_1m.csv ONLY (holdout_sealed untouched)",
        "model_version": model.model_version,
        "files_sha256": {rel: _sha256_file(p) for rel, p in freeze_files.items()},
        "train_val_summary": {
            "train_checkpoints": len(train_cps),
            "val_checkpoints": len(val_cps),
            "val_ultra_strict": summary["val_frozen_eval"],
            "val_standard": {
                "rounds": val_std["total_rounds"],
                "signals": val_std["signals"],
                "win_rate": val_std["win_rate"],
                "mode_a_signals": val_std["mode_a_signals"],
                "mode_a_win_rate": val_std["mode_a_win_rate"],
                "mode_b_signals": val_std["mode_b_signals"],
                "mode_b_win_rate": val_std["mode_b_win_rate"],
                "profit_factor": val_std["profit_factor"],
                "net_pnl_usdt": val_std["net_pnl_usdt"],
            },
            "walkforward_oos_aggregate": summary["oos_aggregate"],
        },
    }
    freeze_path = settings.artifacts_dir / "strategy_freeze.json"
    freeze_path.write_text(json.dumps(freeze_payload, indent=2), encoding="utf-8")
    print(f"      Strategy frozen -> {freeze_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Purged Walk-Forward Backtest on real Binance BTCUSDT data.")
    parser.add_argument(
        "--split-mode",
        choices=["train_val", "days"],
        default="train_val",
        help="train_val uses data/splits/{train,val}_1m.csv; days uses legacy btcusdt_1m_{days}d.csv.",
    )
    parser.add_argument("--days", type=int, default=30, help="Number of historical days for --split-mode days.")
    parser.add_argument("--folds", type=int, default=5, help="Number of walk-forward folds.")
    parser.add_argument(
        "--profile",
        choices=["ULTRA_STRICT", "STANDARD"],
        default="ULTRA_STRICT",
        help="Signal profile to evaluate.",
    )
    parser.add_argument("--refresh", action="store_true", help="Force re-download from Binance REST.")
    args = parser.parse_args()

    if args.split_mode == "train_val":
        run_train_val_calibration_and_freeze(folds=args.folds, profile=args.profile)
        return

    settings = get_settings()
    print(f"[1/3] Loading/fetching {args.days} days of real Binance BTCUSDT 1m klines...")
    bars_1m = load_or_fetch_binance_1m(
        settings.data_dir, days=args.days, force_refresh=args.refresh
    )
    print(f"      Loaded {len(bars_1m)} real 1m bars.")

    print(f"[2/3] Running {args.folds}-fold Purged Walk-Forward CV ({args.profile})...")
    bars_5m = resample_klines(bars_1m, 5)
    bars_15m = resample_klines(bars_1m, 15)
    checkpoints = build_round_checkpoints(bars_1m, bars_5m, bars_15m)
    wf = WalkForwardBacktester(n_folds=args.folds, purge_gap_sec=3600)
    summary = wf.run(bars_1m, profile_name=args.profile, save_artifacts=True, checkpoints=checkpoints)

    oos = summary["oos_aggregate"]
    print("[3/3] Walk-Forward Backtest Complete!")
    print(f"      OOS Rounds: {oos['rounds']} ({oos['hours']} hrs) | Signals: {oos['signals']}")
    print(f"      OOS Net PnL: ${oos['net_pnl_usdt_1x']:+.2f} | Brier: {oos['brier']:.5f}")


if __name__ == "__main__":
    main()
