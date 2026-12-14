from __future__ import annotations

import math
import random

from app.backtest.walk_forward import WalkForwardBacktester
from app.config import get_settings
from app.models import KlineBar


def _generate_realistic_1m_bars(n_bars: int = 3600, seed: int = 42) -> list[KlineBar]:
    """Generate deterministic multi-day 1m bar series for fast unit-testing of CV splitting & purge."""
    rng = random.Random(seed)
    start_ms = 1764000000 * 1000
    px = 60000.0
    bars: list[KlineBar] = []
    momentum = 0.0
    for i in range(n_bars):
        momentum = 0.7 * momentum + rng.gauss(0.0, 0.00035)
        ret = momentum + rng.gauss(0.0, 0.0006)
        o = px
        c = o * math.exp(ret)
        wick = abs(rng.gauss(0.0, 0.0004)) * o
        h = max(o, c) + wick
        l = min(o, c) - wick
        vol = 80.0 + abs(ret) * 40000.0 + rng.uniform(0.0, 40.0)
        buy_ratio = max(0.15, min(0.85, 0.5 + ret * 180.0))
        open_ms = start_ms + i * 60_000
        bars.append(
            KlineBar(
                open_time_ms=open_ms,
                open=round(o, 2),
                high=round(h, 2),
                low=round(l, 2),
                close=round(c, 2),
                volume=round(vol, 4),
                close_time_ms=open_ms + 59_999,
                taker_buy_base_vol=round(vol * buy_ratio, 4),
                is_closed=True,
            )
        )
        px = c
    return bars


def test_purged_walk_forward_cv_integrity() -> None:
    bars_1m = _generate_realistic_1m_bars(n_bars=3600, seed=42)
    wf = WalkForwardBacktester(n_folds=4, purge_gap_sec=3600)
    summary = wf.run(bars_1m, profile_name="STANDARD", save_artifacts=False)

    assert summary["n_folds"] == 4
    for fold in summary["folds"]:
        # Verify strict purge gap >= 3600s between IS and OOS
        assert fold["purge_gap_sec"] >= 3600
        assert fold["is_rounds"] > 0
        assert fold["oos_rounds"] > 0
        assert 0.0 <= fold["oos_1x"]["brier"] <= 0.5
        assert 0.0 <= fold["oos_1x"]["ece"] <= 1.0

    oos = summary["oos_aggregate"]
    assert math.isfinite(oos["brier"])
    assert math.isfinite(oos["ece"])
    assert math.isfinite(oos["net_pnl_usdt_1x"])
    assert "aggregate_profit_factor" in oos
    assert "avg_fold_profit_factor" in oos
    assert "with_kill_switches" in oos
    assert "latency_3s" in oos
    assert "latency_8s" in oos


def test_get_settings_env_overrides(monkeypatch, tmp_path) -> None:
    custom_db = tmp_path / "nested" / "custom_sniper.db"
    monkeypatch.setenv("SNIPER_DB_PATH", str(custom_db))
    monkeypatch.setenv("SNIPER_PORT", "8775")
    s = get_settings()
    assert s.db_path == custom_db
    assert s.db_path.parent.exists()
    assert s.port == 8775
