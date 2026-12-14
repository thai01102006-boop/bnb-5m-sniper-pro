from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import FeedConfig, Settings
from app.engine.live_runner import LiveRunner
from app.engine.round_sync import RoundSynchronizer
from app.feeds.binance_ws import BinanceFeed
from app.main import create_app
from app.models import BinanceSnapshot, FeatureVector, KlineBar, PolymarketSnapshot
from app.quant.features import FeatureExtractor
from app.quant.signals import evaluate_early_4m30_execution_guards
from app.storage.db import DatabaseRepository


def _make_bnb_klines(n: int = 280, start_ms: int = 1_700_000_100_000, drift: float = 0.03) -> list[KlineBar]:
    bars: list[KlineBar] = []
    px = 446.50
    for i in range(n):
        t0 = start_ms + i * 60_000
        o = px
        c = round(px + drift + (0.01 if i % 2 == 0 else -0.005), 4)
        bars.append(
            KlineBar(
                open_time_ms=t0,
                close_time_ms=t0 + 59_999,
                open=o,
                high=round(max(o, c) + 0.08, 4),
                low=round(min(o, c) - 0.08, 4),
                close=c,
                volume=120.0 + (i % 5) * 10.0,
                taker_buy_base_vol=72.0,
                is_closed=True,
            )
        )
        px = c
    return bars


class _StubPolyFeed:
    def __init__(self, snap: PolymarketSnapshot) -> None:
        self._snap = snap

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(
        self,
        epoch: int,
        now_ms: int | None = None,
        synthetic_fair_up: float | None = None,
    ) -> PolymarketSnapshot:
        return self._snap.model_copy(update={"epoch": epoch, "slug": f"bnb-updown-5m-{epoch}"})


def test_bnb_settings_and_ws_cent_precision() -> None:
    cfg = Settings()
    assert cfg.app_name == "BNB 5m Sniper Pro"
    assert cfg.port == 8001
    assert cfg.db_path.name == "bnb_sniper.db"
    assert cfg.settlement_venue == "BINANCE_SPOT"
    assert cfg.trading_agents.ticker == "BNB-USD"
    assert cfg.holdout_guard.mode_a_enabled is False

    feed = BinanceFeed(FeedConfig())
    ep = 1_700_000_100
    k5_msg = json.dumps(
        {
            "stream": "bnbusdt@kline_5m",
            "data": {
                "e": "kline",
                "k": {
                    "t": ep * 1000,
                    "T": (ep + 300) * 1000 - 1,
                    "i": "5m",
                    "o": "446.72",
                    "h": "446.80",
                    "l": "446.70",
                    "c": "446.74",
                    "v": "320.5",
                    "V": "190.0",
                    "x": False,
                },
            },
        }
    )
    feed._handle_spot_message(k5_msg)
    assert feed._klines_5m[-1].open == pytest.approx(446.72)

    agg_msg = json.dumps(
        {
            "stream": "bnbusdt@aggTrade",
            "data": {"e": "aggTrade", "p": "446.75", "q": "1.5", "T": ep * 1000 + 2500, "m": False},
        }
    )
    feed._handle_spot_message(agg_msg)
    snap = feed.get_snapshot(now_ms=ep * 1000 + 2600)
    assert snap.spot_price == pytest.approx(446.75)

    rs = RoundSynchronizer(settlement_venue="BINANCE_SPOT")
    rs._rounds[ep] = rs._get_or_init_round(ep).model_copy(
        update={"binance_open_strike": 446.72, "active_strike": 446.72, "strike_source": "BINANCE_OPEN"}
    )
    nudged = asyncio.run(rs.nudge_manual_strike(ep, 0.01, now_ms=ep * 1000 + 3000))
    assert nudged.active_strike == pytest.approx(446.73)


def test_bnb_scaled_execution_guards_and_api_ui(tmp_path: Path) -> None:
    epoch = 1_764_600_000
    now_ms = (epoch + 150) * 1000
    bars = _make_bnb_klines(280, start_ms=(epoch - 275 * 60) * 1000, drift=0.02)
    b_open_5m = bars[-3].open

    # Build a first 1m bar with buy_ratio = 45% (< 49% trap threshold)
    bars_trap = list(bars[:-2]) + [
        KlineBar(
            open_time_ms=epoch * 1000,
            close_time_ms=epoch * 1000 + 59_999,
            open=b_open_5m,
            high=446.88,
            low=446.78,
            close=446.85,
            volume=100.0,
            taker_buy_base_vol=45.0,
            is_closed=True,
        ),
        bars[-1],
    ]
    snap_trap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=446.85,
        futures_mark=446.70,  # -0.15 USD on BNB <= -0.12 threshold
        binance_index=446.84,
        klines_1m=bars_trap,
        last_update_ms=now_ms,
    )
    fv = FeatureExtractor().compute(binance=snap_trap, strike=b_open_5m, now_sec=now_ms / 1000.0)
    guards = evaluate_early_4m30_execution_guards(
        epoch=epoch, direction="UP", p_up_eff=0.72, fv=fv, poly=None, binance=snap_trap
    )
    assert guards["fut_minus_spot_usd"] == pytest.approx(-0.15)
    assert guards["fut_taker_trap_veto"] is True

    # Test API + HTML UI
    snap_live = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 0.04,
        binance_index=bars[-1].close - 0.02,
        klines_1m=bars,
        last_update_ms=now_ms,
    )
    p_snap = PolymarketSnapshot(epoch=epoch, slug=f"bnb-updown-5m-{epoch}", status="UNAVAILABLE")

    class _MockBFeed:
        def get_snapshot(self, now_ms: int | None = None) -> BinanceSnapshot:
            return snap_live

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    cfg = Settings(db_path=tmp_path / "bnb_api.db")
    db = DatabaseRepository(cfg.db_path)
    runner = LiveRunner(
        settings=cfg,
        binance_feed=_MockBFeed(),
        poly_feed=_StubPolyFeed(p_snap),
        db=db,
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    app = create_app(runner=runner, settings=cfg, enable_live_feeds=False)
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["app_name"] == "BNB 5m Sniper Pro"
        assert h["settlement_venue"] == "BINANCE_SPOT"

        st = client.get("/api/state").json()
        assert st["settlement_venue"] == "BINANCE_SPOT"
        assert 400.0 <= st["market"]["spot_price"] <= 600.0

        nudge = client.post("/api/strike/nudge", json={"delta": 0.01, "epoch": epoch})
        assert nudge.status_code == 200
        assert nudge.json()["strike_state"]["strike_source"] == "MANUAL"

        html = client.get("/").text
        assert "BNB 5m Sniper Pro" in html
        assert "BNBUSDT" in html
        assert 'data-step="-0.01"' in html
        assert 'data-step="0.01"' in html

        # Backup endpoint returns valid gzipped SQLite snapshot
        bk = client.get("/api/backup/db.gz")
        assert bk.status_code == 200
        assert bk.headers["content-type"] == "application/gzip"

        import gzip
        import sqlite3
        from scripts.merge_state_backup import merge_sqlite_gz

        # Seed existing snapshot with 1 settled round, merge with an empty snapshot -> must preserve existing row
        existing_db = tmp_path / "existing.db"
        conn = sqlite3.connect(str(existing_db))
        conn.executescript(Path("app/storage/db.py").read_text(encoding="utf-8").split('_SCHEMA_SQL = """')[1].split('"""')[0])
        conn.execute(
            "INSERT INTO round_predictions (epoch, round_start_ms, round_end_ms, outcome, correct_240, had_signal) VALUES (?, ?, ?, ?, ?, ?)",
            (1764599700, 1764599700000, 1764600000000, "UP", 1, 0),
        )
        conn.commit()
        conn.close()
        existing_gz = tmp_path / "existing.db.gz"
        existing_gz.write_bytes(gzip.compress(existing_db.read_bytes()))
        incoming_gz = tmp_path / "incoming.db.gz"
        incoming_gz.write_bytes(bk.content)
        merged_gz = tmp_path / "merged.db.gz"

        res = merge_sqlite_gz(existing_gz, incoming_gz, merged_gz)
        assert res["merged_rounds"] >= 1
        m_db = tmp_path / "verify_merged.db"
        m_db.write_bytes(gzip.decompress(merged_gz.read_bytes()))
        mc = sqlite3.connect(str(m_db))
        ep_rows = [r[0] for r in mc.execute("SELECT epoch FROM round_predictions").fetchall()]
        mc.close()
        assert 1764599700 in ep_rows


def test_cloud_seed_restore_without_postgres(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from app.storage.cloud_sync import is_cloud_sync_enabled, restore_from_postgres_or_seed

    assert is_cloud_sync_enabled() is False
    seed_gz = Path(__file__).resolve().parent.parent / "deploy" / "seed" / "bnb_sniper.db.gz"
    target_db = tmp_path / "restored.db"
    res = restore_from_postgres_or_seed(target_db, seed_gz_path=seed_gz)
    assert res["restored"] is True
    assert res["source"] == "seed"
    assert res["rounds"] >= 30
    assert target_db.exists()
