from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient

from app.config import HoldoutGuardConfig, Settings
from app.engine.live_runner import LiveRunner
from app.main import create_app
from app.models import BinanceSnapshot, KlineBar, PolymarketSnapshot
from app.storage.db import DatabaseRepository


class MockBinanceFeed:
    def __init__(self, snapshot: BinanceSnapshot) -> None:
        self.snapshot = snapshot

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(self, now_ms: Optional[int] = None) -> BinanceSnapshot:
        return self.snapshot


class MockPolyFeed:
    def __init__(self, snapshot: PolymarketSnapshot) -> None:
        self.snapshot = snapshot

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(
        self,
        epoch: int,
        now_ms: Optional[int] = None,
        synthetic_fair_up: Optional[float] = None,
    ) -> PolymarketSnapshot:
        return self.snapshot.model_copy(
            update={
                "epoch": epoch,
                "slug": f"btc-updown-5m-{epoch}",
                "synthetic_fair_up": synthetic_fair_up,
                "synthetic_fair_down": (
                    round(1.0 - synthetic_fair_up, 4)
                    if synthetic_fair_up is not None
                    else None
                ),
            }
        )


def _build_bullish_snapshot(epoch: int, now_ms: int, spot_price: float = 61020.0) -> BinanceSnapshot:
    start_ms = epoch * 1000
    bars_1m: list[KlineBar] = []
    # 60+ 1m bars with realistic >= 6 bps volatility ramping upward so EMA5 > EMA13 on 1m, 5m, 15m
    px = 60120.0
    t0 = start_ms - 59 * 60_000
    for i in range(62):
        t_open = t0 + i * 60_000
        if t_open >= now_ms:
            break
        is_closed = (t_open + 59_999) <= now_ms
        if t_open < start_ms:
            step = 55.0 if i % 2 == 0 else -30.0
            o = px
            c = o + step
            px = c
            high = max(o, c) + 8.0
            low = min(o, c) - 8.0
            vol = 45.0
            t_buy = 24.0
        elif t_open == start_ms:
            o = 60900.0
            c = 60925.0 if spot_price >= 60950.0 else 60904.0
            px = c
            high = c + 6.0
            low = o - 5.0
            vol = 50.0
            t_buy = 32.0
        elif is_closed:
            o = px
            c = (o + 30.0) if spot_price >= 60950.0 else spot_price
            px = c
            high = max(o, c) + 6.0
            low = min(o, c) - 5.0
            vol = 55.0
            t_buy = 36.0
        else:
            o = px
            c = spot_price
            high = max(o, c) + 6.0
            low = min(o, c) - 4.0
            vol = 180.0
            t_buy = 145.0
        bars_1m.append(
            KlineBar(
                open_time_ms=t_open,
                open=o,
                high=high,
                low=low,
                close=c,
                volume=vol,
                close_time_ms=t_open + 59_999,
                taker_buy_base_vol=t_buy,
                is_closed=is_closed,
            )
        )

    bars_5m: list[KlineBar] = []
    t5_0 = start_ms - 25 * 300_000
    for j in range(25):
        t_open = t5_0 + j * 300_000
        o = 60200.0 + j * 25.0
        c = o + 22.0
        bars_5m.append(
            KlineBar(
                open_time_ms=t_open,
                open=o,
                high=c + 5.0,
                low=o - 5.0,
                close=c,
                volume=220.0,
                close_time_ms=t_open + 299_999,
                taker_buy_base_vol=130.0,
                is_closed=True,
            )
        )

    bars_15m: list[KlineBar] = []
    t15_0 = ((epoch // 900) * 900 - 25 * 900) * 1000
    for k in range(25):
        t_open = t15_0 + k * 900_000
        o = 59700.0 + k * 45.0
        c = o + 40.0
        bars_15m.append(
            KlineBar(
                open_time_ms=t_open,
                open=o,
                high=c + 10.0,
                low=o - 10.0,
                close=c,
                volume=600.0,
                close_time_ms=t_open + 899_999,
                taker_buy_base_vol=360.0,
                is_closed=True,
            )
        )

    return BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=spot_price,
        futures_mark=spot_price + 8.0,
        binance_index=spot_price,
        funding_rate=0.0001,
        basis_bps=1.31,
        lead_lag_10s=0.0003,
        cvd_15s=40.0,
        cvd_60s=95.0,
        spot_obi5=0.45,
        fut_obi5=0.55,
        klines_1m=bars_1m,
        klines_5m=bars_5m,
        klines_15m=bars_15m,
        feed_age_ms=80,
        spot_connected=True,
        futures_connected=True,
    )


def _make_test_app(
    tmp_path: Path,
    spot_price: float = 60902.0,
    poly_ask: float = 0.62,
    holdout_guard: Optional[HoldoutGuardConfig] = None,
):
    epoch = 1764600000
    now_ms = (epoch + 150) * 1000  # tau = 150s
    b_snap = _build_bullish_snapshot(epoch, now_ms, spot_price=spot_price)
    p_snap = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=60904.50,
        up_token_id="tok-up",
        down_token_id="tok-down",
        up_best_bid=round(poly_ask - 0.02, 2),
        up_best_ask=poly_ask,
        down_best_bid=round(1.0 - poly_ask - 0.02, 2),
        down_best_ask=round(1.0 - poly_ask, 2),
        up_mid=round(poly_ask - 0.01, 2),
        down_mid=round(1.0 - poly_ask - 0.01, 2),
        feed_age_ms=120,
        status="ACTIVE",
    )

    cfg = (
        Settings(db_path=tmp_path / "api_test.db", holdout_guard=holdout_guard)
        if holdout_guard is not None
        else Settings(db_path=tmp_path / "api_test.db")
    )
    db = DatabaseRepository(cfg.db_path)
    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_snap),
        poly_feed=MockPolyFeed(p_snap),
        db=db,
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    return create_app(runner=runner, settings=cfg, enable_live_feeds=False), runner, epoch


def test_rest_endpoints_and_ui(tmp_path: Path) -> None:
    app, _runner, _epoch = _make_test_app(tmp_path)
    with TestClient(app) as client:
        # 1. HTML UI (M4 version bump & preserved 4-block layout + new @5:00 & TradingAgents panels)
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "BTC 5m Sniper Pro" in r_idx.text
        assert "Mức giá cần vượt qua" in r_idx.text
        assert "/api/qr.svg" in r_idx.text
        # ui-audio bumps static cache-busters to ?v=20261207f (accept previous e during staged rollout)
        assert any(f"styles.css?v={v}" in r_idx.text for v in ("20261207f", "20261207e"))
        assert any(f"app.js?v={v}" in r_idx.text for v in ("20261207f", "20261207e"))
        for required_id in (
            'id="section-topbar"',
            'id="section-hero"',
            'id="section-results"',
            'id="section-decision"',
            'id="section-forward"',
            'id="holdout-guard-banner"',
            'id="strip-12"',
            'id="btn-toggle-today-rounds"',
            'id="today-rounds-drawer"',
            'id="cap-500"',
            'id="ai-insight-bar"',
            'id="ai-intervention-badge"',
            'id="ai-ta-rating-chip"',
            'id="post-round-card"',
            'id="ct-state-strip"',
            'id="pattern-scan-grid"',
            'id="trading-agents-panel"',
            'id="btn-ta-evaluate"',
        ):
            assert required_id in r_idx.text

        assert client.get("/static/styles.css").status_code == 200
        r_js = client.get("/static/app.js")
        assert r_js.status_code == 200
        assert "speechSynthesis" in r_js.text
        assert "renderPostRoundAndPatterns" in r_js.text
        assert "renderTradingAgents" in r_js.text
        assert "/api/trading-agents/evaluate" in r_js.text

        # 2. Health
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["binance_connected"] is True
        assert h["polymarket_status"] == "ACTIVE"
        assert h["db_ok"] is True

        # 3. Initial state
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        st = r_state.json()
        assert st["profile"] == "ULTRA_STRICT"
        assert st["strike_state"]["binance_open_strike"] == 60900.0
        assert st["strike_state"]["polymarket_strike"] == 60904.5
        assert len(st["mode_a_status"]["gate_checks"]) >= 7
        assert len(st["mode_b_status"]["gate_checks"]) >= 6
        assert len(st["mode_c_status"]["gate_checks"]) >= 9
        assert "forward_summary" in st
        assert "holdout_guard" in st
        assert st["holdout_guard"]["mode_a_enabled"] is False
        assert st["holdout_guard"]["mode_b_enabled"] is False
        assert st["holdout_guard"]["mode_c_enabled"] is False
        assert st["holdout_guard"]["evaluated_at"] == "2026-12-06T18:40:00Z"
        assert len(st["holdout_guard"]["warnings"]) >= 3
        assert st["holdout_guard"]["summary"]["mode_a"]["verdict"] == "DISABLE_BY_DEFAULT"
        assert st["holdout_guard"]["summary"]["mode_b"]["verdict"] == "DISABLE_BY_DEFAULT"
        assert st["holdout_guard"]["summary"]["mode_c"]["verdict"] == "DISABLE_BY_DEFAULT"
        assert st["mode_a_status"]["disabled_by_holdout"] is True
        assert st["mode_b_status"]["disabled_by_holdout"] is True
        assert st["mode_c_status"]["disabled_by_holdout"] is True
        assert st["decision"]["action"] == "WAIT"

        # 4. Backtest artifact endpoint
        r_bt = client.get("/api/backtest")
        assert r_bt.status_code == 200
        bt = r_bt.json()
        assert "oos_aggregate" in bt
        assert bt["oos_aggregate"]["mode_a_win_rate"] >= 0.70
        assert bt["oos_aggregate"]["aggregate_profit_factor"] >= 1.2

        # 5. QR SVG endpoint
        r_qr = client.get("/api/qr.svg")
        assert r_qr.status_code == 200
        assert "image/svg+xml" in r_qr.headers["content-type"]
        assert "<svg" in r_qr.text
        assert "<path" in r_qr.text


def test_strike_override_recompute_and_clear(tmp_path: Path) -> None:
    app, runner, epoch = _make_test_app(tmp_path, spot_price=60905.0, poly_ask=0.60)
    with TestClient(app) as client:
        # Invalid strike returns 422
        r_bad = client.post("/api/strike/override", json={"price": -5.0})
        assert r_bad.status_code == 422

        before = client.get("/api/state").json()
        z_before = before["features"]["z_dist"]
        p_before = before["probs"]["p_cal_up"]

        # Lower strike significantly -> z_dist and p_cal_up must increase immediately
        r_ov = client.post("/api/strike/override", json={"price": 60820.0, "epoch": epoch})
        assert r_ov.status_code == 200
        after = r_ov.json()
        assert after["strike_state"]["active_strike"] == 60820.0
        assert after["strike_state"]["strike_source"] == "MANUAL"
        assert after["features"]["z_dist"] > z_before
        assert after["probs"]["p_cal_up"] > p_before
        assert after["mode_a_status"]["max_share_price"] is not None

        # Atomic nudge endpoint (+10 then -5 -> 60825.0)
        r_n1 = client.post("/api/strike/nudge", json={"delta": 10.0, "epoch": epoch})
        assert r_n1.status_code == 200
        assert r_n1.json()["strike_state"]["active_strike"] == 60830.0
        r_n2 = client.post("/api/strike/nudge", json={"delta": -5.0, "epoch": epoch})
        assert r_n2.status_code == 200
        assert r_n2.json()["strike_state"]["active_strike"] == 60825.0

        # Clear manual strike -> must revert to BINANCE_OPEN and stay reverted after recompute
        r_clr = client.post("/api/strike/override", json={"clear": True, "epoch": epoch})
        assert r_clr.status_code == 200
        cleared = r_clr.json()
        assert cleared["strike_state"]["strike_source"] == "BINANCE_OPEN"
        assert cleared["strike_state"]["active_strike"] == 60900.0
        assert runner.round_sync.get_state(epoch).manual_strike is None


def test_settings_kill_switch_and_no_duplicate_alerts(tmp_path: Path) -> None:
    # Default R4 Holdout Guard blocks Mode A & Mode B until explicitly overridden via /api/settings
    app, runner, epoch = _make_test_app(tmp_path, spot_price=61020.0, poly_ask=0.60)
    with TestClient(app) as client:
        st_default = client.get("/api/state").json()
        assert st_default["decision"]["action"] == "WAIT"
        assert st_default["mode_a_status"]["disabled_by_holdout"] is True
        assert st_default["mode_b_status"]["disabled_by_holdout"] is True
        hist0 = client.get("/api/history").json()
        assert hist0["session_stats"]["total_signals"] == 0

        # Explicit operator override enabling Mode A -> fires BUY_UP while retaining audit warnings
        r_enable_a = client.post("/api/settings", json={"mode_a_enabled": True})
        assert r_enable_a.status_code == 200
        en_json = r_enable_a.json()
        assert en_json["holdout_guard"]["mode_a_enabled"] is True
        assert en_json["holdout_guard"]["mode_b_enabled"] is False
        assert en_json["mode_a_status"]["disabled_by_holdout"] is False
        assert len(en_json["holdout_guard"]["warnings"]) >= 2
        assert any("AUDIT OVERRIDE" in w for w in en_json["holdout_guard"]["warnings"])

        hist1 = client.get("/api/history").json()
        assert hist1["session_stats"]["total_signals"] == 1
        assert len(hist1["recent_signals"]) == 1
        assert hist1["recent_signals"][0]["action"] == "BUY_UP"

        # Trigger another recompute via settings change -> must NOT record duplicate signal in same epoch
        r_set = client.post(
            "/api/settings",
            json={
                "profile": "STANDARD",
                "bankroll_usdt": 250.0,
                "slippage_buffer": 0.015,
                "mode_b_enabled": False,
            },
        )
        assert r_set.status_code == 200
        s_json = r_set.json()
        assert s_json["profile"] == "STANDARD"
        assert s_json["risk_state"]["bankroll_usdt"] == 250.0
        assert s_json["slippage_buffer"] == 0.015
        assert s_json["holdout_guard"]["mode_b_enabled"] is False
        assert s_json["mode_b_status"]["disabled_by_holdout"] is True
        assert s_json["alert_event"] is None

        hist2 = client.get("/api/history").json()
        assert hist2["session_stats"]["total_signals"] == 1

        # Simulate 3 consecutive losses -> kill-switch activates -> reset via /api/settings
        for _ in range(3):
            runner.risk_manager.record_trade_result("LOSS", -5.0)
        assert runner.risk_manager.state.kill_switch_active is True

        r_reset = client.post("/api/settings", json={"reset_kill_switch": True})
        assert r_reset.status_code == 200
        assert r_reset.json()["risk_state"]["kill_switch_active"] is False
        assert r_reset.json()["risk_state"]["consecutive_losses"] == 0


def test_websocket_live_stream_and_override_broadcast(tmp_path: Path) -> None:
    app, _runner, epoch = _make_test_app(tmp_path, spot_price=60905.0, poly_ask=0.60)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/live") as ws:
            initial = ws.receive_json()
            assert initial["epoch"] == epoch
            assert "mode_a_status" in initial
            assert "mode_b_status" in initial

            ws.send_text("ping")
            assert ws.receive_text() == "pong"

            # Trigger strike override via REST -> WS should immediately receive broadcast
            r_ov = client.post("/api/strike/override", json={"price": 60850.0, "epoch": epoch})
            assert r_ov.status_code == 200
            pushed = None
            for _ in range(5):
                msg = ws.receive_json()
                if msg["strike_state"]["strike_source"] == "MANUAL":
                    pushed = msg
                    break
            assert pushed is not None
            assert pushed["strike_state"]["active_strike"] == 60850.0
            assert pushed["strike_state"]["strike_source"] == "MANUAL"


def test_alerts_test_endpoint_emits_monotonic_4m30_alert_without_side_effects(tmp_path: Path) -> None:
    app, runner, epoch = _make_test_app(tmp_path, spot_price=60905.0, poly_ask=0.60)
    with TestClient(app) as client:
        st = client.get("/api/state").json()
        assert st["ui_version"] == "20261207f"
        assert "early_4m30" in st and "early_4m30_signal" in st
        assert st["early_4m30"] is not None
        assert st["early_4m30"]["model_version"] == "early-4m30-l2-v1"
        hg = st["holdout_guard"]
        assert hg["mode_a_enabled"] is False and hg["mode_b_enabled"] is False and hg["mode_c_enabled"] is False
        assert all(r.startswith("SNIPER_4M30_") for r in hg["early_4m30_eligible_rules"])
        assert "early_4m30" in hg["summary"]
        hist0 = client.get("/api/history").json()
        seq0 = int(st["alert_seq"])

        with client.websocket_connect("/ws/live") as ws:
            ws.receive_json()
            r1 = client.post("/api/alerts/test", json={"direction": "DOWN"})
            assert r1.status_code == 200
            a1 = r1.json()
            assert a1["alert_tier"] == "TEST"
            assert a1["is_test"] is True
            assert a1["window_label"] == "@4p–3p30s"
            assert a1["direction"] == "DOWN"
            assert a1["voice_vi"].startswith("Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào Giảm")
            assert a1["alert_seq"] == seq0 + 1
            assert a1["epoch"] == epoch
            pushed = None
            for _ in range(5):
                msg = ws.receive_json()
                if msg.get("alert_event") and msg["alert_event"]["alert_key"] == a1["alert_key"]:
                    pushed = msg
                    break
            assert pushed is not None

        r2 = client.post("/api/alerts/test")  # no body -> auto direction
        assert r2.status_code == 200
        a2 = r2.json()
        assert a2["alert_seq"] == a1["alert_seq"] + 1
        assert a2["alert_key"] != a1["alert_key"]
        assert a2["direction"] in ("UP", "DOWN")

        rec = client.get("/api/alerts/recent").json()
        assert [a["alert_seq"] for a in rec["alerts"]][-2:] == [a1["alert_seq"], a2["alert_seq"]]
        assert rec["boot_id"] == a1["boot_id"] == runner.boot_id

        # Test alerts never record signals or touch bankroll / risk
        hist1 = client.get("/api/history").json()
        assert hist1["session_stats"]["total_signals"] == hist0["session_stats"]["total_signals"]
        assert client.post("/api/alerts/test", json={"direction": "SIDEWAYS"}).status_code == 422

        # Full-day rounds drawer limit preserved
        assert client.get("/api/forward/summary?limit=320").status_code == 200
