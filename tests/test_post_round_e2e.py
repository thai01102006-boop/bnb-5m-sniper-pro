from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import BASE_DIR, HoldoutGuardConfig, Settings, _default_holdout_summary
from app.engine.live_runner import LiveRunner
from app.main import create_app
from app.models import KlineBar, PolymarketSnapshot, TradingAgentsEvaluation
from app.quant.patterns import R4_ELIGIBLE_RULE_STATS
from app.storage.db import DatabaseRepository
from tests.test_api import MockBinanceFeed, MockPolyFeed, _build_bullish_snapshot


def test_r4_eligible_stats_and_config_parity_with_holdout_json() -> None:
    holdout_path = BASE_DIR / "artifacts" / "independent_post_round_holdout.json"
    assert holdout_path.exists()
    data = json.loads(holdout_path.read_text(encoding="utf-8"))

    # 1. HoldoutGuardConfig defaults keep legacy EV<=0 modes disabled
    hg = HoldoutGuardConfig()
    assert hg.mode_a_enabled is False
    assert hg.mode_b_enabled is False
    assert hg.mode_c_enabled is False
    assert hg.post_round_enabled is True
    assert hg.intra_counter_trend_enabled is True

    r4 = data["r4_guardrail_decision"]
    per_rule = r4["per_rule"]
    ha_frozen = data["holdout_block_a"]["frozen_rules"]
    ha_intra = data["holdout_block_a"]["intra_b3_tau180"]

    assert set(R4_ELIGIBLE_RULE_STATS.keys()) == set(r4["eligible_rules"])

    # 2. Verify R4_ELIGIBLE_RULE_STATS parity (within 4-decimal rounding)
    b3_s = R4_ELIGIBLE_RULE_STATS["B3_VWAP240_Z2.0_S2.0_REV"]
    b3_j = per_rule["B3_VWAP240_Z2.0_S2.0_REV"]
    assert b3_s["holdout_sample_n"] == b3_j["holdout_a_n"]
    assert abs(b3_s["holdout_wr"] - b3_j["holdout_a_spot_wr"]) <= 5e-4
    assert abs(b3_s["holdout_ci_low"] - ha_frozen["B3_VWAP240_Z2.0_S2.0_REV"]["spot"]["ci_lo"]) <= 5e-4
    assert abs(b3_s["holdout_ci_high"] - ha_frozen["B3_VWAP240_Z2.0_S2.0_REV"]["spot"]["ci_hi"]) <= 5e-4
    assert abs(b3_s["holdout_ev_post_fee"] - b3_j["holdout_a_ev52_slip01"]) <= 5e-4
    assert b3_s["poly_3s_n"] == b3_j["poly_3s_cap56_n"]
    assert abs(b3_s["poly_3s_wr"] - b3_j["poly_3s_cap56_wr"]) <= 5e-4
    assert abs(b3_s["poly_3s_ev"] - b3_j["poly_3s_cap56_ev_slip01"]) <= 5e-4

    d4_s = R4_ELIGIBLE_RULE_STATS["D4_LOGIT_CONF_56"]
    d4_j = per_rule["D4_LOGIT_CONF_56"]
    assert d4_s["holdout_sample_n"] == d4_j["holdout_a_n"]
    assert abs(d4_s["holdout_wr"] - d4_j["holdout_a_spot_wr"]) <= 5e-4
    assert abs(d4_s["holdout_ci_low"] - ha_frozen["D4_LOGIT_CONF_56"]["spot"]["ci_lo"]) <= 5e-4
    assert abs(d4_s["holdout_ci_high"] - ha_frozen["D4_LOGIT_CONF_56"]["spot"]["ci_hi"]) <= 5e-4
    assert abs(d4_s["holdout_ev_post_fee"] - d4_j["holdout_a_ev52_slip01"]) <= 5e-4
    assert d4_s["poly_3s_n"] == d4_j["poly_3s_cap56_n"]
    assert abs(d4_s["poly_3s_wr"] - d4_j["poly_3s_cap56_wr"]) <= 5e-4
    assert abs(d4_s["poly_3s_ev"] - d4_j["poly_3s_cap56_ev_slip01"]) <= 5e-4

    in_s = R4_ELIGIBLE_RULE_STATS["INTRA_B3_VWAP_WICK_tau180"]
    in_j = per_rule["INTRA_B3_VWAP_WICK_tau180"]
    assert in_s["holdout_sample_n"] == in_j["holdout_a_n"]
    assert abs(in_s["holdout_wr"] - in_j["holdout_a_spot_wr"]) <= 5e-4
    assert abs(in_s["holdout_ci_low"] - ha_intra["spot"]["ci_lo"]) <= 5e-4
    assert abs(in_s["holdout_ci_high"] - ha_intra["spot"]["ci_hi"]) <= 5e-4
    assert abs(in_s["holdout_ev_post_fee"] - in_j["holdout_a_mm_ev_slip01"]) <= 5e-4
    assert in_s["poly_3s_n"] == in_j["poly_3s_cap28_n"]
    assert abs(in_s["poly_3s_wr"] - in_j["poly_3s_cap28_wr"]) <= 5e-4
    assert abs(in_s["poly_3s_ev"] - in_j["poly_3s_cap28_ev_slip01"]) <= 5e-4

    # 3. Verify app/config.py _default_holdout_summary()["post_round_m2"] parity
    pm2 = _default_holdout_summary()["post_round_m2"]
    assert pm2["evaluated_at"] == data["verified_at_utc"]
    assert pm2["verdict"] == "ENABLE_ONLY_ELIGIBLE"
    assert set(pm2["eligible_rules"]) == set(r4["eligible_rules"])

    pm_b3 = pm2["b3_vwap240_rev"]
    assert pm_b3["holdout_a_n"] == b3_j["holdout_a_n"]
    assert abs(pm_b3["holdout_a_spot_wr"] - b3_j["holdout_a_spot_wr"]) <= 5e-4
    assert abs(pm_b3["holdout_a_index_wr"] - b3_j["holdout_a_index_wr"]) <= 5e-4
    assert abs(pm_b3["holdout_a_ev52_slip01"] - b3_j["holdout_a_ev52_slip01"]) <= 5e-4
    assert pm_b3["poly_3s_n"] == b3_j["poly_3s_cap56_n"]
    assert abs(pm_b3["poly_3s_wr"] - b3_j["poly_3s_cap56_wr"]) <= 5e-4
    assert abs(pm_b3["poly_3s_ev_slip01"] - b3_j["poly_3s_cap56_ev_slip01"]) <= 5e-4

    pm_d4 = pm2["d4_logit_conf_56"]
    assert pm_d4["holdout_a_n"] == d4_j["holdout_a_n"]
    assert abs(pm_d4["holdout_a_spot_wr"] - d4_j["holdout_a_spot_wr"]) <= 5e-4
    assert abs(pm_d4["holdout_a_index_wr"] - d4_j["holdout_a_index_wr"]) <= 5e-4
    assert abs(pm_d4["holdout_a_ev52_slip01"] - d4_j["holdout_a_ev52_slip01"]) <= 5e-4
    assert abs(pm_d4["holdout_b_wr"] - d4_j["holdout_b_spot_wr"]) <= 5e-4
    assert pm_d4["poly_3s_n"] == d4_j["poly_3s_cap56_n"]
    assert abs(pm_d4["poly_3s_wr"] - d4_j["poly_3s_cap56_wr"]) <= 5e-4
    assert abs(pm_d4["poly_3s_ev_slip01"] - d4_j["poly_3s_cap56_ev_slip01"]) <= 5e-4

    pm_in = pm2["intra_b3_vwap_wick_tau180"]
    assert pm_in["holdout_a_n"] == in_j["holdout_a_n"]
    assert abs(pm_in["holdout_a_spot_wr"] - in_j["holdout_a_spot_wr"]) <= 5e-4
    assert abs(pm_in["holdout_a_mm_ev_slip01"] - in_j["holdout_a_mm_ev_slip01"]) <= 5e-4
    assert pm_in["poly_3s_cap28_n"] == in_j["poly_3s_cap28_n"]
    assert abs(pm_in["poly_3s_cap28_wr"] - in_j["poly_3s_cap28_wr"]) <= 5e-4
    assert abs(pm_in["poly_3s_cap28_ev_slip01"] - in_j["poly_3s_cap28_ev_slip01"]) <= 5e-4


def test_patterns_sha256_freeze_holdout_and_docs_parity() -> None:
    patterns_path = BASE_DIR / "app" / "quant" / "patterns.py"
    freeze_path = BASE_DIR / "artifacts" / "post_round_patterns_freeze.json"
    holdout_path = BASE_DIR / "artifacts" / "independent_post_round_holdout.json"
    holdout_md_path = BASE_DIR / "artifacts" / "independent_post_round_holdout.md"
    verify_script_path = BASE_DIR / "research" / "verify_post_round_holdout.py"
    verif_md_path = BASE_DIR / "artifacts" / "post_round_verification.md"
    runbook_path = BASE_DIR / "RUNBOOK.md"

    live_sha = hashlib.sha256(patterns_path.read_bytes()).hexdigest()
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))

    # Parse EXPECTED_PATTERNS_SHA256 via AST to avoid heavy pandas/sklearn import overhead
    tree = ast.parse(verify_script_path.read_text(encoding="utf-8"), filename=str(verify_script_path))
    expected_sha_in_verifier = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "EXPECTED_PATTERNS_SHA256":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        expected_sha_in_verifier = node.value.value
    assert expected_sha_in_verifier == live_sha

    assert freeze["patterns_py_sha256"] == live_sha
    assert holdout["integrity"]["patterns_py_sha256_pre"] == live_sha
    assert holdout["integrity"]["patterns_py_sha256_post"] == live_sha
    assert holdout["integrity"]["patterns_py_match"] is True

    parity_a = holdout["patterns_py_parity"]["holdout_a"]
    parity_b = holdout["patterns_py_parity"]["holdout_b"]
    assert parity_a["total_mismatches"] == 0
    assert parity_b["total_mismatches"] == 0
    assert parity_a["rule_mismatches"]["post_round_rec"] == 0
    assert parity_b["rule_mismatches"]["post_round_rec"] == 0

    assert holdout["holdout_poly_clob"]["aligned_epochs_combined"] == 1593

    verif_md = verif_md_path.read_text(encoding="utf-8")
    runbook_md = runbook_path.read_text(encoding="utf-8")
    holdout_md = holdout_md_path.read_text(encoding="utf-8")
    assert live_sha in verif_md
    assert live_sha in runbook_md
    assert live_sha in holdout_md

    # Ensure stale pre-remediation hash / counts are absent across research, artifacts, tests, RUNBOOK.md
    stale_sha = "3dc0cf42" + "58fbb2947dc078f2c3a99456fbd61cbdb836501b823688e5b2fa39ca"
    stale_n_aligned_1 = "N_aligned=" + "15" + "94"
    stale_n_aligned_2 = "1," + "594 aligned epochs"
    for p in [
        verify_script_path,
        BASE_DIR / "research" / "discover_post_round_patterns.py",
        freeze_path,
        BASE_DIR / "artifacts" / "discovery_train_val_report.md",
        holdout_path,
        holdout_md_path,
        verif_md_path,
        runbook_path,
        Path(__file__),
    ]:
        txt = p.read_text(encoding="utf-8")
        assert stale_sha not in txt, f"Stale SHA256 found in {p}"
        assert stale_n_aligned_1 not in txt, f"Stale N_aligned found in {p}"
        assert stale_n_aligned_2 not in txt, f"Stale aligned epochs found in {p}"


def test_full_app_create_app_offline_e2e_routes_and_websocket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in (
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TRADINGAGENTS_LLM_BACKEND_URL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SNIPER_DB_PATH", str(tmp_path / "e2e_isolated.db"))
    monkeypatch.setenv("SNIPER_ENABLE_LIVE_FEEDS", "0")

    app = create_app(enable_live_feeds=False)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "app.js?v=20261207f" in r_idx.text
        assert "styles.css?v=20261207f" in r_idx.text
        assert 'id="post-round-card"' in r_idx.text
        assert 'id="trading-agents-panel"' in r_idx.text

        r_js = client.get("/static/app.js?v=20261207f")
        assert r_js.status_code == 200
        assert "escapeHtml" in r_js.text
        assert "renderPostRoundAndPatterns" in r_js.text
        assert "renderTradingAgents" in r_js.text

        r_css = client.get("/static/styles.css?v=20261207f")
        assert r_css.status_code == 200
        assert ".post-round-card" in r_css.text
        assert ".ta-panel" in r_css.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["db_ok"] is True
        assert h["enable_live_feeds"] is False

        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        st = r_state.json()
        assert st["ui_version"] == "20261207f"
        assert st["holdout_guard"]["mode_a_enabled"] is False
        assert st["holdout_guard"]["mode_b_enabled"] is False
        assert st["holdout_guard"]["mode_c_enabled"] is False
        assert isinstance(st["post_round_signal"], dict)
        assert isinstance(st["pattern_scan"], dict)
        assert isinstance(st["trading_agents"], dict)
        assert st["trading_agents"]["ticker"] == "BTC-USD"

        r_ta_latest = client.get("/api/trading-agents/latest")
        assert r_ta_latest.status_code == 200
        ta_lat = r_ta_latest.json()
        assert ta_lat["available"] is True
        assert ta_lat["engine_mode"] == "QUANT_MICROSTRUCTURE"

        r_ta_eval = client.post("/api/trading-agents/evaluate")
        assert r_ta_eval.status_code == 200
        ta_ev = r_ta_eval.json()
        assert ta_ev["available"] is True
        assert ta_ev["portfolio_decision_vi"]

        r_fwd = client.get("/api/forward/summary?limit=320")
        assert r_fwd.status_code == 200
        fwd = r_fwd.json()
        assert "accuracy_240" in fwd
        assert "accuracy_180" in fwd
        assert "accuracy_60" in fwd
        assert "accuracy_primary" in fwd
        assert "rounds" in fwd

        r_hist = client.get("/api/history")
        assert r_hist.status_code == 200
        hist = r_hist.json()
        assert "session_stats" in hist
        assert "recent_signals" in hist
        assert "recent_rounds" in hist

        with client.websocket_connect("/ws/live") as ws:
            ws_msg = ws.receive_json()
            assert ws_msg["ui_version"] == "20261207f"
            assert isinstance(ws_msg["post_round_signal"], dict)
            assert isinstance(ws_msg["pattern_scan"], dict)
            assert isinstance(ws_msg["trading_agents"], dict)
            ws.send_text("ping")
            assert ws.receive_text() == "pong"


@pytest.mark.asyncio
async def test_e2e_honest_primary_grading_and_active_hold_mode_ai_veto_chop(tmp_path: Path) -> None:
    epoch = 1796616300
    now_ms = (epoch + 120) * 1000  # tau = 180s inside @3:00 window (165..180s)
    b_base = _build_bullish_snapshot(epoch, now_ms)
    flat_bars = [
        KlineBar(
            open_time_ms=b.open_time_ms,
            open=82000.0,
            high=82002.0,
            low=81998.0,
            close=82000.5,
            volume=10.0,
            close_time_ms=b.close_time_ms,
            taker_buy_base_vol=5.0,
            is_closed=True,
        )
        for b in b_base.klines_1m
    ]
    b_chop = b_base.model_copy(
        update={
            "spot_price": 82000.5,
            "futures_mark": 82000.8,
            "binance_index": 82000.4,
            "cvd_15s": 0.1,
            "cvd_60s": 0.2,
            "spot_obi5": 0.02,
            "fut_obi5": 0.03,
            "klines_1m": flat_bars,
        }
    )
    p_chop = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        gamma_price_to_beat=82000.0,
        up_best_bid=0.49,
        up_best_ask=0.51,
        down_best_bid=0.48,
        down_best_ask=0.50,
        status="ACTIVE",
        feed_age_ms=80,
    )
    cfg = Settings(
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        db_path=tmp_path / "data" / "honest_e2e.db",
    )
    db = DatabaseRepository(cfg.db_path)
    await db.initialize()

    # Seed epoch 1796616000 with @4p-3p30=DOWN, @3:00=DOWN, @1:00=UP, outcome=UP -> primary_correct MUST be 0
    await db.upsert_prediction(
        1796616000,
        round_start_ms=1796616000 * 1000,
        round_end_ms=(1796616000 + 300) * 1000,
        strike_240=82000.0,
        pred_dir_240="DOWN",
        p_up_240=0.32,
        tau_240=235.0,
        strike_180=82000.0,
        pred_dir_180="DOWN",
        p_up_180=0.35,
        tau_180=175.0,
        strike_60=82000.0,
        pred_dir_60="UP",
        p_up_60=0.78,
        tau_60=55.0,
    )
    await db.settle_forward_round(1796616000, final_price=82020.0, outcome="UP")
    await db.close()

    runner = LiveRunner(
        settings=cfg,
        binance_feed=MockBinanceFeed(b_chop),
        poly_feed=MockPolyFeed(p_chop),
        db=DatabaseRepository(cfg.db_path),
        enable_live_feeds=False,
        now_fn=lambda: now_ms,
    )
    # Inject a deterministic TradingAgents DELAY_VETO evaluation into cache for this stage
    ta_veto = TradingAgentsEvaluation(
        available=True,
        epoch=epoch,
        stage_key="@3:00",
        rating="Hold",
        trader_action="Hold",
        direction="NONE",
        intervention_action="DELAY_VETO",
        confidence_adj=-0.045,
        explanation_vi="Veto chop test",
    )
    runner.trading_agents_bridge._cache[(epoch, "@3:00")] = ta_veto
    # Also ensure stage_key_for_context variations hit DELAY_VETO
    for sk in ("@3:00|CC_UP", "@3:00|CC_DOWN"):
        runner.trading_agents_bridge._cache[(epoch, sk)] = ta_veto.model_copy(update={"stage_key": sk})

    app = create_app(runner=runner, settings=cfg, enable_live_feeds=False)
    with TestClient(app) as client:
        st = client.get("/api/state").json()
        live_info = st["forward_summary"]["live"]
        assert live_info["ai_lock_status"] == "HOLDING"
        hold_info = live_info["ai_hold_info"]
        assert hold_info is not None
        assert hold_info["window_key"] == "180"
        assert hold_info["mode"] == "AI_VETO_CHOP"

        fwd = client.get("/api/forward/summary?limit=320").json()
        target = next(r for r in fwd["rounds"] if r["epoch"] == 1796616000)
        assert target["outcome"] == "UP"
        assert target["pred_dir_240"] == "DOWN"
        assert target["pred_dir_180"] == "DOWN"
        assert target["pred_dir_60"] == "UP"
        assert target["correct_60"] == 1
        assert target["primary_source"] == "240"
        assert target["primary_dir"] == "DOWN"
        assert target["primary_correct"] == 0
