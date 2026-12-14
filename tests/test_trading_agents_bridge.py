from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import pytest
from langchain_core.messages import HumanMessage
from tradingagents.agents import schemas as ta_schemas
from tradingagents.dataflows.date_window import get_current_date

from app.agents.trading_agents_bridge import (
    LiveBTC5mContext,
    QuantMicrostructureChatModel,
    TradingAgentsBridge,
    _ACTIVE_CTX,
    _CTX_VAR,
    _compute_council_scores,
    _format_indicators_text,
    _format_orderflow_sentiment_text,
    _format_polymarket_and_r4_text,
    stage_key_for_context,
)
from app.config import TradingAgentsConfig
from app.models import (
    BinanceSnapshot,
    FeatureVector,
    HoldoutGuardStatus,
    KlineBar,
    PolymarketSnapshot,
    ProbEstimate,
)
from app.quant.early_4m30 import Early4m30Diagnostics, Early4m30ScanResult, Early4m30Setup
from app.quant.patterns import detect_post_round_and_counter_patterns


def _sample_context(
    epoch: int = 1796500200,
    tau_sec: float = 180.0,
    z_dist: float = -0.8,
    stage_key: str = "@3:00",
    early_4m30: object = None,
    round_bars: int = 0,
) -> LiveBTC5mContext:
    now_ms = int((epoch + (300 - tau_sec)) * 1000)
    bars: list[KlineBar] = []
    px = 82000.0
    for i in range(520 + round_bars):
        t = epoch * 1000 - (520 - i) * 60_000
        d = -32.0 if 495 <= i < 520 else (38.0 if i >= 520 else 0.4)
        o = px
        c = px + d
        px = c
        bars.append(
            KlineBar(
                open_time_ms=t,
                open=o,
                high=max(o, c) + 8.0,
                low=min(o, c) - 8.0,
                close=c,
                volume=22.0,
                close_time_ms=t + 59_999,
                taker_buy_base_vol=12.0,
                is_closed=True,
            )
        )
    strike = px + 45.0 if z_dist < 0 else px - 45.0
    b_snap = BinanceSnapshot(
        ts_ms=now_ms,
        spot_price=px,
        futures_mark=px + 10.0,
        binance_index=px + 4.0,
        funding_rate=0.0001,
        basis_bps=1.2,
        lead_lag_10s=0.0004,
        cvd_15s=14.0,
        cvd_60s=22.0,
        spot_obi5=0.42,
        fut_obi5=0.52,
        klines_1m=bars,
        klines_5m=bars[-20:],
        feed_age_ms=50,
        spot_connected=True,
        futures_connected=True,
    )
    fv = FeatureVector(
        ts_ms=now_ms,
        epoch=epoch,
        tau_sec=tau_sec,
        tau_min=tau_sec / 60.0,
        spot_price=px,
        active_strike=strike,
        z_dist=z_dist,
        sigma_1m=0.0009,
        mtf_score=-1 if z_dist < 0 else 2,
        mtf_1m=-1 if z_dist < 0 else 1,
        mtf_5m=0,
        mtf_15m=0,
        vol_zscore=1.4,
        cvd_zscore_15s=1.8,
        cvd_zscore_60s=1.5,
        obi_blended=0.45,
        lead_lag_10s=0.0004,
        lead_lag_z=1.1,
        basis_bps=1.2,
        wick_rejection_up=2.1,
        wick_rejection_down=0.3,
        spread_pct=0.001,
        is_valid=True,
    )
    probs = ProbEstimate(
        p_phys_up=0.45 if z_dist < 0 else 0.72,
        p_cal_up=0.60 if z_dist < 0 else 0.75,
        p_cal_down=0.40 if z_dist < 0 else 0.25,
        confidence_band=(0.52, 0.68),
        model_version="test",
        ai_dir="UP",
        chart_dir="DOWN" if z_dist < 0 else "UP",
        counter_chart=(z_dist < 0),
        mu_drift_z=0.35,
    )
    poly = PolymarketSnapshot(
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        status="ACTIVE",
        up_best_bid=0.48,
        up_best_ask=0.50,
        down_best_bid=0.49,
        down_best_ask=0.51,
        feed_age_ms=80,
    )
    ps = detect_post_round_and_counter_patterns(
        bars, now_ms=now_ms, tau_sec=tau_sec, active_strike=strike, spot_price=px, feat=fv
    )
    return LiveBTC5mContext(
        epoch=epoch,
        tau_sec=tau_sec,
        stage_key=stage_key,
        binance=b_snap,
        fv=fv,
        probs=probs,
        poly=poly,
        pattern_scan=ps,
        holdout_guard=HoldoutGuardStatus(),
        early_4m30=early_4m30,
    )


def test_trading_agents_bridge_zero_key_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TRADINGAGENTS_LLM_BACKEND_URL"):
        monkeypatch.delenv(k, raising=False)

    bridge = TradingAgentsBridge(
        config=TradingAgentsConfig(),
        artifacts_dir=tmp_path / "artifacts",
    )
    ctx = _sample_context()
    ev = bridge.evaluate_sync(ctx)

    assert ev.available is True
    assert ev.ticker == "BTC-USD"
    assert ev.asset_type == "crypto"
    assert ev.trade_date == get_current_date()
    assert ev.engine_mode == "QUANT_MICROSTRUCTURE"
    assert ev.rating in ("Buy", "Overweight", "Hold", "Underweight", "Sell")
    assert ev.trader_action in ("Buy", "Hold", "Sell")
    assert ev.market_report_vi.strip()
    assert ev.sentiment_report_vi.strip()
    assert ev.news_report_vi.strip()
    assert ev.market_report_vi != ev.news_report_vi
    assert "Báo Cáo Kỹ Thuật" in ev.market_report_vi
    assert "Spot" in ev.market_report_vi
    assert "Báo Cáo Polymarket CLOB" in ev.news_report_vi
    assert "R4 Holdout" in ev.news_report_vi
    assert ev.bull_summary_vi.strip()
    assert ev.bear_summary_vi.strip()
    assert ev.research_plan_vi.strip()
    assert ev.trader_proposal_vi.strip()
    assert ev.aggressive_risk_vi.strip()
    assert ev.conservative_risk_vi.strip()
    assert ev.neutral_risk_vi.strip()
    assert ev.portfolio_decision_vi.strip()
    assert (tmp_path / "artifacts" / "tradingagents_runtime" / "memory" / "trading_memory.md").exists()

    # Cache hit latency must be < 5ms for 1Hz WS loop
    t0 = time.perf_counter()
    cached = bridge.get_cached_or_schedule(ctx, allow_schedule=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert cached is not None
    assert cached.cached is True
    assert elapsed_ms < 5.0


def test_quant_microstructure_chat_model_structured_schemas() -> None:
    ctx = _sample_context(tau_sec=300.0, z_dist=0.9)
    model = QuantMicrostructureChatModel()
    tok = _CTX_VAR.set(ctx)
    try:
        sent = model.with_structured_output(ta_schemas.SentimentReport).invoke([HumanMessage(content="test")])
        plan = model.with_structured_output(ta_schemas.ResearchPlan).invoke("research")
        prop = model.with_structured_output(ta_schemas.TraderProposal).invoke([{"role": "user", "content": "trade"}])
        pm = model.with_structured_output(ta_schemas.PortfolioDecision).invoke("pm")

        assert isinstance(sent, ta_schemas.SentimentReport)
        assert isinstance(plan, ta_schemas.ResearchPlan)
        assert isinstance(prop, ta_schemas.TraderProposal)
        assert isinstance(pm, ta_schemas.PortfolioDecision)
        assert pm.time_horizon is not None
    finally:
        _CTX_VAR.reset(tok)


def test_trading_agents_external_llm_error_falls_back_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-invalid-offline-test-key")
    bridge = TradingAgentsBridge(
        config=TradingAgentsConfig(use_external_llm_if_configured=True),
        artifacts_dir=tmp_path / "artifacts",
    )

    class _BoomGraph:
        def propagate(self, *args, **kwargs):
            raise RuntimeError("Simulated OpenAI network error")

    monkeypatch.setattr(bridge, "_get_external_graph", lambda: _BoomGraph())
    ctx = _sample_context()
    ev = bridge.evaluate_sync(ctx)
    assert ev.available is True
    assert ev.engine_mode == "QUANT_MICROSTRUCTURE"
    assert ev.error_detail is not None and "RuntimeError" in ev.error_detail


def test_trading_agents_bridge_thread_safe_concurrent_runs(tmp_path: Path) -> None:
    bridge = TradingAgentsBridge(
        config=TradingAgentsConfig(),
        artifacts_dir=tmp_path / "artifacts",
    )
    ctxs = [
        _sample_context(epoch=1796500200, tau_sec=180.0, z_dist=-0.8),
        _sample_context(epoch=1796500500, tau_sec=300.0, z_dist=1.1),
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(bridge.evaluate_sync, ctxs))
    assert results[0].epoch == 1796500200
    assert results[1].epoch == 1796500500
    assert _ACTIVE_CTX is None


def test_external_llm_overrides_direction_and_enforces_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-external-key")

    # 1) External LLM Sell overrides bullish quant score cleanly
    bridge = TradingAgentsBridge(
        config=TradingAgentsConfig(use_external_llm_if_configured=True, llm_timeout_sec=2.0),
        artifacts_dir=tmp_path / "artifacts_override",
    )

    class _SellExtGraph:
        def propagate(self, *args, **kwargs):
            return (
                {
                    "market_report": "External Market Bearish",
                    "sentiment_report": "External Sentiment Bearish",
                    "news_report": "External News Bearish",
                    "investment_debate_state": {"bull_history": "Bull", "bear_history": "Bear"},
                    "investment_plan": "Sell plan",
                    "trader_investment_plan": "**Action**: Sell\nFINAL TRANSACTION PROPOSAL: **SELL**",
                    "risk_debate_state": {
                        "aggressive_history": "Agg",
                        "conservative_history": "Cons",
                        "neutral_history": "Neut",
                    },
                    "final_trade_decision": "**Rating**: Sell",
                },
                "Sell",
            )

    monkeypatch.setattr(bridge, "_get_external_graph", lambda: _SellExtGraph())
    bull_ctx = _sample_context(epoch=1796500800, tau_sec=300.0, z_dist=1.1)
    ev = bridge.evaluate_sync(bull_ctx)
    assert ev.engine_mode == "EXTERNAL_LLM"
    assert ev.rating == "Sell"
    assert ev.trader_action == "Sell"
    assert ev.direction == "DOWN"
    assert ev.bull_vs_bear_score < 0

    # 2) Hanging External LLM enforces llm_timeout_sec and falls back safely
    bridge_to = TradingAgentsBridge(
        config=TradingAgentsConfig(use_external_llm_if_configured=True, llm_timeout_sec=0.2),
        artifacts_dir=tmp_path / "artifacts_timeout",
    )

    class _SlowExtGraph:
        def propagate(self, *args, **kwargs):
            time.sleep(0.8)
            return ({}, "Hold")

    monkeypatch.setattr(bridge_to, "_get_external_graph", lambda: _SlowExtGraph())
    t0 = time.perf_counter()
    ev_to = bridge_to.evaluate_sync(bull_ctx)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert ev_to.engine_mode == "QUANT_MICROSTRUCTURE"
    assert ev_to.error_detail is not None and "TimeoutError" in ev_to.error_detail


# ---------------------------------------------------------------------------
# @4p-3p30 Early4m30ScanResult -> TradingAgents council intervention
# ---------------------------------------------------------------------------

_E4_EPOCH = 1796501100
_E4_TAU = 225.0


def _cont_setup(direction: str = "UP", triggered: bool = True) -> Early4m30Setup:
    return Early4m30Setup(
        setup_id="SNIPER_4M30_CONT_CLEAN_EDGE",
        name_en=f"Clean Non-Exhausted Continuation ({direction})",
        name_vi=f"Tiếp Diễn Sạch @4p–3p30 ({direction})",
        family="CONTINUATION",
        direction=direction,
        triggered=triggered,
        structural_match=True,
        price_ok=triggered,
        model_prob=0.78,
        p_max=0.70,
        poly_ask=0.62,
        effective_cost=0.6312,
        expected_value=0.1488,
        edge_vs_ask=0.1488,
        train_wr=0.7808,
        train_n=365,
        val_wr=0.77,
        val_n=100,
    )


def _ct_setup(direction: str = "DOWN", ask: float = 0.22) -> Early4m30Setup:
    return Early4m30Setup(
        setup_id="SNIPER_4M30_CT_BLOWOFF_WICK",
        name_en=f"1st-Min Blowoff Wick Counter-Trend ({direction})",
        name_vi=f"Đảo Chiều Rút Râu Quá Giãn Phút 1 ({direction})",
        family="COUNTER_TREND",
        direction=direction,
        triggered=ask <= 0.30,
        structural_match=True,
        price_ok=ask <= 0.30,
        model_prob=0.3333,
        p_max=0.30,
        poly_ask=ask,
        max_share_ask=0.30,
        train_wr=0.3333,
        train_n=51,
        val_wr=0.3333,
        val_n=60,
    )


def _early(kind: str) -> Early4m30ScanResult:
    now_ms = int((_E4_EPOCH + 300 - _E4_TAU) * 1000)
    base = dict(ts_ms=now_ms, round_epoch=_E4_EPOCH, tau_sec=_E4_TAU, in_window=True)
    if kind == "continuation":
        s = _cont_setup("UP")
        return Early4m30ScanResult(
            **base,
            p_up_4m30=0.78,
            p_down_4m30=0.22,
            confidence_4m30=0.78,
            direction_4m30="UP",
            lock_verdict="CONFIRM",
            should_lock=True,
            lock_direction="UP",
            lock_reason_vi="Đạt chuẩn Anti-Whipsaw @4p–3p30s (UP 78.0%).",
            setups=[s],
            best_setup=s,
            p_max_4m30=0.70,
            poly_ask_4m30=0.62,
            poly_edge_4m30=0.1488,
            diagnostics=Early4m30Diagnostics(
                first_bar_closed=True, z_dist=0.95, clv_1m=0.62, body_ratio=0.7, uw_ratio=0.08,
                lw_ratio=0.22, opp_wick_ratio=0.08, z_vwap60=1.1, ntvi_align=0.31,
            ),
        )
    if kind == "trap":
        return Early4m30ScanResult(
            **base,
            p_up_4m30=0.70,
            p_down_4m30=0.30,
            confidence_4m30=0.70,
            direction_4m30="UP",
            lock_verdict="DELAY_VETO",
            should_lock=False,
            lock_direction="NONE",
            lock_reason_vi="Trì hoãn khóa @4p–3p30s: Râu xả ngược phút 1 lớn (52% >= 35%).",
            veto_reasons_vi=[
                "Râu xả ngược phút 1 lớn (52% >= 35%).",
                "Phân kỳ dòng tiền Taker NTVI (-0.41 <= -0.25).",
            ],
            p_max_4m30=0.62,
            poly_ask_4m30=0.66,
            poly_edge_4m30=0.02,
            diagnostics=Early4m30Diagnostics(
                first_bar_closed=True, z_dist=0.55, clv_1m=-0.30, body_ratio=0.25, uw_ratio=0.52,
                lw_ratio=0.10, opp_wick_ratio=0.52, ntvi_align=-0.41,
                failure_flags=["BLOWOFF_WICK_1M", "NTVI_DIVERGENCE"],
            ),
        )
    if kind == "stretch":
        s = _ct_setup("DOWN", ask=0.22)
        return Early4m30ScanResult(
            **base,
            p_up_4m30=0.81,
            p_down_4m30=0.19,
            confidence_4m30=0.81,
            direction_4m30="UP",
            lock_verdict="COUNTER_TREND",
            should_lock=False,
            lock_direction="NONE",
            lock_reason_vi=s.explanation_vi or "Phút 1 kéo quá giãn kèm râu xả.",
            veto_reasons_vi=["Râu xả ngược phút 1 lớn (44% >= 35%)."],
            setups=[s],
            best_setup=s,
            p_max_4m30=0.30,
            poly_ask_4m30=0.22,
            poly_edge_4m30=0.10,
            diagnostics=Early4m30Diagnostics(
                first_bar_closed=True, z_dist=1.35, clv_1m=0.05, uw_ratio=0.44, opp_wick_ratio=0.44,
                z_vwap60=2.3, pct_b20=0.97, failure_flags=["BLOWOFF_WICK_1M"],
            ),
        )
    raise ValueError(kind)


def _e4_ctx(kind: str, as_dict: bool = False) -> LiveBTC5mContext:
    e = _early(kind)
    payload = e.model_dump() if as_dict else e
    stage = stage_key_for_context(_E4_TAU, None, None, early_4m30=e)
    return _sample_context(
        epoch=_E4_EPOCH, tau_sec=_E4_TAU, z_dist=0.9, stage_key=stage, early_4m30=payload
    )


def test_stage_key_for_context_tags_4m30_verdict() -> None:
    assert stage_key_for_context(_E4_TAU) == "@4p-3p30"
    assert stage_key_for_context(_E4_TAU, early_4m30=_early("continuation")) == (
        "@4p-3p30|E4_CONFIRM_UP|SNIPER_4M30_CONT_CLEAN_EDGE"
    )
    assert stage_key_for_context(_E4_TAU, early_4m30=_early("trap")) == "@4p-3p30|E4_DELAY_VETO"
    assert stage_key_for_context(180.0, early_4m30=_early("trap")) == "@3:00"


@pytest.mark.parametrize(
    "kind,as_dict,exp_action,exp_dir,exp_rating,exp_trader",
    [
        ("continuation", False, "CONFIRM", "UP", "Buy", "Buy"),
        ("continuation", True, "CONFIRM", "UP", "Buy", "Buy"),
        ("trap", False, "DELAY_VETO", "NONE", "Hold", "Hold"),
        ("stretch", False, "COUNTER_TREND", "DOWN", "Underweight", "Sell"),
    ],
)
def test_4m30_council_scores_three_verdicts(
    kind: str, as_dict: bool, exp_action: str, exp_dir: str, exp_rating: str, exp_trader: str
) -> None:
    sc = _compute_council_scores(_e4_ctx(kind, as_dict=as_dict))
    assert sc["is_4m30"] is True
    assert sc["intervention_action"] == exp_action
    assert sc["direction"] == exp_dir
    assert sc["rating"].value == exp_rating
    assert sc["trader_action"].value == exp_trader
    if exp_action == "CONFIRM":
        assert sc["e4_class"] == "CONTINUATION" and sc["e4_entry_ok"] is True
        assert sc["net"] >= 2.2 and sc["confidence_adj"] > 0
        assert "TIẾP DIỄN THẬT" in sc["e4_reason_vi"]
    elif exp_action == "DELAY_VETO":
        assert sc["e4_class"] == "REVERSAL_TRAP"
        assert abs(sc["net"]) < 2.2 and sc["confidence_adj"] < 0
        assert "BẪY ĐẢO CHIỀU PHÚT 1" in sc["e4_reason_vi"]
    else:
        assert sc["e4_class"] == "STRETCH_REVERSAL" and sc["e4_entry_ok"] is True
        # |net| >= 2.2 -> LiveRunner ta_strong_oppose refuses to chase the stretched UP trend
        assert sc["net"] <= -2.2
        assert "ĐẢO CHIỀU QUÁ GIÃN PHÚT 1" in sc["e4_reason_vi"]


def test_4m30_council_conflict_guard_downgrades_fakeout_confirm() -> None:
    ctx = _e4_ctx("continuation")
    bear_fv = ctx.fv.model_copy(
        update={"cvd_zscore_15s": -2.5, "cvd_zscore_60s": -2.5, "obi_blended": -0.8, "fut_minus_spot_z": -2.0}
    )
    bear_probs = ctx.probs.model_copy(update={"p_cal_up": 0.30, "p_cal_down": 0.70, "ai_dir": "DOWN"})
    ctx.fv = bear_fv
    ctx.probs = bear_probs
    sc = _compute_council_scores(ctx)
    assert sc["intervention_action"] == "DELAY_VETO"
    assert sc["direction"] == "NONE"
    assert any("Xung đột" in t for t in sc["e4_traps_vi"])


def test_4m30_counter_trend_without_cheap_ask_holds_but_blocks_chase() -> None:
    e = _early("stretch")
    s = _ct_setup("DOWN", ask=0.41)
    e = e.model_copy(update={"setups": [s], "best_setup": s, "poly_ask_4m30": 0.41})
    ctx = _sample_context(epoch=_E4_EPOCH, tau_sec=_E4_TAU, z_dist=0.9, stage_key="@4p-3p30", early_4m30=e)
    sc = _compute_council_scores(ctx)
    assert sc["intervention_action"] == "COUNTER_TREND"
    assert sc["direction"] == "DOWN"
    assert sc["trader_action"].value == "Hold"
    assert sc["confidence_adj"] == 0.0
    assert sc["net"] <= -2.2


def test_4m30_router_tools_expose_early_scanner() -> None:
    ctx = _e4_ctx("continuation")
    ind = _format_indicators_text(ctx, "BTC-USD", "rsi", "2026-12-07")
    poly = _format_polymarket_and_r4_text(ctx)
    flow = _format_orderflow_sentiment_text(ctx)
    assert "@4p-3p30 Early Scanner" in ind and "p_up_4m30=0.7800" in ind
    assert "SNIPER_4M30_CONT_CLEAN_EDGE" in ind and "CLV=+0.62" in ind
    assert "Polymarket Edge vs P_max" in poly and "P_max=$0.70" in poly and "Ask@4p-3p30=$0.62" in poly
    assert "1st-Minute Flow Diagnostics" in flow and "NTVI_align=+0.31" in flow
    # Non-4m30 stages stay untouched
    plain = _sample_context()
    assert "@4p-3p30" not in _format_indicators_text(plain, "BTC-USD", "rsi", "2026-12-07")


@pytest.mark.parametrize(
    "kind,exp_action,exp_dir,exp_rating",
    [
        ("continuation", "CONFIRM", "UP", "Buy"),
        ("trap", "DELAY_VETO", "NONE", "Hold"),
        ("stretch", "COUNTER_TREND", "DOWN", "Underweight"),
    ],
)
def test_4m30_real_graph_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, exp_action: str, exp_dir: str, exp_rating: str
) -> None:
    for k in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TRADINGAGENTS_LLM_BACKEND_URL"):
        monkeypatch.delenv(k, raising=False)
    bridge = TradingAgentsBridge(config=TradingAgentsConfig(), artifacts_dir=tmp_path / "artifacts")
    ctx = _e4_ctx(kind)
    ev = bridge.evaluate_sync(ctx)

    assert ev.engine_mode == "QUANT_MICROSTRUCTURE"
    assert ev.stage_key.startswith("@4p-3p30")
    assert ev.intervention_action == exp_action
    assert ev.direction == exp_dir
    assert ev.rating == exp_rating
    assert "@4p–3p30s" in ev.explanation_vi
    # Every node of the real TradingAgentsGraph carries the @4p-3p30 council reasoning
    for txt in (
        ev.market_report_vi, ev.sentiment_report_vi, ev.news_report_vi, ev.bull_summary_vi, ev.bear_summary_vi,
        ev.research_plan_vi, ev.trader_proposal_vi, ev.aggressive_risk_vi, ev.conservative_risk_vi,
        ev.neutral_risk_vi, ev.portfolio_decision_vi,
    ):
        assert "@4p–3p30" in txt, txt[:200]
    council = bridge.get_council_4m30(ctx.epoch, ctx.stage_key)
    assert council is not None and council["active"] is True and council["verdict"] == exp_action

    t0 = time.perf_counter()
    cached = bridge.get_cached_or_schedule(ctx, allow_schedule=False)
    assert (time.perf_counter() - t0) * 1000.0 < 5.0
    assert cached is not None and cached.cached is True and cached.intervention_action == exp_action


def test_4m30_lazy_real_scanner_when_engine_has_not_wired_field(tmp_path: Path) -> None:
    # early_4m30=None: bridge must compute the frozen causal scan itself from closed 1m bars.
    ctx = _sample_context(
        epoch=_E4_EPOCH, tau_sec=_E4_TAU, z_dist=0.9, stage_key="@4p-3p30", early_4m30=None, round_bars=1
    )
    bridge = TradingAgentsBridge(config=TradingAgentsConfig(), artifacts_dir=tmp_path / "artifacts")
    ev = bridge.evaluate_sync(ctx)
    council = bridge.get_council_4m30(ctx.epoch, ctx.stage_key)
    assert council is not None
    assert council["lock_verdict"] in ("CONFIRM", "COUNTER_TREND", "DELAY_VETO")
    assert council["p_up_4m30"] is not None and 0.0 < council["p_up_4m30"] < 1.0
    assert ev.intervention_action in ("CONFIRM", "COUNTER_TREND", "DELAY_VETO")
    assert "@4p–3p30" in ev.market_report_vi


def test_4m30_external_llm_cannot_override_frozen_trap_veto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-external-key")
    bridge = TradingAgentsBridge(
        config=TradingAgentsConfig(use_external_llm_if_configured=True, llm_timeout_sec=2.0),
        artifacts_dir=tmp_path / "artifacts",
    )

    class _BuyExtGraph:
        def propagate(self, *args, **kwargs):
            return (
                {
                    "market_report": "Ext market",
                    "trader_investment_plan": "**Action**: Buy\nFINAL TRANSACTION PROPOSAL: **BUY**",
                    "final_trade_decision": "**Rating**: Buy",
                },
                "Buy",
            )

    monkeypatch.setattr(bridge, "_get_external_graph", lambda: _BuyExtGraph())
    ev = bridge.evaluate_sync(_e4_ctx("trap"))
    assert ev.engine_mode == "EXTERNAL_LLM"
    assert ev.direction == "NONE"
    assert ev.rating == "Hold"
    assert ev.trader_action == "Hold"
    assert ev.intervention_action == "DELAY_VETO"
    assert "bị ghi đè" in ev.explanation_vi


def test_4m30_chainlink_basis_divergence_high_conf_repro_downgrades_to_delay_veto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact @verifier-risk repro: p_up_4m30=0.9435 CONFIRM + STRIKE_BASIS_GAP_HIGH ($75) & Spot < priceToBeat."""
    for k in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TRADINGAGENTS_LLM_BACKEND_URL"):
        monkeypatch.delenv(k, raising=False)

    now_ms = int((_E4_EPOCH + 300 - _E4_TAU) * 1000)
    e = Early4m30ScanResult(
        ts_ms=now_ms,
        round_epoch=_E4_EPOCH,
        tau_sec=_E4_TAU,
        in_window=True,
        p_up_4m30=0.9435,
        p_down_4m30=0.0565,
        confidence_4m30=0.9435,
        direction_4m30="UP",
        lock_verdict="CONFIRM",
        should_lock=True,
        lock_direction="UP",
        lock_reason_vi="Đạt chuẩn Anti-Whipsaw @4p–3p30s (UP 94.4%).",
        p_max_4m30=0.72,
        poly_ask_4m30=0.68,
        poly_edge_4m30=0.24,
        diagnostics=Early4m30Diagnostics(
            first_bar_closed=True,
            z_dist=1.45,
            strike_dist_usd=65.0,
            strike_gap_usd=75.0,
            clv_1m=0.70,
            body_ratio=0.75,
            opp_wick_ratio=0.08,
            ntvi_align=0.35,
            failure_flags=["STRIKE_BASIS_GAP_HIGH"],
        ),
    )
    stage = stage_key_for_context(_E4_TAU, None, None, early_4m30=e)
    assert "BASIS_GAP" in stage

    ctx = _sample_context(epoch=_E4_EPOCH, tau_sec=_E4_TAU, z_dist=1.45, stage_key=stage, early_4m30=e)
    ctx.fv = ctx.fv.model_copy(update={"active_strike": 85000.0, "spot_price": 85065.0})
    ctx.binance = ctx.binance.model_copy(update={"spot_price": 85065.0})
    ctx.poly = ctx.poly.model_copy(update={"gamma_price_to_beat": 85075.0})

    sc = _compute_council_scores(ctx)
    assert sc["intervention_action"] == "DELAY_VETO"
    assert sc["e4_class"] == "REVERSAL_TRAP"
    assert sc["direction"] == "NONE"
    assert sc["rating"].value == "Hold"
    assert sc["trader_action"].value == "Hold"
    assert sc["confidence_adj"] < 0
    assert abs(sc["net"]) < 2.2
    assert any("priceToBeat" in t for t in sc["e4_traps_vi"])

    bridge = TradingAgentsBridge(config=TradingAgentsConfig(), artifacts_dir=tmp_path / "artifacts")
    ev = bridge.evaluate_sync(ctx)
    assert ev.intervention_action == "DELAY_VETO"
    assert ev.direction == "NONE"
    assert ev.rating == "Hold"
    assert ev.trader_action == "Hold"
    assert abs(ev.bull_vs_bear_score) < 2.2
    assert "priceToBeat" in ev.explanation_vi
    council = bridge.get_council_4m30(ctx.epoch, ctx.stage_key)
    assert council is not None and council["verdict"] == "DELAY_VETO" and council["verdict_class"] == "REVERSAL_TRAP"


@pytest.mark.parametrize(
    "lock_dir,active_strike,ptb,spot,gap_flag,exp_action",
    [
        # Gap > $50 even when spot is on same side -> DELAY_VETO
        ("UP", 85000.0, 85060.0, 85085.0, True, "DELAY_VETO"),
        # Medium gap ($25 > $15) + Spot on opposite side of ptb vs UP -> DELAY_VETO
        ("UP", 85000.0, 85025.0, 85018.0, False, "DELAY_VETO"),
        # Medium gap ($25 > $15) + Spot on opposite side of ptb vs DOWN -> DELAY_VETO
        ("DOWN", 85000.0, 84975.0, 84982.0, False, "DELAY_VETO"),
        # Medium gap ($25 <= $50) + Spot on SAME side of ptb vs UP -> stays CONFIRM
        ("UP", 85000.0, 85025.0, 85085.0, False, "CONFIRM"),
    ],
)
def test_4m30_chainlink_basis_divergence_matrix(
    lock_dir: str,
    active_strike: float,
    ptb: float,
    spot: float,
    gap_flag: bool,
    exp_action: str,
) -> None:
    now_ms = int((_E4_EPOCH + 300 - _E4_TAU) * 1000)
    p_up = 0.85 if lock_dir == "UP" else 0.15
    e = Early4m30ScanResult(
        ts_ms=now_ms,
        round_epoch=_E4_EPOCH,
        tau_sec=_E4_TAU,
        in_window=True,
        p_up_4m30=p_up,
        p_down_4m30=1.0 - p_up,
        confidence_4m30=0.85,
        direction_4m30=lock_dir,
        lock_verdict="CONFIRM",
        should_lock=True,
        lock_direction=lock_dir,
        lock_reason_vi=f"Đạt chuẩn ({lock_dir} 85%).",
        diagnostics=Early4m30Diagnostics(
            first_bar_closed=True,
            z_dist=1.1 if lock_dir == "UP" else -1.1,
            strike_gap_usd=abs(active_strike - ptb),
            clv_1m=0.6 if lock_dir == "UP" else -0.6,
            opp_wick_ratio=0.10,
            ntvi_align=0.25,
            failure_flags=["STRIKE_BASIS_GAP_HIGH"] if gap_flag else [],
        ),
    )
    ctx = _sample_context(
        epoch=_E4_EPOCH,
        tau_sec=_E4_TAU,
        z_dist=1.1 if lock_dir == "UP" else -1.1,
        stage_key="@4p-3p30",
        early_4m30=e,
    )
    ctx.fv = ctx.fv.model_copy(update={"active_strike": active_strike, "spot_price": spot})
    ctx.binance = ctx.binance.model_copy(update={"spot_price": spot})
    ctx.poly = ctx.poly.model_copy(update={"gamma_price_to_beat": ptb})
    if lock_dir == "DOWN":
        ctx.probs = ctx.probs.model_copy(update={"p_cal_up": 0.20, "p_cal_down": 0.80, "ai_dir": "DOWN"})

    sc = _compute_council_scores(ctx)
    assert sc["intervention_action"] == exp_action
    if exp_action == "DELAY_VETO":
        assert sc["e4_class"] == "REVERSAL_TRAP"
        assert sc["direction"] == "NONE"
        assert abs(sc["net"]) < 2.2
    else:
        assert sc["direction"] == lock_dir
        assert sc["e4_class"] == "CONTINUATION"
