from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from app.config import PROFILES
from app.models import (
    AlertEvent,
    Early4m30Signal,
    ExternalIntelState,
    FeatureVector,
    HoldoutGuardStatus,
    MacroRegimeState,
    ModeStatus,
    PolymarketSnapshot,
    PostRoundSignalSummary,
    PreOpenSignal,
    ProbEstimate,
    RiskState,
    SessionStats,
    SettlementVenue,
    SignalDecision,
    SizedOrder,
    StrikeState,
    TradingAgentsEvaluation,
)
from app.quant.early_4m30 import Early4m30ScanResult
from app.quant.patterns import PatternScanResult
from app.quant.signals import (
    SignalEngine,
    compute_effective_cost,
    implied_prob_to_net_payout_ratio,
    implied_prob_to_payout_multiplier,
)


class CandlePoint(BaseModel):
    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool


class MarketSummary(BaseModel):
    ts_ms: int
    spot_price: float
    futures_mark: float
    binance_index: float
    funding_rate: float = 0.0
    basis_bps: float = 0.0
    lead_lag_10s: float = 0.0
    cvd_15s: float = 0.0
    cvd_60s: float = 0.0
    cvd_300s: float = 0.0
    spot_obi5: float = 0.0
    fut_obi5: float = 0.0
    feed_age_ms: int = 999999
    spot_connected: bool = False
    futures_connected: bool = False


ALERT_TIER_PRIORITY: dict[str, int] = {
    "PRIORITY_4M30": 1,
    "POST_ROUND_5M00": 2,
    "PRE_OPEN_5M00": 2,
    "COUNTER_TREND_3M00": 3,
    "MODE_SIGNAL": 4,
    "ABORT": 5,
    "TEST": 1,
}

TIER_WINDOW_LABEL: dict[str, str] = {
    "PRIORITY_4M30": "@4p–3p30s",
    "POST_ROUND_5M00": "@5:00",
    "PRE_OPEN_5M00": "@PRE-5:00",
    "COUNTER_TREND_3M00": "@3:00",
    "MODE_SIGNAL": "SIGNAL",
    "ABORT": "ABORT",
    "TEST": "@4p–3p30s",
}

ALERT_TIER_SOUND_KEY: dict[str, str] = {
    "PRIORITY_4M30": "priority_4m30",
    "POST_ROUND_5M00": "post_round_5m00",
    "PRE_OPEN_5M00": "pre_open_5m00",
    "COUNTER_TREND_3M00": "counter_trend_3m00",
    "MODE_SIGNAL": "mode_signal",
    "ABORT": "abort",
    "TEST": "priority_4m30",
}

# Backward-compatible internal alias
_TIER_WINDOW_LABEL = TIER_WINDOW_LABEL
_TIER_SOUND = ALERT_TIER_SOUND_KEY


def build_alert_voice_vi(
    tier: str,
    direction: str,
    p_max: Optional[float] = None,
    rule_id: str = "",
    min_net_payout_ratio: Optional[float] = None,
) -> str:
    dir_vi = "Tăng" if direction == "UP" else ("Giảm" if direction == "DOWN" else "Đứng ngoài")
    if min_net_payout_ratio is None and p_max is not None and p_max > 0:
        min_net_payout_ratio = implied_prob_to_net_payout_ratio(p_max)
    cap = f", giá tối đa {int(round(p_max * 100))} xu" if (p_max is not None and p_max > 0) else ""
    payout_say = (
        f", chỉ vào nếu 1 đô ăn từ {min_net_payout_ratio:.2f} đô"
        if (min_net_payout_ratio is not None and min_net_payout_ratio > 0)
        else ""
    )
    if tier == "PRE_OPEN_5M00":
        return f"Chuẩn bị {dir_vi} phiên mới{payout_say}."
    if tier in ("PRIORITY_4M30", "TEST"):
        return f"Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào {dir_vi}{cap}."
    if tier == "POST_ROUND_5M00":
        return f"Có kèo 5 phút đầu phiên: Vào {dir_vi}{payout_say or cap}."
    if tier == "COUNTER_TREND_3M00":
        return f"Có kèo 5 phút mốc 3 phút ngược xu thế: Vào {dir_vi}{payout_say or cap}."
    if tier == "ABORT":
        return "Hủy kèo 5 phút: Đứng ngoài."
    mode_vi = {
        "MODE_A_SNIPER": "Sniper",
        "MODE_B_REVERSAL": "đảo chiều giá rẻ",
        "MODE_C_EARLY": "vào sớm",
    }.get(rule_id, "tín hiệu")
    return f"Có kèo 5 phút {mode_vi}: Vào {dir_vi}{cap}."


class FeedHealth(BaseModel):
    binance_ok: bool
    binance_degraded: bool = False
    binance_age_ms: int
    spot_connected: bool
    futures_connected: bool
    polymarket_status: str
    polymarket_age_ms: int
    feed_warning: Optional[str] = None
    db_ok: bool
    uptime_sec: float
    ws_clients: int
    enable_live_feeds: bool


class LiveDashboardPayload(BaseModel):
    ts_ms: int
    server_time_iso: str
    epoch: int
    profile: Literal["ULTRA_STRICT", "STANDARD"]
    settlement_venue: SettlementVenue = "BINANCE_SPOT"
    fee_rate: float
    slippage_buffer: float
    market: MarketSummary
    candles_1m: list[CandlePoint] = Field(default_factory=list)
    candles_5m: list[CandlePoint] = Field(default_factory=list)
    polymarket: PolymarketSnapshot
    strike_state: StrikeState
    features: FeatureVector
    probs: ProbEstimate
    decision: SignalDecision
    mode_a_status: ModeStatus
    mode_b_status: ModeStatus
    mode_c_status: ModeStatus
    sized_order: SizedOrder
    risk_state: RiskState
    session_stats: SessionStats
    recent_signals: list[dict[str, Any]] = Field(default_factory=list)
    recent_rounds: list[dict[str, Any]] = Field(default_factory=list)
    feed_health: FeedHealth
    lan_urls: list[str] = Field(default_factory=list)
    primary_lan_url: str
    alert_event: Optional[AlertEvent] = None
    alert_events: list[AlertEvent] = Field(default_factory=list)
    recent_alerts: list[AlertEvent] = Field(default_factory=list)
    alert_seq: int = 0
    boot_id: str = ""
    forward_summary: dict[str, Any] = Field(default_factory=dict)
    holdout_guard: HoldoutGuardStatus = Field(default_factory=HoldoutGuardStatus)
    pattern_scan: Optional[PatternScanResult] = None
    post_round_signal: Optional[PostRoundSignalSummary] = None
    pre_open_signal: Optional[PreOpenSignal] = None
    early_4m30: Optional[Early4m30ScanResult] = None
    early_4m30_signal: Optional[Early4m30Signal] = None
    trading_agents: Optional[TradingAgentsEvaluation] = None
    macro_regime: Optional[MacroRegimeState] = None
    external_intel: Optional[ExternalIntelState] = None
    ui_version: str = "20261207f"


def build_mode_status(
    signal_engine: SignalEngine,
    profile: Literal["ULTRA_STRICT", "STANDARD"],
    mode: Literal["MODE_A_SNIPER", "MODE_B_REVERSAL", "MODE_C_EARLY"],
    fv: FeatureVector,
    probs: ProbEstimate,
    poly: PolymarketSnapshot,
    live_ob: bool,
    live_lead_lag: Optional[bool] = None,
    mode_enabled: bool = True,
) -> ModeStatus:
    cfg = PROFILES[profile]
    grade_label: Literal["A+", "A"] = "A+" if profile == "ULTRA_STRICT" else "A"
    cand_dir: Literal["UP", "DOWN"] = (
        ("UP" if probs.p_cal_up > 0.5 else "DOWN")
        if abs(probs.p_cal_up - 0.5) > 1e-6
        else ("UP" if fv.z_dist >= 0 else "DOWN")
    )

    if not fv.is_valid:
        return ModeStatus(
            mode=mode,
            triggered=False,
            disabled_by_holdout=not mode_enabled,
            action="WAIT",
            direction="NONE",
            candidate_direction=cand_dir,
            grade="WAIT",
            model_prob=0.5,
            passed_count=0,
            total_count=0,
            gate_checks=[],
        )

    if mode == "MODE_A_SNIPER":
        ok, direction, p_model, ask, p_max, checks = signal_engine._evaluate_mode_a(
            fv, probs, poly, cfg, live_orderbook_available=live_ob, mode_enabled=mode_enabled
        )
    elif mode == "MODE_C_EARLY":
        ok, direction, p_model, ask, p_max, checks = signal_engine._evaluate_mode_c(
            fv, probs, poly, cfg, live_orderbook_available=live_ob, mode_enabled=mode_enabled
        )
    else:
        ok, direction, p_model, ask, p_max, checks = signal_engine._evaluate_mode_b(
            fv,
            probs,
            poly,
            cfg,
            live_orderbook_available=live_ob,
            live_lead_lag_available=live_lead_lag,
            mode_enabled=mode_enabled,
        )

    ref_price = ask if ask is not None else p_max
    ev: Optional[float] = None
    eff: Optional[float] = None
    mult: Optional[float] = None
    if ref_price is not None and ref_price > 0:
        _, _, eff_val = compute_effective_cost(
            ref_price,
            signal_engine.fee_config.fee_rate,
            signal_engine.fee_config.default_slippage,
        )
        eff = eff_val
        ev = round(p_model - eff_val, 4)
        mult = round(1.0 / eff_val, 2) if eff_val > 0 else None

    passed = sum(1 for c in checks if c.passed)
    action: Literal["BUY_UP", "BUY_DOWN", "WAIT"] = (
        ("BUY_UP" if direction == "UP" else "BUY_DOWN") if ok else "WAIT"
    )
    return ModeStatus(
        mode=mode,
        triggered=ok,
        disabled_by_holdout=not mode_enabled,
        action=action,
        direction=direction if ok else "NONE",
        candidate_direction=direction,
        grade=grade_label if ok else "WAIT",
        model_prob=round(p_model, 4),
        target_share_ask=ask,
        max_share_price=p_max,
        expected_value=ev,
        break_even_prob=round(eff, 4) if eff is not None else None,
        potential_multiplier=mult,
        min_payout_multiplier=implied_prob_to_payout_multiplier(p_max),
        min_net_payout_ratio=implied_prob_to_net_payout_ratio(p_max),
        passed_count=passed,
        total_count=len(checks),
        gate_checks=checks,
    )
