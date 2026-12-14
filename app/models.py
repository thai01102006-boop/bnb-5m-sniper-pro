from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


SettlementVenue = Literal["BINANCE_SPOT", "BINANCE_INDEX", "POLYMARKET"]
MarketRegime = Literal["low_vol_chop", "normal", "cascade"]


class KlineBar(BaseModel):
    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time_ms: int
    taker_buy_base_vol: float = 0.0
    is_closed: bool = True

    @property
    def taker_sell_base_vol(self) -> float:
        return max(0.0, self.volume - self.taker_buy_base_vol)

    @property
    def taker_delta(self) -> float:
        return self.taker_buy_base_vol - self.taker_sell_base_vol


class BinanceSnapshot(BaseModel):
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
    cvd_blend_scale: float = 1.0
    spot_obi5: float = 0.0
    fut_obi5: float = 0.0
    spot_obi20: float = 0.0
    fut_obi20: float = 0.0
    basis_delta_5s: float = 0.0
    basis_delta_15s: float = 0.0
    basis_delta_60s: float = 0.0
    spot_cvd_60s: float = 0.0
    fut_cvd_60s: float = 0.0
    taker_burst_15s: float = 0.0
    klines_1m: list[KlineBar] = Field(default_factory=list)
    klines_5m: list[KlineBar] = Field(default_factory=list)
    klines_15m: list[KlineBar] = Field(default_factory=list)
    fut_klines_1m: list[KlineBar] = Field(default_factory=list)
    index_klines_1m: list[KlineBar] = Field(default_factory=list)
    feed_age_ms: int = 0
    spot_connected: bool = False
    futures_connected: bool = False


class PolymarketSnapshot(BaseModel):
    epoch: int
    slug: str
    gamma_price_to_beat: Optional[float] = None
    up_token_id: Optional[str] = None
    down_token_id: Optional[str] = None
    up_best_bid: Optional[float] = None
    up_best_ask: Optional[float] = None
    down_best_bid: Optional[float] = None
    down_best_ask: Optional[float] = None
    up_mid: Optional[float] = None
    down_mid: Optional[float] = None
    up_book_depth_usdc: float = 0.0
    down_book_depth_usdc: float = 0.0
    tick_size: float = 0.01
    feed_age_ms: int = 999999
    status: Literal["ACTIVE", "EXPIRED", "UNAVAILABLE", "DEGRADED"] = "UNAVAILABLE"
    synthetic_fair_up: Optional[float] = None
    synthetic_fair_down: Optional[float] = None
    error_detail: Optional[str] = None


class StrikeState(BaseModel):
    epoch: int
    round_start_ms: int
    round_end_ms: int
    tau_sec: float
    binance_open_strike: Optional[float] = None
    polymarket_strike: Optional[float] = None
    manual_strike: Optional[float] = None
    active_strike: Optional[float] = None
    strike_source: Literal["MANUAL", "BINANCE_OPEN", "POLYMARKET", "LIVE_SPOT", "NONE"] = "NONE"
    strike_gap_usd: Optional[float] = None
    current_price: float = 0.0
    status: Literal["OPEN", "SETTLING", "SETTLED"] = "OPEN"
    outcome: Optional[Literal["UP", "DOWN"]] = None


class FeatureVector(BaseModel):
    ts_ms: int
    epoch: int
    tau_sec: float
    tau_min: float
    spot_price: float
    active_strike: float
    z_dist: float
    sigma_1m: float
    sigma_lagged: float = 0.0
    vol_ratio: float = 1.0
    atr15_bps: float = 0.0
    er_15m: float = 0.0
    range_15m_bps: float = 0.0
    strike_dist_usd: float = 0.0
    mtf_score: int
    mtf_1m: int
    mtf_5m: int
    mtf_15m: int
    vol_zscore: float
    cvd_zscore_15s: float
    cvd_zscore_60s: float
    cvd_300s: float = 0.0
    obi_blended: float
    lead_lag_10s: float
    lead_lag_z: float
    basis_bps: float
    wick_rejection_up: float
    wick_rejection_down: float
    body_ratio: float = 1.0
    wick_up_range: float = 0.0
    wick_down_range: float = 0.0
    bar_range_sigma_ratio: float = 1.0
    spread_pct: float
    utc_hour: int = 0
    # Extended multi-feed microstructure & heteroskedastic features (all causal <= now_ms)
    idx_minus_spot_z: float = 0.0
    fut_minus_spot_z: float = 0.0
    basis_dev_60m: float = 0.0
    d_basis_1m: float = 0.0
    d_basis_3m: float = 0.0
    fut_lead_1m: float = 0.0
    fut_lead_3m: float = 0.0
    idx_lead_1m: float = 0.0
    ret_1m_z: float = 0.0
    ret_2m_z: float = 0.0
    ret_3m_z: float = 0.0
    ret_5m_z: float = 0.0
    ret_10m_z: float = 0.0
    ret_15m_z: float = 0.0
    ret_30m_z: float = 0.0
    spot_ntvi_1m: float = 0.0
    spot_ntvi_3m: float = 0.0
    fut_ntvi_1m: float = 0.0
    fut_ntvi_3m: float = 0.0
    fut_ntvi_5m: float = 0.0
    fut_ntvi_15m: float = 0.0
    fut_cvd_z1m: float = 0.0
    fut_cvd_z3m: float = 0.0
    fut_vol_mult: float = 1.0
    clv_1m: float = 0.0
    fut_clv_1m: float = 0.0
    wick_asym: float = 0.0
    vwap_z15m: float = 0.0
    fast_vol_ratio: float = 1.0
    range3_sigma: float = 1.0
    # Extended Binance microstructure & regime fields (100% causal)
    obi_top20_blended: float = 0.0
    basis_vel_5s: float = 0.0
    basis_vel_15s: float = 0.0
    basis_vel_60s: float = 0.0
    cvd_spot_fut_div: float = 0.0
    taker_burst_15s: float = 0.0
    vwap_wick_rej_60: float = 0.0
    vwap_wick_rej_240: float = 0.0
    market_regime: MarketRegime = "normal"
    is_valid: bool = True


class ProbEstimate(BaseModel):
    p_phys_up: float
    p_cal_up: float
    p_cal_down: float
    confidence_band: tuple[float, float]
    model_version: str
    oos_brier: Optional[float] = None
    mu_drift_z: float = 0.0
    vol_scale: float = 1.0
    ai_dir: Literal["UP", "DOWN"] = "UP"
    chart_dir: Literal["UP", "DOWN"] = "UP"
    counter_chart: bool = False
    drivers_vi: list[str] = Field(default_factory=list)


class GateCheck(BaseModel):
    name: str
    passed: bool
    actual: str
    required: str
    reason_vi: str
    reason_en: str


class SignalDecision(BaseModel):
    epoch: int
    ts_ms: int
    profile: Literal["ULTRA_STRICT", "STANDARD"]
    action: Literal["BUY_UP", "BUY_DOWN", "WAIT"]
    mode: Literal["MODE_A_SNIPER", "MODE_B_REVERSAL", "MODE_C_EARLY", "NONE"]
    grade: Literal["A+", "A", "WAIT"]
    direction: Literal["UP", "DOWN", "NONE"]
    candidate_direction: Literal["UP", "DOWN"] = "UP"
    model_prob: float
    target_share_ask: Optional[float] = None
    max_share_price: Optional[float] = None
    fee_per_share: Optional[float] = None
    slippage_buffer: float = 0.01
    effective_cost: Optional[float] = None
    expected_value: Optional[float] = None
    break_even_prob: Optional[float] = None
    potential_multiplier: Optional[float] = None
    min_payout_multiplier: Optional[float] = None
    min_net_payout_ratio: Optional[float] = None
    implied_binance_prob: Optional[float] = None
    true_edge: Optional[float] = None
    summary_vi: str
    summary_en: str
    holdout_warnings: list[str] = Field(default_factory=list)
    gate_checks: list[GateCheck] = Field(default_factory=list)


class ModeStatus(BaseModel):
    mode: Literal["MODE_A_SNIPER", "MODE_B_REVERSAL", "MODE_C_EARLY"]
    triggered: bool
    disabled_by_holdout: bool = False
    action: Literal["BUY_UP", "BUY_DOWN", "WAIT"]
    direction: Literal["UP", "DOWN", "NONE"]
    candidate_direction: Literal["UP", "DOWN"] = "UP"
    grade: Literal["A+", "A", "WAIT"]
    model_prob: float
    target_share_ask: Optional[float] = None
    max_share_price: Optional[float] = None
    expected_value: Optional[float] = None
    break_even_prob: Optional[float] = None
    potential_multiplier: Optional[float] = None
    min_payout_multiplier: Optional[float] = None
    min_net_payout_ratio: Optional[float] = None
    implied_binance_prob: Optional[float] = None
    true_edge: Optional[float] = None
    passed_count: int = 0
    total_count: int = 0
    gate_checks: list[GateCheck] = Field(default_factory=list)


class HoldoutGuardStatus(BaseModel):
    settlement_venue: SettlementVenue = "BINANCE_SPOT"
    mode_a_enabled: bool = False
    mode_b_enabled: bool = False
    mode_c_enabled: bool = False
    post_round_enabled: bool = True
    intra_counter_trend_enabled: bool = True
    early_4m30_enabled: bool = True
    early_4m30_verdict: str = "R4_GATED"
    early_4m30_eligible_rules: list[str] = Field(default_factory=list)
    early_4m30_lock_alert_enabled: bool = False
    binance_eligible_rules: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evaluated_at: Optional[str] = None
    summary: dict[str, Any] = Field(default_factory=dict)


class PostRoundSignalSummary(BaseModel):
    epoch: int = 0
    tau_sec: float = 0.0
    enabled: bool = True
    action: Literal["ENTER_UP", "ENTER_DOWN", "WAIT"] = "WAIT"
    direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    action_label_vi: str = "ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)"
    rule_id: str = "NONE"
    rule_name_vi: str = "Chưa có tín hiệu @5:00 đạt chuẩn"
    confidence: float = 0.50
    holdout_ev_verified: bool = False
    r4_gated: bool = True
    auto_signal_eligible: bool = False
    holdout_wr: Optional[float] = None
    holdout_ci_low: Optional[float] = None
    holdout_ci_high: Optional[float] = None
    holdout_ev_post_fee: Optional[float] = None
    holdout_sample_n: Optional[int] = None
    holdout_caveat_vi: str = ""
    poly_ask: Optional[float] = None
    p_max: Optional[float] = None
    min_payout_multiplier: Optional[float] = None
    min_net_payout_ratio: Optional[float] = None
    implied_binance_prob: Optional[float] = None
    true_edge: Optional[float] = None
    trading_agents_rating: Optional[str] = None
    trading_agents_action: Optional[str] = None
    bull_vs_bear_score: float = 0.0
    triggers_vi: list[str] = Field(default_factory=list)
    counter_factors_vi: list[str] = Field(default_factory=list)
    explanation_vi: str = ""


class PreOpenSignal(BaseModel):
    """15s->3s Pre-Open @5:00 countdown signal preparing the operator for exact 00:00 manual click."""

    target_epoch: int = 0
    countdown_sec: float = 0.0
    active: bool = False
    ready_to_click: bool = False
    direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    rule_id: str = "NONE"
    rule_name_vi: str = ""
    confidence: float = 0.50
    p_max: Optional[float] = None
    min_payout_multiplier: Optional[float] = None
    min_net_payout_ratio: Optional[float] = None
    headline_vi: str = ""
    voice_vi: str = ""


class MacroRegimeState(BaseModel):
    """Lightweight macro shock guard (replaces heavy per-tick TradingAgents confirmation bias)."""

    status: Literal["NORMAL", "REDUCE_SIZE", "PAUSE"] = "NORMAL"
    size_multiplier: float = 1.0
    macro_risk: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    headline_vi: str = "Vĩ mô bình thường — giữ nguyên size chuẩn."
    reason_vi: str = ""
    detected_events: list[str] = Field(default_factory=list)
    updated_at: str = ""
    refresh_interval_min: int = 20
    source_mode: Literal["LOCAL_KEYWORDS", "GEMINI_INTEL"] = "LOCAL_KEYWORDS"


class ExternalIntelState(BaseModel):
    """Gemini API external BTC/macro news intelligence & key status (raw key never exposed)."""

    configured: bool = False
    masked_key: str = ""
    model: str = "gemini-3.5-flash-lite"
    use_for_trading_agents: bool = False
    status: Literal["DISABLED", "READY", "FETCHING", "OK", "ERROR"] = "DISABLED"
    fetched_at: str = ""
    age_sec: Optional[float] = None
    sentiment: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    macro_risk: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    summary_vi: str = ""
    headlines: list[str] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)
    error_detail: Optional[str] = None


class TradingAgentsEvaluation(BaseModel):
    available: bool = True
    ticker: str = "BTC-USD"
    asset_type: str = "crypto"
    trade_date: str = ""
    epoch: int = 0
    stage_key: str = "MONITORING"
    evaluated_at: str = ""
    engine_mode: Literal["QUANT_MICROSTRUCTURE", "EXTERNAL_LLM"] = "QUANT_MICROSTRUCTURE"
    rating: str = "Hold"
    trader_action: str = "Hold"
    direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    bull_score: float = 0.0
    bear_score: float = 0.0
    bull_vs_bear_score: float = 0.0
    analyst_summary_vi: str = ""
    market_report_vi: str = ""
    sentiment_report_vi: str = ""
    news_report_vi: str = ""
    bull_summary_vi: str = ""
    bear_summary_vi: str = ""
    research_plan_vi: str = ""
    trader_proposal_vi: str = ""
    risk_debate_vi: str = ""
    aggressive_risk_vi: str = ""
    conservative_risk_vi: str = ""
    neutral_risk_vi: str = ""
    portfolio_decision_vi: str = ""
    intervention_action: Literal["CONFIRM", "DELAY_VETO", "COUNTER_TREND", "NEUTRAL"] = "NEUTRAL"
    confidence_adj: float = 0.0
    council_4m30: Optional[dict[str, Any]] = None
    explanation_vi: str = ""
    latency_ms: float = 0.0
    cached: bool = False
    error_detail: Optional[str] = None


class SizedOrder(BaseModel):
    approved: bool
    stake_usdt: float
    shares: float
    kelly_full: float
    kelly_applied: float
    potential_payout_usdt: float
    potential_profit_usdt: float
    block_reason: Optional[str] = None
    block_reason_vi: Optional[str] = None


class RiskState(BaseModel):
    bankroll_usdt: float
    daily_start_bankroll_usdt: float
    peak_bankroll_usdt: float = 100.0
    daily_pnl_usdt: float = 0.0
    daily_drawdown_pct: float = 0.0
    peak_drawdown_pct: float = 0.0
    consecutive_losses: int = 0
    signals_this_round: int = 0
    last_signal_epoch: Optional[int] = None
    kill_switch_active: bool = False
    kill_switch_reason: Optional[str] = None
    cooldown_until_ms: Optional[int] = None
    manual_override_active: bool = False
    half_size_recovery: bool = False
    last_reset_utc_date: str = ""
    regime_throttled: bool = False
    mode_consecutive_losses: dict[str, int] = Field(default_factory=dict)
    mode_cooldown_until_ms: dict[str, Optional[int]] = Field(default_factory=dict)
    mode_kill_reasons: dict[str, Optional[str]] = Field(default_factory=dict)


class SessionStats(BaseModel):
    total_rounds: int = 0
    total_signals: int = 0
    wins: int = 0
    losses: int = 0
    no_signal_rounds: int = 0
    win_rate: float = 0.0
    total_pnl_usdt: float = 0.0
    profit_factor: float = 0.0
    avg_brier: Optional[float] = None
    mode_a_wins: int = 0
    mode_a_losses: int = 0
    mode_b_wins: int = 0
    mode_b_losses: int = 0
    mode_c_wins: int = 0
    mode_c_losses: int = 0


AlertTier = Literal[
    "PRIORITY_4M30",
    "PRE_OPEN_5M00",
    "POST_ROUND_5M00",
    "COUNTER_TREND_3M00",
    "MODE_SIGNAL",
    "ABORT",
    "TEST",
]


class Early4m30Signal(BaseModel):
    """Priority @4p–3p30s 5m entry decision derived from Early4m30ScanResult under R4 Holdout Guard."""

    epoch: int = 0
    tau_sec: float = 0.0
    in_window: bool = False
    enabled: bool = True
    action: Literal["ENTER_UP", "ENTER_DOWN", "WAIT"] = "WAIT"
    direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    action_label_vi: str = "CHỜ MỐC 4P–3P30S"
    setup_id: str = "NONE"
    setup_name_vi: str = ""
    lock_verdict: str = "OUT_OF_WINDOW"
    lock_direction: Literal["UP", "DOWN", "NONE"] = "NONE"
    p_up_4m30: float = 0.5
    confidence_4m30: float = 0.5
    model_prob: Optional[float] = None
    p_max: Optional[float] = None
    poly_ask: Optional[float] = None
    expected_value: Optional[float] = None
    min_payout_multiplier: Optional[float] = None
    min_net_payout_ratio: Optional[float] = None
    implied_binance_prob: Optional[float] = None
    true_edge: Optional[float] = None
    holdout_ev_verified: bool = False
    r4_gated: bool = True
    auto_signal_eligible: bool = False
    eligible_rules: list[str] = Field(default_factory=list)
    holdout_wr: Optional[float] = None
    holdout_ci_low: Optional[float] = None
    holdout_ci_high: Optional[float] = None
    holdout_ev_post_fee: Optional[float] = None
    holdout_sample_n: Optional[int] = None
    trading_agents_rating: Optional[str] = None
    trading_agents_action: Optional[str] = None
    trading_agents_intervention: Optional[str] = None
    trading_agents_confirmed: bool = False
    veto_reasons_vi: list[str] = Field(default_factory=list)
    explanation_vi: str = ""


class AlertEvent(BaseModel):
    """5m entry audio alert (deduplicated per (epoch, alert_key); monotonic alert_seq per boot_id)."""

    id: int
    alert_seq: int = 0
    boot_id: str = ""
    epoch: int
    ts_ms: int
    alert_key: str = ""
    alert_tier: AlertTier = "MODE_SIGNAL"
    window_label: str = ""
    rule_id: str = ""
    mode: str
    action: str
    direction: str
    grade: str
    model_prob: float
    target_share_ask: Optional[float] = None
    max_share_price: Optional[float] = None
    potential_multiplier: Optional[float] = None
    min_payout_multiplier: Optional[float] = None
    min_net_payout_ratio: Optional[float] = None
    stake_usdt: float = 0.0
    shares: float = 0.0
    title_vi: str = ""
    voice_vi: str = ""
    sound: str = "chime"
    priority: int = 5
    auto_signal_eligible: bool = False
    r4_gated: bool = True
    is_test: bool = False
    summary_vi: str
    summary_en: str


def __getattr__(name: str) -> Any:
    # Lazy re-export (avoids circular import: early_4m30 -> models/signals)
    if name in ("Early4m30ScanResult", "Early4m30Setup", "Early4m30Diagnostics"):
        from app.quant import early_4m30 as _e4

        return getattr(_e4, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
