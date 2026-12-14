from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from app.models import SettlementVenue


BASE_DIR = Path(__file__).resolve().parent.parent


class ModeAThresholds(BaseModel):
    tau_min_sec: float = 60.0
    tau_max_sec: float = 200.0
    min_abs_z_dist: float = 0.65
    min_abs_mtf: int = 2
    min_vol_zscore: float = 0.10
    min_abs_cvd_60s: float = 0.10
    require_obi_aligned: bool = False
    min_obi_signed: float = -0.25
    require_lead_lag_aligned: bool = False
    min_model_prob: float = 0.74
    max_share_ask: float = 0.78
    min_ev: float = 0.02
    min_roi: float = 0.03
    max_spread: float = 0.08
    min_sigma_1m_bps: float = 4.5
    min_strike_dist_usd: float = 0.20
    max_opposing_wick: float = 1.2
    min_opposing_wick_range: float = 0.40
    min_body_ratio: float = 0.25
    climax_vol_zscore: float = 2.5
    climax_prob_haircut: float = 0.02


class ModeBThresholds(BaseModel):
    min_share_ask: float = 0.08
    max_share_ask: float = 0.28
    tau_min_sec: float = 100.0
    tau_max_sec: float = 250.0
    min_abs_z_dist: float = 0.50
    max_abs_z_dist: float = 1.85
    min_rejection_wick: float = 1.50
    min_vol_zscore: float = 0.80
    min_abs_cvd_15s: float = 1.00
    require_lead_lag_flip: bool = True
    min_model_prob: float = 0.11
    min_cost_multiplier: float = 1.08
    min_ev: float = 0.01
    min_roi: float = 0.08
    max_spread: float = 0.06
    max_vol_ratio: float = 1.30
    min_sigma_1m_bps: float = 4.0
    suppress_london_utc: bool = True
    delta_logit_rev: float = 0.35
    require_real_range: bool = True
    allow_passive_absorption: bool = False


class ModeCThresholds(BaseModel):
    tau_min_sec: float = 210.0
    tau_max_sec: float = 240.0
    min_abs_z_dist: float = 0.55
    max_abs_z_dist: float = 1.60
    min_abs_mtf: int = 3
    min_vol_zscore: float = 0.10
    min_abs_cvd_60s: float = 0.15
    require_obi_aligned: bool = False
    min_obi_signed: float = -0.25
    early_prob_haircut: float = 0.03
    min_model_prob: float = 0.70
    max_share_ask: float = 0.72
    min_ev: float = 0.025
    min_roi: float = 0.04
    max_spread: float = 0.06
    min_sigma_1m_bps: float = 4.5
    min_strike_dist_usd: float = 0.15
    max_strike_gap_usd: float = 0.50
    max_opposing_wick: float = 1.2
    min_opposing_wick_range: float = 0.40
    min_body_ratio: float = 0.30
    climax_vol_zscore: float = 2.5
    climax_prob_haircut: float = 0.02


class ProfileConfig(BaseModel):
    name: Literal["ULTRA_STRICT", "STANDARD"]
    mode_a: ModeAThresholds
    mode_b: ModeBThresholds
    mode_c: ModeCThresholds = Field(default_factory=ModeCThresholds)


PROFILES: dict[str, ProfileConfig] = {
    "ULTRA_STRICT": ProfileConfig(
        name="ULTRA_STRICT",
        mode_a=ModeAThresholds(
            tau_min_sec=60.0,
            tau_max_sec=200.0,
            min_abs_z_dist=0.65,
            min_abs_mtf=2,
            min_vol_zscore=0.10,
            min_abs_cvd_60s=0.10,
            require_obi_aligned=False,
            min_obi_signed=-0.25,
            require_lead_lag_aligned=False,
            min_model_prob=0.74,
            max_share_ask=0.78,
            min_ev=0.02,
            min_roi=0.03,
            max_spread=0.08,
            min_sigma_1m_bps=4.5,
            min_strike_dist_usd=0.20,
            max_opposing_wick=1.2,
            min_opposing_wick_range=0.40,
            min_body_ratio=0.25,
            climax_vol_zscore=2.5,
            climax_prob_haircut=0.02,
        ),
        mode_b=ModeBThresholds(
            min_share_ask=0.08,
            max_share_ask=0.28,
            tau_min_sec=100.0,
            tau_max_sec=250.0,
            min_abs_z_dist=0.50,
            max_abs_z_dist=1.85,
            min_rejection_wick=1.50,
            min_vol_zscore=0.80,
            min_abs_cvd_15s=1.00,
            require_lead_lag_flip=True,
            min_model_prob=0.11,
            min_cost_multiplier=1.08,
            min_ev=0.01,
            min_roi=0.08,
            max_spread=0.06,
            max_vol_ratio=1.30,
            min_sigma_1m_bps=4.0,
            suppress_london_utc=True,
            delta_logit_rev=0.65,
            require_real_range=True,
            allow_passive_absorption=False,
        ),
        mode_c=ModeCThresholds(),
    ),
    "STANDARD": ProfileConfig(
        name="STANDARD",
        mode_a=ModeAThresholds(
            tau_min_sec=60.0,
            tau_max_sec=200.0,
            min_abs_z_dist=0.60,
            min_abs_mtf=2,
            min_vol_zscore=0.0,
            min_abs_cvd_60s=0.05,
            require_obi_aligned=False,
            min_obi_signed=-0.25,
            require_lead_lag_aligned=False,
            min_model_prob=0.73,
            max_share_ask=0.77,
            min_ev=0.018,
            min_roi=0.025,
            max_spread=0.10,
            min_sigma_1m_bps=4.5,
            min_strike_dist_usd=0.15,
            max_opposing_wick=1.5,
            min_opposing_wick_range=0.40,
            min_body_ratio=0.25,
            climax_vol_zscore=2.5,
            climax_prob_haircut=0.02,
        ),
        mode_b=ModeBThresholds(
            min_share_ask=0.06,
            max_share_ask=0.30,
            tau_min_sec=100.0,
            tau_max_sec=250.0,
            min_abs_z_dist=0.45,
            max_abs_z_dist=2.00,
            min_rejection_wick=1.40,
            min_vol_zscore=0.65,
            min_abs_cvd_15s=0.85,
            require_lead_lag_flip=False,
            min_model_prob=0.10,
            min_cost_multiplier=1.05,
            min_ev=0.008,
            min_roi=0.06,
            max_spread=0.08,
            max_vol_ratio=1.30,
            min_sigma_1m_bps=4.0,
            suppress_london_utc=True,
            delta_logit_rev=0.55,
            require_real_range=True,
            allow_passive_absorption=False,
        ),
        mode_c=ModeCThresholds(
            tau_min_sec=210.0,
            tau_max_sec=240.0,
            min_abs_z_dist=0.45,
            max_abs_z_dist=1.80,
            min_abs_mtf=2,
            min_vol_zscore=0.05,
            min_abs_cvd_60s=0.10,
            require_obi_aligned=False,
            min_obi_signed=-0.25,
            early_prob_haircut=0.025,
            min_model_prob=0.68,
            max_share_ask=0.74,
            min_ev=0.020,
            min_roi=0.03,
            max_spread=0.08,
            min_sigma_1m_bps=4.5,
            min_strike_dist_usd=0.18,
            max_strike_gap_usd=0.50,
            max_opposing_wick=1.4,
            min_opposing_wick_range=0.40,
            min_body_ratio=0.25,
            climax_vol_zscore=2.5,
            climax_prob_haircut=0.02,
        ),
    ),
}


class RiskConfig(BaseModel):
    initial_bankroll_usdt: float = 100.0
    mode_a_kelly_fraction: float = 0.15
    mode_a_max_bankroll_pct: float = 0.03
    mode_b_kelly_fraction: float = 0.12
    mode_b_max_bankroll_pct: float = 0.02
    mode_c_kelly_fraction: float = 0.12
    mode_c_max_bankroll_pct: float = 0.02
    min_stake_usdt: float = 1.0
    max_consecutive_losses: int = 3
    chop_max_consecutive_losses: int = 2
    mean_rev_max_consecutive_losses: int = 8
    per_mode_kill_switch: bool = True
    max_daily_drawdown_pct: float = 10.0
    max_peak_drawdown_pct: float = 15.0
    max_signals_per_round: int = 1
    feed_staleness_ms: int = 3000
    cooldown_seconds_after_kill: int = 3600
    enable_throttling: bool = True


class FeeConfig(BaseModel):
    fee_rate: float = 0.05
    default_slippage: float = 0.01


class FeedConfig(BaseModel):
    binance_spot_rest: str = "https://api.binance.com"
    binance_spot_ws: str = "wss://stream.binance.com:9443/stream"
    binance_futures_rest: str = "https://fapi.binance.com"
    binance_futures_ws: str = "wss://fstream.binance.com/stream"
    polymarket_gamma_rest: str = "https://gamma-api.polymarket.com"
    polymarket_clob_rest: str = "https://clob.polymarket.com"
    polymarket_clob_ws: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    kline_backfill_limit: int = 600
    http_timeout_sec: float = 6.0
    ws_ping_interval_sec: float = 10.0
    rest_poll_interval_sec: float = 2.0


DEFAULT_HOLDOUT_WARNINGS: list[str] = [
    (
        "MODE A TẮT (R4): Holdout 0s chỉ +1.27%..+3.85% (P(EV>0)=66%), âm EV (-1.64%..-10.71%, Adv-MM -32.5%..-100%) ở trễ 3s–8s & spread ≥1.5x + 10.53% lệch Spot-Chainlink | "
        "Mode A OFF: EV<=0 at 3–8s delay, >=1.5x spread & 10.53% basis flip risk."
    ),
    (
        "MODE B TẮT (R4): Holdout EV âm mọi chế độ (-6.06% ở 0s, -4.37%..-48.56% ở 3s–8s, -45.5%..-100% Adv-MM/CLOB) | "
        "Mode B OFF: EV<0 across all Holdout regimes."
    ),
    (
        "MODE C TẮT (R4): Mốc sớm 4p–3p30 chỉ đạt 65.67% hướng đúng (Brier 0.2163), âm EV trên Val (-11.67%..-37.06%), Holdout ULTRA (-33.32%) & Polymarket CLOB thực @3:45 (-47.25%..-49.76%) | "
        "Mode C OFF: early 4:00–3:30 EV<=0 on Val, Holdout & real CLOB."
    ),
    (
        "BẢO VỆ VỐN: Tắt mặc định cả 3 Mode A/B/C; chỉ bật lại qua Settings khi Holdout EV>0 | "
        "Capital protection: Modes A/B/C disabled by default."
    ),
    (
        "M2 @5:00 & @3:00 ĐÃ KIỂM CHỨNG: B3_VWAP240_Z2.0_S2.0_REV (Holdout A 57.51% EV +3.26¢, Poly +3s 75.0% EV +20.71¢) & D4_LOGIT_CONF_56 (>=56%: Holdout A 57.85% EV +3.60¢, Poly +3s 55.6% EV +2.19¢) đạt chuẩn R4; "
        "INTRA_B3_VWAP_WICK_tau180 @3:00 (Holdout A 31.25% EV +13.41¢, Poly +3s <=28¢ 30.0% EV +19.89¢) đạt chuẩn nhưng cỡ mẫu Poly nhỏ (N=10). Family A & 9 mô hình còn lại vẫn KHÓA R4."
    ),
    (
        "EARLY @4P–3P30S (R4 KHÓA): Kiểm định mù Holdout A (8,589 phiên) + Block B (162) + Poly CLOB (1,592) SẠCH rò rỉ, nhưng danh sách đạt chuẩn R4 = [] "
        "(Lock 76.05% chỉ do lọc coverage 41.5%, Holdout A EV -0.56¢; CONT/CT chưa đạt ý nghĩa thống kê trên CLOB khớp thật) -> chỉ hiển thị/chẩn đoán, KHÔNG tự phát kèo."
    ),
]


# ---------------------------------------------------------------------------
# @4p–3p30s Early Sniper R4 Holdout verdict (independent @verifier-quant audit)
# ONLY rules listed here are auto-signal eligible (Holdout + Poly CLOB post-fee EV > 0).
# ---------------------------------------------------------------------------
EARLY_4M30_R4_VERDICT: str = "R4_GATED"
EARLY_4M30_ELIGIBLE_RULES: tuple[str, ...] = ()
EARLY_4M30_LOCK_ALERT_VERIFIED: bool = False
EARLY_4M30_RULE_STATS: dict[str, dict[str, Any]] = {}
EARLY_4M30_HOLDOUT_SUMMARY: dict[str, Any] = {
    "evaluated_at": "2026-12-07T12:46:19Z",
    "verdict": EARLY_4M30_R4_VERDICT,
    "eligible_rules": list(EARLY_4M30_ELIGIBLE_RULES),
    "lock_alert_verified": EARLY_4M30_LOCK_ALERT_VERIFIED,
    "module": "app/quant/early_4m30.py",
    "model_version": "early-4m30-l2-v1",
    "sha256": "7cb519aea8902ee9f0dd0b8300362d0fc7d49d65e73b8f47c0c3e77e2ae471b4",
    "holdout_a_rounds": 8589,
    "holdout_a_wr_before": 0.6530,
    "holdout_a_wr_after": 0.6571,
    "holdout_a_brier_before": 0.21466,
    "holdout_a_brier_after": 0.21521,
    "holdout_a_lock_wr": 0.7605,
    "holdout_a_lock_cov": 0.4147,
    "holdout_a_lock_mm_ev_3s": -0.0056,
    "holdout_b_rounds": 162,
    "holdout_b_lock_wr": 0.7143,
    "holdout_b_lock_mm_ev_3s": -0.0663,
    "poly_clob_rounds": 1592,
    "poly_clob_lock_wr": 0.7945,
    "poly_clob_lock_ev_3s_interp": 0.0496,
    "poly_clob_lock_ev_3s_next": 0.0105,
    "poly_clob_cont_n": 117,
    "poly_clob_cont_wr": 0.6496,
    "poly_clob_cont_ev_3s_interp": 0.0222,
    "poly_clob_ct_n": 12,
    "poly_clob_ct_wr": 0.25,
    "poly_clob_ct_ev_3s_interp": 0.0231,
    "reports": [
        "artifacts/optimize_4m30_train_val.md",
        "artifacts/expert_verification_4m30_quant.md",
    ],
}


def _default_holdout_summary() -> dict[str, Any]:
    return {
        "early_4m30": dict(EARLY_4M30_HOLDOUT_SUMMARY),
        "evaluated_at": "2026-12-06T18:40:00Z",
        "holdout_rounds": 8785,
        "holdout_block_a_rounds": 8615,
        "holdout_block_b_rounds": 170,
        "poly_matched_epochs": 1624,
        "mode_a": {
            "verdict": "DISABLE_BY_DEFAULT",
            "ultra_strict_0s_1x_unit_ev_ab": 0.0385,
            "ultra_strict_0s_1x_unit_ev_block_a": 0.0127,
            "p_ev_gt_0_block_bootstrap": 0.66,
            "delay_3s_8s_1x_unit_ev_range": [-0.0164, -0.0498],
            "delay_3s_8s_1_5x_unit_ev_range": [-0.1056, -0.1071],
            "block_a_3s_1_5x_unit_ev": -0.2008,
            "adv_mm_unit_ev_range": [-0.0229, -1.0],
            "spot_vs_chainlink_flip_rate": 0.1053,
            "spot_minus_ptb_mean_usd": 29.33,
        },
        "mode_b": {
            "verdict": "DISABLE_BY_DEFAULT",
            "ultra_strict_0s_1x_unit_ev": -0.0606,
            "ultra_strict_0s_1x_wr": 0.1538,
            "ultra_strict_0s_1x_kelly_pnl": -6.72,
            "delay_3s_8s_1x_unit_ev_range": [-0.0437, -0.4856],
            "adv_mm_clob_unit_ev_range": [-0.455, -1.0],
            "standard_0s_1x_unit_ev": -0.0868,
            "standard_0s_1x_wr": 0.2222,
        },
        "mode_c": {
            "verdict": "DISABLE_BY_DEFAULT",
            "holdout_dir_acc_240s": 0.6567,
            "holdout_brier_240s": 0.21627,
            "ultra_strict_0s_1x_unit_ev": -0.3332,
            "real_clob_3m45_ultra_unit_ev": -0.4976,
            "real_clob_3m45_std_unit_ev": -0.4725,
            "real_clob_post_tick_unit_ev_range": [-0.5889, -0.6155],
        },
        "post_round_m2": {
            "evaluated_at": "2026-12-07T10:25:42Z",
            "verdict": "ENABLE_ONLY_ELIGIBLE",
            "eligible_rules": [
                "B3_VWAP240_Z2.0_S2.0_REV",
                "D4_LOGIT_CONF_56",
                "INTRA_B3_VWAP_WICK_tau180",
            ],
            "gated_rules_count": 33,
            "b3_vwap240_rev": {
                "holdout_a_n": 233,
                "holdout_a_spot_wr": 0.5751,
                "holdout_a_index_wr": 0.5923,
                "holdout_a_ev52_slip01": 0.0326,
                "poly_3s_n": 44,
                "poly_3s_wr": 0.75,
                "poly_3s_ev_slip01": 0.2071,
            },
            "d4_logit_conf_56": {
                "holdout_a_n": 1528,
                "holdout_a_spot_wr": 0.5785,
                "holdout_a_index_wr": 0.5550,
                "holdout_a_ev52_slip01": 0.0360,
                "holdout_b_wr": 0.6957,
                "poly_3s_n": 266,
                "poly_3s_wr": 0.556,
                "poly_3s_ev_slip01": 0.0219,
                "sub_tier_58_standalone_gated": True,
            },
            "combo_b3_rev_d4_56": {
                "holdout_a_n": 1655,
                "holdout_a_spot_wr": 0.5746,
                "holdout_a_ev52_slip01": 0.0321,
                "poly_3s_n": 290,
                "poly_3s_wr": 0.5690,
                "poly_3s_ev_slip01": 0.0340,
            },
            "intra_b3_vwap_wick_tau180": {
                "holdout_a_n": 64,
                "holdout_a_spot_wr": 0.3125,
                "holdout_a_mm_ev_slip01": 0.1341,
                "poly_3s_cap28_n": 10,
                "poly_3s_cap28_wr": 0.30,
                "poly_3s_cap28_ev_slip01": 0.1989,
                "caveat": "Small Poly sample (N=10, 0/1 Block B); cap ask <= $0.28",
            },
        },
        "reports": [
            "artifacts/eval_holdout_latency.md",
            "artifacts/eval_adversarial_mm.md",
            "artifacts/eval_statistical_ci.md",
            "artifacts/eval_regime_failsafe.md",
            "artifacts/eval_early_4m_3m30.md",
            "artifacts/independent_post_round_holdout.md",
        ],
    }


class HoldoutGuardConfig(BaseModel):
    settlement_venue: SettlementVenue = "BINANCE_SPOT"
    mode_a_enabled: bool = False
    mode_b_enabled: bool = False
    mode_c_enabled: bool = False
    post_round_enabled: bool = True
    intra_counter_trend_enabled: bool = True
    # @4p–3p30s sniper: master switch; ONLY rules in early_4m30_eligible_rules (Holdout post-fee EV > 0) may emit
    early_4m30_enabled: bool = True
    early_4m30_verdict: str = Field(default_factory=lambda: EARLY_4M30_R4_VERDICT)
    early_4m30_eligible_rules: list[str] = Field(
        default_factory=lambda: list(EARLY_4M30_ELIGIBLE_RULES)
    )
    # High-conviction AI + TradingAgents @4p–3p30 lock alert (only when lock filter Holdout EV verified)
    early_4m30_lock_alert_enabled: bool = Field(
        default_factory=lambda: EARLY_4M30_LOCK_ALERT_VERIFIED
    )
    binance_eligible_rules: list[str] = Field(default_factory=list)
    holdout_warnings: list[str] = Field(default_factory=lambda: list(DEFAULT_HOLDOUT_WARNINGS))
    evaluated_at: Optional[str] = "2026-12-06T18:40:00Z"
    summary: dict[str, Any] = Field(default_factory=_default_holdout_summary)


class TradingAgentsConfig(BaseModel):
    enabled: bool = True
    legacy_council_enabled: bool = False
    macro_regime_guard_enabled: bool = True
    macro_refresh_interval_sec: float = 1200.0
    ticker: str = "BNB-USD"
    asset_type: str = "crypto"
    selected_analysts: tuple[str, ...] = ("market", "social", "news")
    max_debate_rounds: int = 1
    max_risk_discuss_rounds: int = 1
    max_tool_rounds: int = 1
    checkpoint_enabled: bool = False
    output_language: str = "Vietnamese"
    memory_log_max_entries: int = 200
    llm_timeout_sec: float = 15.0
    use_external_llm_if_configured: bool = True


class Settings(BaseModel):
    app_name: str = "BNB 5m Sniper Pro"
    host: str = "0.0.0.0"
    port: int = 8001
    base_dir: Path = BASE_DIR
    data_dir: Path = Field(default_factory=lambda: BASE_DIR / "data")
    artifacts_dir: Path = Field(default_factory=lambda: BASE_DIR / "artifacts")
    db_path: Path = Field(default_factory=lambda: BASE_DIR / "data" / "bnb_sniper.db")
    model_artifact_path: Path = Field(
        default_factory=lambda: BASE_DIR / "artifacts" / "prob_model_weights.json"
    )
    settlement_venue: SettlementVenue = "BINANCE_SPOT"
    default_profile: Literal["ULTRA_STRICT", "STANDARD"] = "ULTRA_STRICT"
    risk: RiskConfig = Field(default_factory=RiskConfig)
    fee: FeeConfig = Field(default_factory=FeeConfig)
    feeds: FeedConfig = Field(default_factory=FeedConfig)
    holdout_guard: HoldoutGuardConfig = Field(default_factory=HoldoutGuardConfig)
    trading_agents: TradingAgentsConfig = Field(default_factory=TradingAgentsConfig)


def get_settings() -> Settings:
    overrides: dict[str, object] = {}
    env_port = os.environ.get("SNIPER_PORT", "").strip()
    if env_port:
        try:
            port_val = int(env_port)
            if 1 <= port_val <= 65535:
                overrides["port"] = port_val
        except ValueError:
            pass
    env_db = os.environ.get("SNIPER_DB_PATH", "").strip()
    if env_db:
        overrides["db_path"] = Path(env_db)
    settings = Settings(**overrides)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
