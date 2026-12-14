from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Literal, Optional

from app.agents.gemini_external_intel import GeminiExternalIntelService
from app.agents.macro_regime_guard import MacroRegimeGuard
from app.agents.trading_agents_bridge import (
    LiveBTC5mContext,
    TradingAgentsBridge,
    stage_key_for_context,
)
from app.config import Settings
from app.models import (
    BinanceSnapshot,
    Early4m30Signal,
    FeatureVector,
    HoldoutGuardStatus,
    MacroRegimeState,
    ModeStatus,
    PolymarketSnapshot,
    PostRoundSignalSummary,
    PreOpenSignal,
    ProbEstimate,
    SettlementVenue,
    TradingAgentsEvaluation,
)
from app.quant.binance_patterns import (
    R4_BINANCE_ELIGIBLE_RULE_STATS,
    detect_binance_post_round_and_counter_patterns,
    evaluate_pre_open_5m_preview,
)
from app.quant.early_4m30 import Early4m30ScanResult, evaluate_early_4m30
from app.quant.patterns import PatternScanResult, R4_ELIGIBLE_RULE_STATS
from app.quant.signals import (
    SignalEngine,
    compute_max_share_price,
    evaluate_early_4m30_execution_guards,
    implied_prob_to_net_payout_ratio,
    implied_prob_to_payout_multiplier,
)

logger = logging.getLogger(__name__)


class SignalPipeline:
    """Causal signal extraction, macro regime guard, AI window lock & alert candidate pipeline."""

    def __init__(
        self,
        settings: Settings,
        signal_engine: SignalEngine,
        trading_agents_bridge: TradingAgentsBridge,
        gemini_intel: GeminiExternalIntelService,
    ) -> None:
        self.settings = settings
        self.signal_engine = signal_engine
        self.trading_agents_bridge = trading_agents_bridge
        self.gemini_intel = gemini_intel
        ta_cfg = settings.trading_agents
        self.macro_guard = MacroRegimeGuard(
            gemini_service=gemini_intel,
            enabled=bool(getattr(ta_cfg, "macro_regime_guard_enabled", True)),
            refresh_interval_sec=float(getattr(ta_cfg, "macro_refresh_interval_sec", 1200.0)),
        )
        self.pattern_scan_cache: dict[tuple[Any, ...], PatternScanResult] = {}
        self.ai_window_state: dict[tuple[int, str], dict[str, Any]] = {}
        self.ai_lock_meta: dict[tuple[int, str], dict[str, Any]] = {}
        self.ai_live_gate: dict[int, dict[str, Any]] = {}
        self.last_ta_ctx: Optional[LiveBTC5mContext] = None
        self._ta_ctx_supports_early: Optional[bool] = None

    def stage_key(
        self,
        tau_sec: float,
        pattern_scan: Optional[PatternScanResult],
        probs: ProbEstimate,
        early_4m30: Optional[Early4m30ScanResult],
    ) -> str:
        try:
            if "early_4m30" in inspect.signature(stage_key_for_context).parameters:
                return stage_key_for_context(tau_sec, pattern_scan, probs, early_4m30=early_4m30)
        except (TypeError, ValueError):
            pass
        return stage_key_for_context(tau_sec, pattern_scan, probs)

    def build_ta_ctx(self, **kwargs: Any) -> LiveBTC5mContext:
        early = kwargs.pop("early_4m30", None)
        if self._ta_ctx_supports_early is None:
            try:
                fields = getattr(LiveBTC5mContext, "__dataclass_fields__", None) or getattr(
                    LiveBTC5mContext, "model_fields", None
                )
                if fields is not None:
                    self._ta_ctx_supports_early = "early_4m30" in fields
                else:
                    self._ta_ctx_supports_early = (
                        "early_4m30" in inspect.signature(LiveBTC5mContext).parameters
                    )
            except (TypeError, ValueError):
                self._ta_ctx_supports_early = False
        if self._ta_ctx_supports_early:
            return LiveBTC5mContext(**kwargs, early_4m30=early)
        return LiveBTC5mContext(**kwargs)

    def scan_patterns_cached(
        self,
        epoch: int,
        ts_ms: int,
        tau_sec: float,
        active_strike: float,
        b_snap: BinanceSnapshot,
        fv: FeatureVector,
        settlement_venue: SettlementVenue = "BINANCE_SPOT",
    ) -> PatternScanResult:
        last_closed_1m = next((b.open_time_ms for b in reversed(b_snap.klines_1m) if b.is_closed), 0)
        intra_win = 140.0 <= tau_sec <= 210.0
        z_bucket = 0 if not fv.is_valid else (1 if fv.z_dist >= 0 else -1)
        z_tight = abs(fv.z_dist) < 0.75 if fv.is_valid else False
        regime = getattr(fv, "market_regime", "normal")
        cache_key = (
            epoch,
            last_closed_1m,
            intra_win,
            round(active_strike, 2),
            z_bucket,
            z_tight,
            settlement_venue,
            regime,
        )
        cached = self.pattern_scan_cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(update={"ts_ms": ts_ms, "tau_sec": round(float(tau_sec), 2)})
        scan = detect_binance_post_round_and_counter_patterns(
            bars_1m=b_snap.klines_1m,
            fut_bars_1m=b_snap.fut_klines_1m,
            index_bars_1m=b_snap.index_klines_1m,
            now_ms=ts_ms,
            tau_sec=tau_sec,
            active_strike=active_strike,
            spot_price=b_snap.spot_price,
            feat=fv,
            settlement_venue=settlement_venue,
        )
        self.pattern_scan_cache[cache_key] = scan
        if len(self.pattern_scan_cache) > 64:
            self.pattern_scan_cache = {
                k: v for k, v in self.pattern_scan_cache.items() if k[0] >= epoch - 1800
            }
        return scan

    def evaluate_pre_open(
        self,
        *,
        post_round_enabled: bool,
        b_snap: BinanceSnapshot,
        ts_ms: int,
        tau_sec: float,
        settlement_venue: SettlementVenue,
    ) -> PreOpenSignal:
        epoch = (ts_ms // 300_000) * 300
        if not post_round_enabled or tau_sec > 15.0 or tau_sec <= 0.0:
            return PreOpenSignal(target_epoch=epoch + 300, countdown_sec=round(max(0.0, tau_sec), 1), active=False)
        return evaluate_pre_open_5m_preview(
            bars_1m=b_snap.klines_1m,
            fut_bars_1m=b_snap.fut_klines_1m,
            index_bars_1m=b_snap.index_klines_1m,
            now_ms=ts_ms,
            tau_sec=tau_sec,
            settlement_venue=settlement_venue,
            fee_rate=self.signal_engine.fee_config.fee_rate,
            slippage=self.signal_engine.fee_config.default_slippage,
        )

    def compute_early_4m30(
        self,
        *,
        early_4m30_enabled: bool,
        eligible_rules: list[str],
        binance_feed: Any,
        ts_ms: int,
        tau_sec: float,
        active_strike: float,
        b_snap: BinanceSnapshot,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: PolymarketSnapshot,
    ) -> Optional[Early4m30ScanResult]:
        if not early_4m30_enabled:
            return None
        try:
            ticks_fn = getattr(binance_feed, "get_recent_spot_ticks", None)
            round_start_ms = ((ts_ms // 300_000) * 300_000)
            ticks = (
                ticks_fn(since_ms=round_start_ms, now_ms=ts_ms)
                if callable(ticks_fn)
                else []
            )
            return evaluate_early_4m30(
                bars_1m=b_snap.klines_1m,
                now_ms=ts_ms,
                tau_sec=tau_sec,
                active_strike=active_strike,
                spot_price=b_snap.spot_price,
                fut_bars_1m=b_snap.fut_klines_1m,
                index_bars_1m=b_snap.index_klines_1m,
                feat=fv,
                probs=probs,
                poly=poly,
                subminute_ticks=ticks,
                poly_strike=poly.gamma_price_to_beat,
                fee_rate=self.signal_engine.fee_config.fee_rate,
                slippage=self.signal_engine.fee_config.default_slippage,
                eligible_rules=eligible_rules,
                settlement_venue=str(getattr(self.settings, "settlement_venue", "BINANCE_SPOT")),
            )
        except Exception as exc:
            logger.warning("Early @4p–3p30s scan error: %s", exc)
            return None

    def evaluate_macro_or_legacy(
        self,
        *,
        ta_ctx: LiveBTC5mContext,
        fv: FeatureVector,
        ts_ms: int,
        allow_ta_schedule: bool,
    ) -> tuple[Optional[TradingAgentsEvaluation], MacroRegimeState]:
        regime = getattr(fv, "market_regime", "normal")
        intel_dict = self.gemini_intel.get_state_dict()
        macro_state = self.macro_guard.evaluate_from_intel(
            intel=intel_dict, regime=regime, now_ms=ts_ms
        )
        ta_cfg = self.settings.trading_agents
        if bool(getattr(ta_cfg, "legacy_council_enabled", False)) and bool(ta_cfg.enabled):
            ta_eval = self.trading_agents_bridge.get_cached_or_schedule(
                ta_ctx, allow_schedule=allow_ta_schedule
            )
            return ta_eval, macro_state
        cached_override = self.trading_agents_bridge._cache.get((ta_ctx.epoch, ta_ctx.stage_key))
        if cached_override is not None:
            return cached_override, macro_state
        lightweight = self.macro_guard.to_lightweight_evaluation(
            epoch=ta_ctx.epoch,
            stage_key=ta_ctx.stage_key,
            macro_state=macro_state,
            regime=regime,
        )
        return lightweight, macro_state

    def evaluate_ai_window_lock(
        self,
        epoch: int,
        key: str,
        tau_sec: float,
        tau_hi: float,
        tau_lo: float,
        deadline_sec: float,
        conf_thresh: float,
        fv: FeatureVector,
        probs: ProbEstimate,
        pattern_scan: Optional[PatternScanResult] = None,
        trading_agents: Optional[TradingAgentsEvaluation] = None,
        early_4m30: Optional[Early4m30ScanResult] = None,
        poly: Optional[PolymarketSnapshot] = None,
        binance: Optional[BinanceSnapshot] = None,
    ) -> dict[str, Any]:
        wkey = (epoch, key)
        st = self.ai_window_state.get(wkey)
        if st is None:
            st = {
                "p_open": float(probs.p_cal_up),
                "open_tau": float(tau_sec),
                "n_ticks": 0,
                "sustain_dir": None,
                "sustain_start_tau": None,
                "sustain_ticks": 0,
            }
            self.ai_window_state[wkey] = st
        st["n_ticks"] += 1
        is_chop_regime = getattr(fv, "market_regime", "normal") == "low_vol_chop"
        p_lo, p_hi = (0.06, 0.94) if is_chop_regime else (0.005, 0.995)
        venue_global = getattr(
            self.settings.feeds,
            "settlement_venue",
            getattr(self.settings, "settlement_venue", "BINANCE_SPOT"),
        )
        check_poly_venue = (venue_global == "POLYMARKET")

        def _clamp_p(val: float) -> float:
            return max(p_lo, min(p_hi, float(val)))

        p_now = _clamp_p(probs.p_cal_up)
        dp = p_now - float(st["p_open"])

        ta_adj_up = 0.0
        ta_intervention = "NEUTRAL"
        ta_reason = ""
        if trading_agents is not None and trading_agents.available:
            ta_intervention = trading_agents.intervention_action
            if trading_agents.direction == "UP":
                ta_adj_up = min(0.03, max(0.0, float(trading_agents.confidence_adj)))
            elif trading_agents.direction == "DOWN":
                ta_adj_up = -min(0.03, max(0.0, float(trading_agents.confidence_adj)))
            ta_reason = (
                f"MacroGuard {trading_agents.rating}/{trading_agents.trader_action}"
                if "MacroRegimeGuard" in str(getattr(trading_agents, "explanation_vi", ""))
                else f"TradingAgents {trading_agents.rating}/{trading_agents.trader_action}"
            )

        pat_adj_up = 0.0
        pat_veto_vi = ""
        pat_bias_dir = "NONE"
        intra_pat_dir = "NONE"
        if pattern_scan is not None and pattern_scan.is_valid:
            ai_int = pattern_scan.ai_intervention
            pat_bias_dir = ai_int.bias_dir
            pos_delta = min(0.03, max(0.0, float(ai_int.confidence_delta)))
            if ai_int.bias_dir == "UP":
                pat_adj_up = pos_delta
            elif ai_int.bias_dir == "DOWN":
                pat_adj_up = -pos_delta
            pat_veto_vi = ai_int.veto_reason_vi or ""
            intra_p = next((p for p in pattern_scan.patterns if p.id == "INTRA_B3_VWAP_WICK_tau180"), None)
            if intra_p is not None:
                intra_pat_dir = intra_p.direction

        early_verdict: Optional[str] = None
        early_basis_veto = False
        fut_taker_trap_veto = False
        poly_clob_veto = False
        if key == "240" and (early_4m30 is None or not bool(early_4m30.is_valid)):
            cand_raw: Literal["UP", "DOWN"] = "UP" if p_now >= 0.5 else "DOWN"
            conf_raw = p_now if cand_raw == "UP" else (1.0 - p_now)
            if tau_sec > deadline_sec:
                return {
                    "should_lock": False,
                    "dir": cand_raw,
                    "p_up": round(p_now, 4),
                    "mode": "HOLDING",
                    "conf": round(conf_raw, 4),
                    "rem_sec": round(max(0.0, tau_sec - tau_lo), 1),
                    "hold_reason_vi": "Đang nạp đủ 30 nến 1m cho bộ lọc @4p–3p30",
                    "intervention_action": "DELAY_VETO",
                    "intervention_reason_vi": "Đang nạp đủ 30 nến 1m cho bộ lọc Anti-Whipsaw @4p–3p30.",
                }
            return {
                "should_lock": False,
                "terminal_skip": True,
                "dir": None,
                "p_up": round(p_now, 4),
                "mode": "ABSTAIN_SKIP",
                "conf": round(conf_raw, 4),
                "low_conviction": True,
                "high_conviction": False,
                "thin_margin_warning": False,
                "early_verdict": "DELAY_VETO",
                "intervention_action": "ABSTAIN_SKIP",
                "intervention_reason_vi": "⏸ Bỏ @4p–3p30: chưa đủ nến lịch sử cho bộ lọc Anti-Whipsaw — chờ @3:00.",
            }

        if (
            key == "240"
            and early_4m30 is not None
            and bool(early_4m30.is_valid)
            and bool(early_4m30.in_window)
        ):
            early_verdict = str(early_4m30.lock_verdict)
            p_now = _clamp_p(0.6 * float(early_4m30.p_up_4m30) + 0.4 * p_now)
            e_dir = early_4m30.lock_direction if early_4m30.lock_direction in ("UP", "DOWN") else early_4m30.direction_4m30
            diag = getattr(early_4m30, "diagnostics", None)
            diag_flags = list(getattr(diag, "failure_flags", ()) or ())
            gap_usd = float(getattr(diag, "strike_gap_usd", 0.0) or 0.0)
            ptb = (
                float(poly.gamma_price_to_beat)
                if (poly is not None and poly.gamma_price_to_beat is not None and poly.gamma_price_to_beat > 0)
                else None
            )
            if ptb is not None and fv.active_strike > 0:
                gap_usd = max(gap_usd, abs(float(fv.active_strike) - ptb))
            spot_opposes_ptb = bool(
                ptb is not None
                and gap_usd > 0.15
                and (
                    (e_dir == "UP" and float(fv.spot_price) < ptb)
                    or (e_dir == "DOWN" and float(fv.spot_price) > ptb)
                )
            )
            # Only apply Chainlink basis veto if settling on POLYMARKET
            venue = getattr(
                self.settings.feeds,
                "settlement_venue",
                getattr(self.settings, "settlement_venue", "BINANCE_SPOT"),
            )
            check_poly_basis = (venue == "POLYMARKET")
            early_basis_veto = bool(
                check_poly_basis
                and (("STRIKE_BASIS_GAP_HIGH" in diag_flags) or (gap_usd > 0.50) or spot_opposes_ptb)
            )
            p_eff_e = _clamp_p(p_now + 0.5 * ta_adj_up)
            exec_guards = evaluate_early_4m30_execution_guards(
                epoch=epoch, direction=e_dir, p_up_eff=p_eff_e, fv=fv, poly=poly, binance=binance
            )
            fut_taker_trap_veto = bool(exec_guards["fut_taker_trap_veto"])
            poly_clob_veto = bool(exec_guards["poly_clob_veto"]) if check_poly_basis else False
            if (early_basis_veto or fut_taker_trap_veto or poly_clob_veto) and early_verdict == "CONFIRM":
                early_verdict = "DELAY_VETO"

            ta_oppose_e = (
                trading_agents is not None
                and trading_agents.direction in ("UP", "DOWN")
                and trading_agents.direction != e_dir
                and abs(float(trading_agents.bull_vs_bear_score)) >= 2.2
            )
            ta_delay_e = trading_agents is not None and ta_intervention == "DELAY_VETO"
            e_conf = p_eff_e if e_dir == "UP" else (1.0 - p_eff_e)
            poly_ask_e: Optional[float] = None
            if check_poly_basis and poly is not None and getattr(poly, "status", None) == "ACTIVE":
                raw_ask = poly.up_best_ask if e_dir == "UP" else poly.down_best_ask
                if raw_ask is not None and 0.0 < float(raw_ask) < 1.0:
                    poly_ask_e = float(raw_ask)
            overpriced_240 = bool((e_conf > 0.92) or (check_poly_basis and poly_ask_e is not None and poly_ask_e > 0.76))

            if tau_sec > deadline_sec:
                if early_basis_veto:
                    st["sustain_dir"], st["sustain_start_tau"], st["sustain_ticks"] = None, None, 0
                    reason_e = f"Lệch Strike Binance–Chainlink (${gap_usd:.2f}) — tạm khóa @4p–3p30s chống lật kết quả"
                elif fut_taker_trap_veto or poly_clob_veto:
                    st["sustain_dir"], st["sustain_start_tau"], st["sustain_ticks"] = None, None, 0
                    reason_e = " | ".join(exec_guards["veto_reasons_vi"])
                elif (
                    early_4m30.should_lock
                    and early_verdict == "CONFIRM"
                    and e_dir in ("UP", "DOWN")
                    and e_conf >= 0.66
                    and not ta_oppose_e
                    and not ta_delay_e
                ):
                    if overpriced_240:
                        st["sustain_dir"], st["sustain_start_tau"], st["sustain_ticks"] = None, None, 0
                        msg_exp = f"Quá rõ ({e_conf * 100:.0f}% > 92%, Binance có thể khóa lệnh hoặc chỉ trả ~1.01x) — Bỏ kèo"
                        return {
                            "should_lock": False,
                            "dir": e_dir,
                            "p_up": round(p_eff_e, 4),
                            "mode": "AI_OVERPRICED_WAIT",
                            "conf": round(e_conf, 4),
                            "rem_sec": round(max(0.0, tau_sec - tau_lo), 1),
                            "hold_reason_vi": msg_exp,
                            "early_verdict": early_verdict,
                            "intervention_action": "OVERPRICED_WAIT",
                            "intervention_reason_vi": msg_exp,
                        }
                    if st.get("sustain_dir") != e_dir or st.get("sustain_start_tau") is None:
                        st["sustain_dir"], st["sustain_start_tau"], st["sustain_ticks"] = e_dir, float(tau_sec), 1
                    else:
                        st["sustain_ticks"] = int(st.get("sustain_ticks", 0)) + 1
                    sustain_elapsed = float(st["sustain_start_tau"]) - float(tau_sec)
                    if (tau_sec > 236.0 or st["n_ticks"] > 1) and sustain_elapsed < 2.0:
                        return {
                            "should_lock": False,
                            "dir": e_dir,
                            "p_up": round(p_eff_e, 4),
                            "mode": "HOLDING",
                            "conf": round(e_conf, 4),
                            "rem_sec": round(max(0.0, tau_sec - tau_lo), 1),
                            "hold_reason_vi": f"Đang giữ hướng {e_dir} ({sustain_elapsed:.0f}s/2s — chốt sớm giữ tỷ lệ ăn)",
                            "early_verdict": early_verdict,
                            "intervention_action": "NEUTRAL",
                            "intervention_reason_vi": f"@4p–3p30s chờ bền hướng 2s ({sustain_elapsed:.0f}s): {early_4m30.lock_reason_vi}",
                        }
                    ta_conf_e = bool(
                        trading_agents is not None
                        and trading_agents.direction == e_dir
                        and ta_intervention in ("CONFIRM", "COUNTER_TREND")
                    )
                    return {
                        "should_lock": True,
                        "dir": e_dir,
                        "p_up": round(p_eff_e, 4),
                        "mode": "AI_4M30_CONFIRMED",
                        "conf": round(e_conf, 4),
                        "low_conviction": False,
                        "high_conviction": bool(ta_conf_e and e_conf >= 0.72),
                        "thin_margin_warning": bool(e_conf >= 0.85),
                        "min_payout_ratio": 0.20,
                        "p_max_entry": 0.83,
                        "early_verdict": early_verdict,
                        "intervention_action": "CONFIRM",
                        "intervention_reason_vi": f"@4p–3p30s Anti-Whipsaw CONFIRM (vào khi ≥ 1.20x): {early_4m30.lock_reason_vi}",
                    }
                else:
                    st["sustain_dir"], st["sustain_start_tau"], st["sustain_ticks"] = None, None, 0
                    if ta_oppose_e or ta_delay_e:
                        reason_e = f"Macro/Veto phản đối khóa @4p–3p30s ({ta_reason})"
                    elif e_conf < 0.66 and early_verdict == "CONFIRM":
                        reason_e = f"Xác suất hỗn hợp {e_conf * 100:.1f}% < 66% (vùng nhiễu — đứng ngoài / chờ @3:00)"
                    else:
                        reason_e = f"@4p–3p30s {early_verdict}: {early_4m30.lock_reason_vi}"
                cand_e: Literal["UP", "DOWN"] = "UP" if p_now >= 0.5 else "DOWN"
                return {
                    "should_lock": False,
                    "dir": cand_e,
                    "p_up": round(p_now, 4),
                    "mode": "AI_VETO_CHOP",
                    "conf": round(p_now if cand_e == "UP" else 1.0 - p_now, 4),
                    "rem_sec": round(max(0.0, tau_sec - tau_lo), 1),
                    "hold_reason_vi": reason_e,
                    "early_verdict": early_verdict,
                    "intervention_action": "DELAY_VETO",
                    "intervention_reason_vi": reason_e,
                }

            skip_mode = "OVERPRICED_SKIP" if overpriced_240 else "ABSTAIN_SKIP"
            skip_reason = (
                f"⛔ Bỏ @4p–3p30: quá rõ ({e_conf * 100:.0f}% > 92%, Binance khóa lệnh hoặc chỉ trả ~1.01x)."
                if overpriced_240
                else f"⏸ Bỏ @4p–3p30: không đạt chuẩn Anti-Whipsaw ({early_verdict or 'CHOP'}) — chờ @3:00."
            )
            return {
                "should_lock": False,
                "terminal_skip": True,
                "dir": None,
                "p_up": round(p_eff_e, 4),
                "mode": skip_mode,
                "conf": round(e_conf, 4),
                "low_conviction": True,
                "high_conviction": False,
                "thin_margin_warning": bool(overpriced_240),
                "early_verdict": early_verdict,
                "intervention_action": skip_mode,
                "intervention_reason_vi": skip_reason,
            }

        if tau_sec > deadline_sec:
            p_eff = _clamp_p(p_now + 0.20 * dp + 0.5 * ta_adj_up + 0.5 * pat_adj_up)
            cand_dir: Literal["UP", "DOWN"] = "UP" if p_eff >= 0.5 else "DOWN"
            cand_conf = p_eff if cand_dir == "UP" else (1.0 - p_eff)

            drift_opposes = (cand_dir == "UP" and float(probs.mu_drift_z) < -0.06) or (
                cand_dir == "DOWN" and float(probs.mu_drift_z) > 0.06
            )
            mom_collapsing = (cand_dir == "UP" and dp < -0.05) or (cand_dir == "DOWN" and dp > 0.05)
            ta_veto = trading_agents is not None and ta_intervention == "DELAY_VETO" and cand_conf < conf_thresh + 0.08
            ta_strong_oppose = (
                trading_agents is not None
                and trading_agents.direction in ("UP", "DOWN")
                and trading_agents.direction != cand_dir
                and abs(trading_agents.bull_vs_bear_score) >= 2.2
                and cand_conf < conf_thresh + 0.07
            )
            ct_confirmed = (key == "180" and intra_pat_dir == cand_dir) or (
                ta_intervention == "COUNTER_TREND"
                and trading_agents is not None
                and trading_agents.direction == cand_dir
                and probs.counter_chart
            )
            pat_opposes_cand = pat_bias_dir in ("UP", "DOWN") and pat_bias_dir != cand_dir
            pat_veto = bool(pat_veto_vi) and pat_opposes_cand and (not ct_confirmed) and cand_conf < conf_thresh + 0.06
            vetoed = ((drift_opposes or mom_collapsing) and (cand_conf < conf_thresh + 0.10)) or ta_veto or ta_strong_oppose or pat_veto

            strike_dist_180 = (
                abs(float(fv.spot_price) - float(fv.active_strike))
                if (fv.spot_price > 0 and fv.active_strike > 0)
                else 0.0
            )
            chop_180_veto = bool(
                key == "180"
                and not ct_confirmed
                and (
                    (strike_dist_180 < 0.10)
                    or (abs(float(fv.z_dist)) < 0.45)
                    or (is_chop_regime and abs(float(fv.z_dist)) < 0.65)
                )
            )
            poly_ask_180: Optional[float] = None
            if check_poly_venue and key == "180" and poly is not None and getattr(poly, "status", None) == "ACTIVE":
                raw_ask_180 = poly.up_best_ask if cand_dir == "UP" else poly.down_best_ask
                if raw_ask_180 is not None and 0.0 < float(raw_ask_180) < 1.0:
                    poly_ask_180 = float(raw_ask_180)
            overpriced_180 = bool(
                key == "180"
                and not ct_confirmed
                and ((cand_conf > 0.92) or (check_poly_venue and poly_ask_180 is not None and poly_ask_180 > 0.74))
            )

            if (cand_conf >= conf_thresh or (ct_confirmed and cand_conf >= conf_thresh - 0.03)) and not vetoed and not chop_180_veto:
                if overpriced_180:
                    msg_180 = f"Quá rõ ở @3:00 ({cand_conf * 100:.0f}% > 92%, Binance khóa lệnh hoặc chỉ trả ~1.01x) — Bỏ"
                    return {
                        "should_lock": False,
                        "dir": cand_dir,
                        "p_up": round(p_eff, 4),
                        "mode": "AI_OVERPRICED_WAIT",
                        "conf": round(cand_conf, 4),
                        "rem_sec": round(max(0.0, tau_sec - tau_lo), 1),
                        "hold_reason_vi": msg_180,
                        "intervention_action": "OVERPRICED_WAIT",
                        "intervention_reason_vi": msg_180,
                    }
                lock_mode = "AI_COUNTER_TREND" if ct_confirmed else "AI_CONFIRMED"
                reason_vi = (
                    f"Ngược xu thế xác nhận bởi {'INTRA_B3_VWAP_WICK_tau180 + ' if intra_pat_dir == cand_dir else ''}{ta_reason or 'dòng tiền đa nguồn'}"
                    if ct_confirmed
                    else f"Xác nhận xác suất & dòng tiền đạt chuẩn ({ta_reason or 'Spot+Fut'})"
                )
                return {
                    "should_lock": True,
                    "dir": cand_dir,
                    "p_up": round(p_eff, 4),
                    "mode": lock_mode,
                    "conf": round(cand_conf, 4),
                    "low_conviction": False,
                    "thin_margin_warning": bool(cand_conf >= 0.85),
                    "min_payout_ratio": 0.20 if key == "180" else None,
                    "p_max_entry": 0.83 if key == "180" else None,
                    "intervention_action": "COUNTER_TREND" if ct_confirmed else "CONFIRM",
                    "intervention_reason_vi": reason_vi,
                }

            reason = (
                f"Chop sát Strike @3:00 (dist=${strike_dist_180:.2f}, |z|={abs(fv.z_dist):.2f}σ)" if chop_180_veto
                else (
                    f"Veto ({ta_reason})" if (ta_veto or ta_strong_oppose)
                    else (pat_veto_vi if pat_veto else ("ngược xung lực AI/dòng tiền" if (drift_opposes or mom_collapsing) else f"XS {cand_conf * 100:.1f}% < {conf_thresh * 100:.0f}% (sát Strike)"))
                )
            )
            return {
                "should_lock": False,
                "dir": cand_dir,
                "p_up": round(p_eff, 4),
                "mode": "AI_VETO_CHOP" if (ta_veto or pat_veto or chop_180_veto) else "HOLDING",
                "conf": round(cand_conf, 4),
                "rem_sec": round(max(0.0, tau_sec - tau_lo), 1),
                "hold_reason_vi": reason,
                "intervention_action": "DELAY_VETO",
                "intervention_reason_vi": reason,
            }

        p_final = _clamp_p(p_now + 0.30 * dp + 0.10 * float(probs.mu_drift_z) + 0.4 * ta_adj_up)
        final_dir: Literal["UP", "DOWN"] = "UP" if p_final >= 0.5 else "DOWN"
        final_conf = p_final if final_dir == "UP" else (1.0 - p_final)

        if key in ("240", "180"):
            poly_ask_180_f: Optional[float] = None
            if check_poly_venue and poly is not None and getattr(poly, "status", None) == "ACTIVE":
                raw_ask_f = poly.up_best_ask if final_dir == "UP" else poly.down_best_ask
                if raw_ask_f is not None and 0.0 < float(raw_ask_f) < 1.0:
                    poly_ask_180_f = float(raw_ask_f)
            overpriced_180_f = bool((final_conf > 0.92) or (check_poly_venue and poly_ask_180_f is not None and poly_ask_180_f > 0.74))
            skip_mode_180 = "OVERPRICED_SKIP" if overpriced_180_f else "ABSTAIN_SKIP"
            skip_reason_180 = (
                f"⛔ Bỏ @3:00: quá rõ ({final_conf * 100:.0f}% > 92%, Binance khóa lệnh hoặc chỉ trả ~1.01x)."
                if overpriced_180_f
                else "⏸ Bỏ qua phiên này: @3:00 vẫn chop/nhiễu — bảo toàn vốn."
            )
            return {
                "should_lock": False,
                "terminal_skip": True,
                "dir": None,
                "p_up": round(p_final, 4),
                "mode": skip_mode_180,
                "conf": round(final_conf, 4),
                "low_conviction": True,
                "high_conviction": False,
                "thin_margin_warning": bool(overpriced_180_f),
                "early_verdict": early_verdict,
                "intervention_action": skip_mode_180,
                "intervention_reason_vi": skip_reason_180,
            }

        ct_deadline = ta_intervention == "COUNTER_TREND" and final_dir != probs.chart_dir
        return {
            "should_lock": True,
            "dir": final_dir,
            "p_up": round(p_final, 4),
            "mode": "AI_COUNTER_TREND" if ct_deadline else "AI_DEADLINE",
            "conf": round(final_conf, 4),
            "low_conviction": (
                final_conf < 0.60
                or early_basis_veto
                or fut_taker_trap_veto
                or poly_clob_veto
            ),
            "high_conviction": False,
            "thin_margin_warning": False,
            "early_verdict": early_verdict,
            "intervention_action": "COUNTER_TREND" if ct_deadline else ta_intervention,
            "intervention_reason_vi": f"Chốt cuối cửa sổ ({ta_reason})" if ta_reason else "Chốt cuối cửa sổ theo quỹ đạo & dòng tiền",
        }

    def collect_entry_alert_candidates(
        self,
        *,
        epoch: int,
        tau_sec: float,
        early_4m30_enabled: bool,
        early_4m30_lock_alert_enabled: bool,
        post_round_enabled: bool,
        intra_counter_trend_enabled: bool,
        early_signal: Optional[Early4m30Signal],
        post_round_signal: Optional[PostRoundSignalSummary],
        pre_open_signal: Optional[PreOpenSignal],
        trading_agents: Optional[TradingAgentsEvaluation],
        current_pred: Optional[dict[str, Any]],
        alert_keys: set[tuple[int, str]],
        settlement_venue: SettlementVenue = "BINANCE_SPOT",
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        ta_tag = (
            f" | {trading_agents.rating}/{trading_agents.intervention_action}"
            if trading_agents is not None
            else ""
        )

        # 0) @5:00 Pre-Open 15s->3s warning so user clicks right at rollover (~$0.50-$0.53)
        if (
            pre_open_signal is not None
            and pre_open_signal.active
            and pre_open_signal.direction in ("UP", "DOWN")
            and post_round_enabled
            and pre_open_signal.countdown_sec <= 15.0
        ):
            stage_bucket = "READY_3S" if pre_open_signal.ready_to_click else "PREP_15S"
            out.append(
                {
                    "alert_key": f"PRE_OPEN_5M00:{pre_open_signal.target_epoch}:{stage_bucket}",
                    "tier": "PRE_OPEN_5M00",
                    "rule_id": pre_open_signal.rule_id,
                    "mode": "PRE_OPEN_5M00",
                    "action": "BUY_UP" if pre_open_signal.direction == "UP" else "BUY_DOWN",
                    "direction": pre_open_signal.direction,
                    "grade": "A",
                    "model_prob": float(pre_open_signal.confidence),
                    "max_share_price": pre_open_signal.p_max,
                    "min_payout_multiplier": pre_open_signal.min_payout_multiplier,
                    "min_net_payout_ratio": pre_open_signal.min_net_payout_ratio,
                    "auto_signal_eligible": True,
                    "r4_gated": False,
                    "summary_vi": pre_open_signal.headline_vi,
                    "summary_en": f"PRE-OPEN @5:00 ({pre_open_signal.countdown_sec:.0f}s): PREPARE {pre_open_signal.direction} [{pre_open_signal.rule_id}]",
                }
            )

        # 1) Priority @4p–3p30s Holdout-verified sniper setup
        if (
            early_signal is not None
            and early_4m30_enabled
            and early_signal.in_window
            and early_signal.auto_signal_eligible
            and not early_signal.r4_gated
            and early_signal.action in ("ENTER_UP", "ENTER_DOWN")
            and early_signal.direction in ("UP", "DOWN")
        ):
            dir_vi = "TĂNG" if early_signal.direction == "UP" else "GIẢM"
            out.append(
                {
                    "alert_key": f"EARLY_4M30_SNIPER:{early_signal.setup_id}",
                    "tier": "PRIORITY_4M30",
                    "rule_id": early_signal.setup_id,
                    "mode": "EARLY_4M30_SNIPER",
                    "action": "BUY_UP" if early_signal.direction == "UP" else "BUY_DOWN",
                    "direction": early_signal.direction,
                    "grade": "A+",
                    "model_prob": float(early_signal.model_prob or early_signal.confidence_4m30),
                    "target_share_ask": early_signal.poly_ask,
                    "max_share_price": early_signal.p_max,
                    "min_payout_multiplier": implied_prob_to_payout_multiplier(early_signal.p_max),
                    "min_net_payout_ratio": implied_prob_to_net_payout_ratio(early_signal.p_max),
                    "auto_signal_eligible": True,
                    "r4_gated": False,
                    "summary_vi": f"🎯 KÈO SỚM 4P–3P30S: VÀO {dir_vi} [{early_signal.setup_id}]{ta_tag}",
                    "summary_en": f"PRIORITY @4:00–3:30 5m ENTRY: BUY {early_signal.direction} [{early_signal.setup_id}]",
                }
            )
        elif (
            early_signal is not None
            and early_signal.setup_id.startswith("SNIPER_4M30_")
            and "VETO" in early_signal.action_label_vi
            and (epoch, f"EARLY_4M30_SNIPER:{early_signal.setup_id}") in alert_keys
        ):
            out.append(
                {
                    "alert_key": f"ABORT:EARLY_4M30_SNIPER:{early_signal.setup_id}",
                    "tier": "ABORT",
                    "rule_id": early_signal.setup_id,
                    "mode": "EARLY_4M30_SNIPER",
                    "action": "WAIT",
                    "direction": "NONE",
                    "grade": "WAIT",
                    "model_prob": float(early_signal.confidence_4m30),
                    "auto_signal_eligible": True,
                    "r4_gated": False,
                    "summary_vi": f"⛔ HỦY KÈO 4P–3P30S [{early_signal.setup_id}]: {early_signal.explanation_vi[:160]}",
                    "summary_en": f"ABORT @4:00–3:30 entry [{early_signal.setup_id}]",
                }
            )

        # 2) Priority @4p–3p30s high-conviction AI confirmed lock
        lock_240 = self.ai_lock_meta.get((epoch, "240"))
        pred_dir_240 = current_pred.get("pred_dir_240") if current_pred else None
        if (
            early_4m30_enabled
            and early_4m30_lock_alert_enabled
            and lock_240 is not None
            and lock_240.get("mode") == "AI_4M30_CONFIRMED"
            and bool(lock_240.get("high_conviction"))
            and pred_dir_240 in ("UP", "DOWN")
            and 200.0 <= tau_sec <= 240.0
        ):
            p_up_240 = current_pred.get("p_up_240") if current_pred else None
            p_dir = (
                (float(p_up_240) if pred_dir_240 == "UP" else 1.0 - float(p_up_240))
                if p_up_240 is not None
                else float(lock_240.get("conf", 0.5))
            )
            dir_vi = "TĂNG" if pred_dir_240 == "UP" else "GIẢM"
            out.append(
                {
                    "alert_key": "EARLY_4M30_LOCK",
                    "tier": "PRIORITY_4M30",
                    "rule_id": "EARLY_4M30_LOCK",
                    "mode": "EARLY_4M30_LOCK",
                    "action": "BUY_UP" if pred_dir_240 == "UP" else "BUY_DOWN",
                    "direction": pred_dir_240,
                    "grade": "A",
                    "model_prob": round(p_dir, 4),
                    "auto_signal_eligible": True,
                    "r4_gated": False,
                    "summary_vi": f"🎯 AI KHÓA {dir_vi} @4P–3P30S ({p_dir * 100:.1f}%){ta_tag}",
                    "summary_en": f"@4:00–3:30 AI high-conviction lock {pred_dir_240} ({p_dir * 100:.1f}%)",
                }
            )

        # 3) @5:00 & @3:00 R4-verified rules
        if (
            post_round_signal is not None
            and post_round_signal.auto_signal_eligible
            and not post_round_signal.r4_gated
            and post_round_signal.action in ("ENTER_UP", "ENTER_DOWN")
            and post_round_signal.direction in ("UP", "DOWN")
        ):
            rid = post_round_signal.rule_id
            dir_vi = "TĂNG" if post_round_signal.direction == "UP" else "GIẢM"
            stats_map = (
                R4_BINANCE_ELIGIBLE_RULE_STATS
                if settlement_venue in ("BINANCE_SPOT", "BINANCE_INDEX")
                else R4_ELIGIBLE_RULE_STATS
            )
            if rid == "INTRA_B3_VWAP_WICK_tau180" and intra_counter_trend_enabled:
                tier, key = "COUNTER_TREND_3M00", f"INTRA_CT_3M00:{rid}"
                cap = post_round_signal.p_max or 0.28
                min_net = implied_prob_to_net_payout_ratio(cap)
                payout_lbl = f"1 ăn >= {min_net:.2f}" if min_net else f"<= ${cap:.2f}"
                title = f"🔄 KÈO @3:00 NGƯỢC XU THẾ: VÀO {dir_vi} ({payout_lbl}) [{rid}]"
            elif rid in stats_map and rid != "INTRA_B3_VWAP_WICK_tau180" and post_round_enabled:
                tier, key = "POST_ROUND_5M00", f"POST_ROUND_5M00:{rid}"
                cap = post_round_signal.p_max or compute_max_share_price(
                    model_prob=float(post_round_signal.confidence),
                    min_ev=0.02,
                    p_mode_cap=0.56,
                    fee_rate=self.signal_engine.fee_config.fee_rate,
                    slippage=self.signal_engine.fee_config.default_slippage,
                )
                min_net = implied_prob_to_net_payout_ratio(cap)
                payout_lbl = f" • 1 ăn >= {min_net:.2f}" if min_net else ""
                title = f"⏱️ KÈO @5:00 ĐẦU PHIÊN: VÀO {dir_vi}{payout_lbl} [{rid}]"
            else:
                tier, key, cap = "", "", None
            if tier:
                out.append(
                    {
                        "alert_key": key,
                        "tier": tier,
                        "rule_id": rid,
                        "mode": rid,
                        "action": "BUY_UP" if post_round_signal.direction == "UP" else "BUY_DOWN",
                        "direction": post_round_signal.direction,
                        "grade": "A",
                        "model_prob": float(post_round_signal.confidence),
                        "target_share_ask": post_round_signal.poly_ask,
                        "max_share_price": cap,
                        "min_payout_multiplier": implied_prob_to_payout_multiplier(cap),
                        "min_net_payout_ratio": implied_prob_to_net_payout_ratio(cap),
                        "implied_binance_prob": post_round_signal.implied_binance_prob,
                        "true_edge": post_round_signal.true_edge,
                        "auto_signal_eligible": True,
                        "r4_gated": False,
                        "summary_vi": f"{title}{ta_tag}",
                        "summary_en": f"{tier} 5m ENTRY: BUY {post_round_signal.direction} [{rid}]",
                    }
                )
        return out
