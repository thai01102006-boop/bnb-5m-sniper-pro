from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import inspect
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Optional
import uuid

from fastapi import WebSocket

from app.agents.gemini_external_intel import GeminiExternalIntelService
from app.agents.trading_agents_bridge import LiveBTC5mContext, TradingAgentsBridge
from app.config import EARLY_4M30_RULE_STATS, Settings, get_settings
from app.engine.round_sync import RoundSynchronizer, current_epoch_from_ts
from app.engine.signal_pipeline import SignalPipeline
from app.engine.state_aggregator import (
    ALERT_TIER_PRIORITY,
    ALERT_TIER_SOUND_KEY,
    TIER_WINDOW_LABEL,
    _TIER_SOUND,
    _TIER_WINDOW_LABEL,
    CandlePoint,
    FeedHealth,
    LiveDashboardPayload,
    MarketSummary,
    build_alert_voice_vi,
    build_mode_status,
)
from app.engine.ws_broadcaster import WSBroadcaster, _is_private_ipv4, build_lan_urls, detect_lan_ips
from app.feeds.binance_ws import BinanceFeed
from app.feeds.polymarket_feed import PolymarketFeed
from app.models import (
    AlertEvent,
    BinanceSnapshot,
    ExternalIntelState,
    FeatureVector,
    HoldoutGuardStatus,
    ModeStatus,
    PolymarketSnapshot,
    ProbEstimate,
    RiskState,
    SettlementVenue,
    SizedOrder,
    StrikeState,
    TradingAgentsEvaluation,
)
from app.quant.early_4m30 import Early4m30ScanResult
from app.quant.features import FeatureExtractor
from app.quant.patterns import PatternScanResult
from app.quant.probability import ProbabilityModel
from app.quant.risk import RiskManager
from app.quant.signals import SignalEngine, implied_prob_to_net_payout_ratio
from app.storage.cloud_sync import is_cloud_sync_enabled, push_snapshot_to_postgres
from app.storage.db import DatabaseRepository

__all__ = [
    "ALERT_TIER_PRIORITY",
    "ALERT_TIER_SOUND_KEY",
    "TIER_WINDOW_LABEL",
    "CandlePoint",
    "FeedHealth",
    "LiveDashboardPayload",
    "LiveRunner",
    "MarketSummary",
    "_is_private_ipv4",
    "build_alert_voice_vi",
    "build_lan_urls",
    "detect_lan_ips",
]

logger = logging.getLogger(__name__)


class LiveRunner:
    """Async 1Hz coordinator connecting live feeds, SignalPipeline, SQLite, and WebSocket UI."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        binance_feed: Optional[Any] = None,
        poly_feed: Optional[Any] = None,
        db: Optional[DatabaseRepository] = None,
        enable_live_feeds: bool = True,
        now_fn: Optional[Callable[[], int]] = None,
        trading_agents_bridge: Optional[TradingAgentsBridge] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.enable_live_feeds = enable_live_feeds
        self._now_fn = now_fn

        self.binance_feed = binance_feed or BinanceFeed(self.settings.feeds)
        self.poly_feed = poly_feed or PolymarketFeed(self.settings.feeds)
        self.db = db or DatabaseRepository(self.settings.db_path)

        self.extractor = FeatureExtractor()
        weights_path = (
            self.settings.model_artifact_path
            if self.settings.model_artifact_path.exists()
            else None
        )
        self.prob_model = ProbabilityModel(weights_path=weights_path)
        self.signal_engine = SignalEngine(self.settings.fee.model_copy())
        self.risk_manager = RiskManager(self.settings.risk.model_copy())
        self.settlement_venue: SettlementVenue = getattr(
            self.settings.feeds,
            "settlement_venue",
            getattr(self.settings, "settlement_venue", "BINANCE_SPOT"),
        )
        self.round_sync = RoundSynchronizer(
            db=self.db,
            on_settled=self._on_round_settled,
            fee_rate=self.settings.fee.fee_rate,
            settlement_venue=self.settlement_venue,
        )
        self.trading_agents_bridge = trading_agents_bridge or TradingAgentsBridge(
            config=self.settings.trading_agents,
            artifacts_dir=self.settings.artifacts_dir,
        )
        self.gemini_intel = GeminiExternalIntelService(
            data_dir=Path(self.settings.db_path).parent
        )
        self.trading_agents_bridge.set_external_intel_provider(
            self.gemini_intel.format_for_trading_agents
        )
        self.pipeline = SignalPipeline(
            settings=self.settings,
            signal_engine=self.signal_engine,
            trading_agents_bridge=self.trading_agents_bridge,
            gemini_intel=self.gemini_intel,
        )
        self.broadcaster = WSBroadcaster()
        self._intel_bg_task: Optional[asyncio.Task[Any]] = None

        self.profile: Literal["ULTRA_STRICT", "STANDARD"] = self.settings.default_profile
        hg = self.settings.holdout_guard
        self.mode_a_enabled: bool = bool(hg.mode_a_enabled)
        self.mode_b_enabled: bool = bool(hg.mode_b_enabled)
        self.mode_c_enabled: bool = bool(hg.mode_c_enabled)
        self.post_round_enabled: bool = bool(hg.post_round_enabled)
        self.intra_counter_trend_enabled: bool = bool(hg.intra_counter_trend_enabled)
        self.early_4m30_enabled: bool = bool(hg.early_4m30_enabled)
        self.early_4m30_verdict: str = str(hg.early_4m30_verdict)
        self.early_4m30_eligible_rules: list[str] = [str(r) for r in hg.early_4m30_eligible_rules]
        self.early_4m30_lock_alert_enabled: bool = bool(hg.early_4m30_lock_alert_enabled)
        self.early_4m30_rule_stats: dict[str, dict[str, Any]] = dict(EARLY_4M30_RULE_STATS)
        self.holdout_warnings: list[str] = list(hg.holdout_warnings)
        self.holdout_evaluated_at: Optional[str] = hg.evaluated_at
        self.holdout_summary: dict[str, Any] = dict(hg.summary)

        self._running = False
        self._started_mono = time.monotonic()
        self._loop_task: Optional[asyncio.Task[Any]] = None
        self._cloud_sync_task: Optional[asyncio.Task[Any]] = None
        self._last_cloud_sync_mono: float = 0.0
        self._lock = asyncio.Lock()

        self._ws_clients = self.broadcaster.clients
        self._latest_payload: Optional[LiveDashboardPayload] = None
        self._emitted_keys: set[tuple[int, str]] = set()
        self._forward_captured: set[tuple[int, str]] = set()
        self._ai_window_state = self.pipeline.ai_window_state
        self._ai_lock_meta = self.pipeline.ai_lock_meta
        self._ai_live_gate = self.pipeline.ai_live_gate
        self._last_round_order: dict[int, SizedOrder] = {}
        self._alert_seq: int = 0
        self._alert_keys: set[tuple[int, str]] = set()
        self._recent_alerts: list[AlertEvent] = []
        self.boot_id: str = uuid.uuid4().hex[:8]
        self._last_market_tick_saved_sec: int = 0

        self.lan_urls, self.primary_lan_url = build_lan_urls(self.settings.port)

    def _now_ms(self) -> int:
        return int(self._now_fn()) if self._now_fn is not None else int(time.time() * 1000)

    async def _on_round_settled(
        self, epoch: int, outcome: Literal["UP", "DOWN"], _graded: Any = None
    ) -> None:
        signals = await self.db.get_signals_for_epoch(epoch)
        any_graded = False
        for sig in signals:
            if sig.get("action") not in ("BUY_UP", "BUY_DOWN"):
                continue
            mode = str(sig.get("mode", "GLOBAL"))
            stake = float(sig.get("stake_usdt", 0.0))
            price = float(sig.get("target_price") or sig.get("max_share_price") or 0.5)
            sig_outcome: Literal["WIN", "LOSS"] = (
                "WIN" if sig.get("direction") == outcome else "LOSS"
            )
            self.risk_manager.record_settlement(
                stake_usdt=stake,
                entry_price=price,
                outcome=sig_outcome,
                fee_rate=self.signal_engine.fee_config.fee_rate,
                mode=mode,
            )
            any_graded = True
        if any_graded:
            await self.db.save_risk_state(self.risk_manager.state, updated_at_ms=self._now_ms())

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._started_mono = time.monotonic()
        await self.db.initialize()
        saved_risk = await self.db.load_risk_state()
        if saved_risk is not None:
            self.risk_manager.state = saved_risk
            if saved_risk.last_signal_epoch is not None:
                prev_sigs = await self.db.get_signals_for_epoch(saved_risk.last_signal_epoch)
                for sig in prev_sigs:
                    if sig.get("action") in ("BUY_UP", "BUY_DOWN"):
                        self._emitted_keys.add(
                            (int(saved_risk.last_signal_epoch), str(sig.get("mode", "")), str(sig.get("direction", "")))
                        )
                        stake_val = float(sig.get("stake_usdt") or 0.0)
                        shares_val = float(sig.get("shares") or 0.0)
                        if stake_val > 0.0:
                            self._last_round_order[int(saved_risk.last_signal_epoch)] = SizedOrder(
                                approved=True,
                                stake_usdt=stake_val,
                                shares=shares_val,
                                kelly_full=0.0,
                                kelly_applied=0.0,
                                potential_payout_usdt=round(shares_val, 2),
                                potential_profit_usdt=round(shares_val - stake_val, 2),
                            )

        if self.enable_live_feeds:
            await self.binance_feed.start()
            await self.poly_feed.start()
            if self.gemini_intel.should_refresh(force=False):
                self._schedule_gemini_intel_refresh(force=False)
        else:
            start_fn = getattr(self.binance_feed, "start", None)
            if callable(start_fn) and inspect.iscoroutinefunction(start_fn):
                if getattr(self.binance_feed, "auto_start_in_offline_mode", False):
                    await start_fn()

        try:
            ta_cfg = self.settings.trading_agents
            if bool(getattr(ta_cfg, "legacy_council_enabled", False)) and bool(ta_cfg.enabled):
                await self.recompute_now(
                    broadcast=False, _allow_ta_schedule=False, _capture_forward=False
                )
                if self.pipeline.last_ta_ctx is not None:
                    await self.trading_agents_bridge.evaluate_async(
                        self.pipeline.last_ta_ctx, force=True
                    )
            await self.recompute_now(broadcast=False)
        except Exception as exc:
            logger.warning("Initial recompute warning: %s", exc)

        self._loop_task = asyncio.create_task(self._tick_loop(), name="sniper-1hz-loop")

    async def stop(self) -> None:
        self._running = False
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        if self._intel_bg_task is not None and not self._intel_bg_task.done():
            self._intel_bg_task.cancel()
            try:
                await self._intel_bg_task
            except asyncio.CancelledError:
                pass
            self._intel_bg_task = None
        try:
            await self.db.save_risk_state(self.risk_manager.state, updated_at_ms=self._now_ms())
        except Exception as exc:
            logger.warning("Failed to persist RiskState on shutdown: %s", exc)
        if self._cloud_sync_task is not None and not self._cloud_sync_task.done():
            self._cloud_sync_task.cancel()
            try:
                await self._cloud_sync_task
            except asyncio.CancelledError:
                pass
            self._cloud_sync_task = None
        if self.enable_live_feeds and is_cloud_sync_enabled():
            try:
                await asyncio.to_thread(push_snapshot_to_postgres, self.db.db_path)
            except Exception as exc:
                logger.warning("Final Postgres cloud backup warning: %s", exc)
        try:
            await self.binance_feed.stop()
        except Exception:
            pass
        try:
            await self.poly_feed.stop()
        except Exception:
            pass
        try:
            await self.trading_agents_bridge.aclose()
        except Exception:
            pass
        close_gemini = getattr(self.gemini_intel, "aclose", None)
        if callable(close_gemini):
            await close_gemini()
        await self.db.close()

    async def _tick_loop(self) -> None:
        last_epoch = current_epoch_from_ts(self._now_ms() / 1000.0)
        while self._running:
            now_ms = self._now_ms()
            rem_to_rollover_ms = 300_000 - (now_ms % 300_000)
            since_rollover_ms = now_ms % 300_000
            # Poll every 50ms around 5m rollover (-1.5s to +0.5s) for <100ms @5:00 signal lock
            sleep_sec = 0.05 if (rem_to_rollover_ms <= 1500 or since_rollover_ms <= 500) else 1.0
            await asyncio.sleep(sleep_sec)
            if not self._running:
                break
            try:
                cur_ms = self._now_ms()
                cur_epoch = current_epoch_from_ts(cur_ms / 1000.0)
                if cur_epoch != last_epoch or sleep_sec >= 1.0 or (cur_ms % 1000) < 100:
                    last_epoch = cur_epoch
                    if (
                        self.enable_live_feeds
                        and self.pipeline.macro_guard.needs_background_refresh(cur_ms)
                        and self.gemini_intel.should_refresh(force=False)
                    ):
                        self._schedule_gemini_intel_refresh(force=False)
                    await self.recompute_now(broadcast=True)
                    if self.enable_live_feeds and is_cloud_sync_enabled():
                        now_m = time.monotonic()
                        if (now_m - self._last_cloud_sync_mono) >= 180.0:
                            self.schedule_cloud_backup()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("LiveRunner tick error: %s", exc)

    def _get_binance_snapshot(self) -> BinanceSnapshot:
        fn = self.binance_feed.get_snapshot
        try:
            if "now_ms" in inspect.signature(fn).parameters:
                return fn(now_ms=self._now_ms())
        except (TypeError, ValueError):
            pass
        return fn()

    def _get_poly_snapshot(
        self, epoch: int, synthetic_fair_up: Optional[float] = None
    ) -> PolymarketSnapshot:
        fn = self.poly_feed.get_snapshot
        try:
            sig = inspect.signature(fn)
            kwargs: dict[str, Any] = {}
            if "now_ms" in sig.parameters:
                kwargs["now_ms"] = self._now_ms()
            if "synthetic_fair_up" in sig.parameters and synthetic_fair_up is not None:
                kwargs["synthetic_fair_up"] = synthetic_fair_up
            return fn(epoch, **kwargs)
        except (TypeError, ValueError):
            return fn(epoch)

    def _effective_early_eligible_rules(self) -> list[str]:
        return (
            [r for r in self.early_4m30_eligible_rules if r.startswith("SNIPER_4M30_")]
            if self.early_4m30_enabled
            else []
        )

    def _compute_early_4m30(
        self,
        ts_ms: int,
        tau_sec: float,
        active_strike: float,
        b_snap: BinanceSnapshot,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: PolymarketSnapshot,
    ) -> Optional[Early4m30ScanResult]:
        return self.pipeline.compute_early_4m30(
            early_4m30_enabled=self.early_4m30_enabled,
            eligible_rules=self._effective_early_eligible_rules(),
            binance_feed=self.binance_feed,
            ts_ms=ts_ms,
            tau_sec=tau_sec,
            active_strike=active_strike,
            b_snap=b_snap,
            fv=fv,
            probs=probs,
            poly=poly,
        )

    def _scan_patterns_cached(
        self,
        epoch: int,
        ts_ms: int,
        tau_sec: float,
        active_strike: float,
        b_snap: BinanceSnapshot,
        fv: FeatureVector,
    ) -> PatternScanResult:
        return self.pipeline.scan_patterns_cached(
            epoch=epoch,
            ts_ms=ts_ms,
            tau_sec=tau_sec,
            active_strike=active_strike,
            b_snap=b_snap,
            fv=fv,
            settlement_venue=self.settlement_venue,
        )

    def _build_mode_status(
        self,
        mode: Literal["MODE_A_SNIPER", "MODE_B_REVERSAL", "MODE_C_EARLY"],
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: PolymarketSnapshot,
        live_ob: bool,
        live_lead_lag: Optional[bool] = None,
        mode_enabled: bool = True,
    ) -> ModeStatus:
        return build_mode_status(
            self.signal_engine,
            self.profile,
            mode,
            fv,
            probs,
            poly,
            live_ob,
            live_lead_lag=live_lead_lag,
            mode_enabled=mode_enabled,
        )

    def _evaluate_ai_window_lock(self, **kwargs: Any) -> dict[str, Any]:
        return self.pipeline.evaluate_ai_window_lock(**kwargs)

    def _collect_entry_alert_candidates(
        self,
        epoch: int,
        tau_sec: float,
        early_signal: Optional[Any],
        post_round_signal: Optional[Any],
        mode_a_status: ModeStatus,
        mode_b_status: ModeStatus,
        mode_c_status: ModeStatus,
        trading_agents: Optional[TradingAgentsEvaluation],
        current_pred: Optional[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return self.pipeline.collect_entry_alert_candidates(
            epoch=epoch,
            tau_sec=tau_sec,
            early_4m30_enabled=self.early_4m30_enabled,
            early_4m30_lock_alert_enabled=self.early_4m30_lock_alert_enabled,
            post_round_enabled=self.post_round_enabled,
            intra_counter_trend_enabled=self.intra_counter_trend_enabled,
            early_signal=early_signal,
            post_round_signal=post_round_signal,
            pre_open_signal=None,
            trading_agents=trading_agents,
            current_pred=current_pred,
            alert_keys=self._alert_keys,
            settlement_venue=self.settlement_venue,
        )

    def _effective_holdout_warnings(self) -> list[str]:
        warnings = list(self.holdout_warnings)
        if not self.mode_a_enabled and not any("mode a" in w.lower() for w in warnings):
            warnings.append("Mode A tạm khóa (R4 Holdout Guard)")
        elif self.mode_a_enabled and not self.settings.holdout_guard.mode_a_enabled:
            ovr_a = "AUDIT OVERRIDE: Mode A đang được bật thủ công bất chấp cảnh báo R4 (Holdout EV <= 0)."
            if ovr_a not in warnings:
                warnings.append(ovr_a)
        if not self.mode_b_enabled and not any("mode b" in w.lower() for w in warnings):
            warnings.append("Mode B tạm khóa (R4 Holdout Guard)")
        elif self.mode_b_enabled and not self.settings.holdout_guard.mode_b_enabled:
            ovr_b = "AUDIT OVERRIDE: Mode B đang được bật thủ công bất chấp cảnh báo R4 (Holdout EV < 0)."
            if ovr_b not in warnings:
                warnings.append(ovr_b)
        if not self.mode_c_enabled and not any("mode c" in w.lower() for w in warnings):
            warnings.append("Mode C (4p–3p30) tạm khóa (R4 Holdout Guard)")
        elif self.mode_c_enabled and not self.settings.holdout_guard.mode_c_enabled:
            ovr_c = "AUDIT OVERRIDE: Mode C (4p–3p30) đang được bật thủ công bất chấp cảnh báo R4 (Holdout EV <= 0)."
            if ovr_c not in warnings:
                warnings.append(ovr_c)
        eligible_now = self._effective_early_eligible_rules()
        if eligible_now:
            msg_e = f"@4p–3p30s R4: chỉ {', '.join(eligible_now)} được báo tự động."
        elif self.early_4m30_enabled:
            msg_e = "@4p–3p30s: chỉ SNIPER_4M30 hợp lệ theo Empirical Bayes (R4)."
        else:
            msg_e = "@4p–3p30s sniper đang TẮT thủ công."
        if msg_e not in warnings:
            warnings.append(msg_e)
        return warnings

    async def _capture_forward_prediction(
        self,
        epoch: int,
        ts_ms: int,
        strike_state: StrikeState,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: PolymarketSnapshot,
        mode_a_status: ModeStatus,
        mode_b_status: ModeStatus,
        mode_c_status: Optional[ModeStatus] = None,
        pattern_scan: Optional[PatternScanResult] = None,
        trading_agents: Optional[TradingAgentsEvaluation] = None,
        early_4m30: Optional[Early4m30ScanResult] = None,
        binance: Optional[BinanceSnapshot] = None,
    ) -> None:
        tau_sec = float(strike_state.tau_sec)
        active_strike = strike_state.active_strike
        fields: dict[str, Any] = {
            "round_start_ms": strike_state.round_start_ms,
            "round_end_ms": strike_state.round_end_ms,
        }
        changed = False
        if (epoch, "init") not in self._forward_captured:
            self._forward_captured.add((epoch, "init"))
            changed = True

        active_hold: Optional[dict[str, Any]] = None
        windows = (
            ("240", "@4p–3p30", 240.0, 210.0, 212.5, 0.66),
            ("180", "@3:00", 180.0, 165.0, 167.0, 0.72),
            ("60", "@1:00", 60.0, 45.0, 47.0, 0.75),
        )
        for key, win_label, tau_hi, tau_lo, deadline_sec, conf_thresh in windows:
            if (epoch, key) in self._forward_captured or not (tau_lo <= tau_sec <= tau_hi):
                continue
            res = self.pipeline.evaluate_ai_window_lock(
                epoch=epoch,
                key=key,
                tau_sec=tau_sec,
                tau_hi=tau_hi,
                tau_lo=tau_lo,
                deadline_sec=deadline_sec,
                conf_thresh=conf_thresh,
                fv=fv,
                probs=probs,
                pattern_scan=pattern_scan,
                trading_agents=trading_agents,
                early_4m30=early_4m30,
                poly=poly,
                binance=binance,
            )
            if res["should_lock"]:
                self._forward_captured.add((epoch, key))
                locked_dir = str(res["dir"])
                locked_p_up = float(res["p_up"])
                self.pipeline.ai_lock_meta[(epoch, key)] = {
                    "mode": str(res["mode"]),
                    "skipped": False,
                    "tau": round(tau_sec, 1),
                    "counter_chart": bool(locked_dir != probs.chart_dir),
                    "low_conviction": bool(res.get("low_conviction", False)),
                    "high_conviction": bool(res.get("high_conviction", False)),
                    "thin_margin_warning": bool(res.get("thin_margin_warning", False)),
                    "min_payout_ratio": res.get("min_payout_ratio"),
                    "p_max_entry": res.get("p_max_entry"),
                    "early_verdict": res.get("early_verdict"),
                    "conf": float(res.get("conf", 0.5)),
                    "intervention_action": str(res.get("intervention_action", "NEUTRAL")),
                    "intervention_reason_vi": str(res.get("intervention_reason_vi", "")),
                    "ta_rating": trading_agents.rating if trading_agents else None,
                    "ta_trader_action": trading_agents.trader_action if trading_agents else None,
                }
                if key == "240":
                    fields.update(
                        {
                            "strike_240": float(active_strike) if active_strike is not None else None,
                            "pred_dir_240": locked_dir,
                            "p_up_240": locked_p_up,
                            "tau_240": round(tau_sec, 2),
                            "ts_240": ts_ms,
                            "lock_mode_240": str(res["mode"]),
                            "poly_up_ask_240": float(poly.up_best_ask) if poly.up_best_ask is not None else None,
                            "poly_down_ask_240": float(poly.down_best_ask) if poly.down_best_ask is not None else None,
                        }
                    )
                elif key == "180":
                    fields.update(
                        {
                            "strike_180": float(active_strike) if active_strike is not None else None,
                            "pred_dir_180": locked_dir,
                            "p_up_180": locked_p_up,
                            "tau_180": round(tau_sec, 2),
                            "ts_180": ts_ms,
                            "lock_mode_180": str(res["mode"]),
                        }
                    )
                else:
                    fields.update(
                        {
                            "strike_60": float(active_strike) if active_strike is not None else None,
                            "pred_dir_60": locked_dir,
                            "p_up_60": locked_p_up,
                            "tau_60": round(tau_sec, 2),
                            "ts_60": ts_ms,
                            "poly_up_ask_60": float(poly.up_best_ask) if poly.up_best_ask is not None else None,
                            "poly_down_ask_60": float(poly.down_best_ask) if poly.down_best_ask is not None else None,
                        }
                    )
                changed = True
            elif res.get("terminal_skip"):
                self._forward_captured.add((epoch, key))
                skip_mode = str(res["mode"])
                self.pipeline.ai_lock_meta[(epoch, key)] = {
                    "mode": skip_mode,
                    "skipped": True,
                    "tau": round(tau_sec, 1),
                    "counter_chart": False,
                    "low_conviction": True,
                    "high_conviction": False,
                    "thin_margin_warning": bool(res.get("thin_margin_warning", False)),
                    "early_verdict": res.get("early_verdict"),
                    "conf": float(res.get("conf", 0.5)),
                    "intervention_action": str(res.get("intervention_action", skip_mode)),
                    "intervention_reason_vi": str(res.get("intervention_reason_vi", "")),
                    "ta_rating": trading_agents.rating if trading_agents else None,
                    "ta_trader_action": trading_agents.trader_action if trading_agents else None,
                }
                if key == "240":
                    fields.update(
                        {
                            "strike_240": float(active_strike) if active_strike is not None else None,
                            "pred_dir_240": None,
                            "p_up_240": float(res["p_up"]),
                            "tau_240": round(tau_sec, 2),
                            "ts_240": ts_ms,
                            "lock_mode_240": skip_mode,
                        }
                    )
                elif key == "180":
                    fields.update(
                        {
                            "strike_180": float(active_strike) if active_strike is not None else None,
                            "pred_dir_180": None,
                            "p_up_180": float(res["p_up"]),
                            "tau_180": round(tau_sec, 2),
                            "ts_180": ts_ms,
                            "lock_mode_180": skip_mode,
                        }
                    )
                changed = True
            else:
                active_hold = {
                    "window_key": key,
                    "window_label": win_label,
                    "cand_dir": str(res["dir"]),
                    "mode": str(res["mode"]),
                    "conf": float(res["conf"]),
                    "rem_sec": float(res["rem_sec"]),
                    "hold_reason_vi": str(res["hold_reason_vi"]),
                }
            break

        if active_hold is not None:
            self.pipeline.ai_live_gate[epoch] = active_hold
        else:
            self.pipeline.ai_live_gate.pop(epoch, None)

        if (epoch, "signal") not in self._forward_captured:
            sig_mode, sig_dir = None, None
            if mode_a_status.triggered:
                sig_mode, sig_dir = "A", str(mode_a_status.direction)
            elif mode_c_status is not None and mode_c_status.triggered:
                sig_mode, sig_dir = "C", str(mode_c_status.direction)
            elif mode_b_status.triggered:
                sig_mode, sig_dir = "B", str(mode_b_status.direction)
            if sig_mode is not None and sig_dir in ("UP", "DOWN"):
                self._forward_captured.add((epoch, "signal"))
                fields.update({"had_signal": 1, "signal_mode": sig_mode, "signal_dir": sig_dir})
                changed = True

        if changed:
            await self.db.upsert_prediction(epoch, **fields)
            if len(self._forward_captured) > 400:
                self._forward_captured = {(e, k) for (e, k) in self._forward_captured if e >= epoch - 20}
            if len(self.pipeline.ai_window_state) > 400:
                self.pipeline.ai_window_state = {k: v for k, v in self.pipeline.ai_window_state.items() if k[0] >= epoch - 20}
            if len(self.pipeline.ai_lock_meta) > 400:
                self.pipeline.ai_lock_meta = {k: v for k, v in self.pipeline.ai_lock_meta.items() if k[0] >= epoch - 20}
            if len(self.pipeline.ai_live_gate) > 64:
                self.pipeline.ai_live_gate = {e: v for e, v in self.pipeline.ai_live_gate.items() if e >= epoch - 20}

    async def _settle_pending_forward_rounds(self, current_epoch: int) -> None:
        unsettled_preds = await self.db.list_unsettled_predictions(before_epoch=current_epoch)
        unsettled_trades = await self.db.list_unsettled_trade_epochs(before_epoch=current_epoch)
        candidate_epochs = sorted({int(r["epoch"]) for r in unsettled_preds} | set(unsettled_trades))
        fee_rate = self.signal_engine.fee_config.fee_rate
        settled_any = False
        for ep in candidate_epochs:
            row = await self.db.get_round(ep)
            if row and row.get("status") == "SETTLED" and row.get("outcome") in ("UP", "DOWN"):
                final_px = row.get("final_price")
                await self.db.settle_forward_round(
                    epoch=ep,
                    final_price=float(final_px) if final_px is not None else None,
                    outcome=row["outcome"],
                    fee_rate=fee_rate,
                )
                settled_any = True
        if settled_any and self.enable_live_feeds and is_cloud_sync_enabled():
            self.schedule_cloud_backup()

    def schedule_cloud_backup(self) -> None:
        if not is_cloud_sync_enabled():
            return
        if self._cloud_sync_task is not None and not self._cloud_sync_task.done():
            return
        self._last_cloud_sync_mono = time.monotonic()

        async def _run_sync() -> None:
            try:
                await asyncio.to_thread(push_snapshot_to_postgres, self.db.db_path)
            except Exception as exc:
                logger.warning("Background cloud backup error: %s", exc)

        self._cloud_sync_task = asyncio.create_task(_run_sync(), name="cloud-db-sync")

    def _emit_alerts(
        self, epoch: int, ts_ms: int, candidates: list[dict[str, Any]]
    ) -> list[AlertEvent]:
        emitted: list[AlertEvent] = []
        ordered = sorted(candidates, key=lambda c: ALERT_TIER_PRIORITY.get(str(c.get("tier")), 9))
        for cand in ordered:
            key = str(cand["alert_key"])
            if (epoch, key) in self._alert_keys:
                continue
            self._alert_keys.add((epoch, key))
            emitted.append(self._make_alert_event(epoch, ts_ms, cand))
        if emitted:
            self._alert_keys = {k for k in self._alert_keys if k[0] >= epoch - 3600}
        return emitted

    def _make_alert_event(self, epoch: int, ts_ms: int, cand: dict[str, Any]) -> AlertEvent:
        tier = str(cand.get("tier", "MODE_SIGNAL"))
        direction = str(cand.get("direction", "NONE"))
        p_max = cand.get("max_share_price")
        min_net = cand.get("min_net_payout_ratio")
        if min_net is None and p_max is not None and p_max > 0:
            min_net = implied_prob_to_net_payout_ratio(float(p_max))
        self._alert_seq += 1
        ev = AlertEvent(
            id=self._alert_seq,
            alert_seq=self._alert_seq,
            boot_id=self.boot_id,
            epoch=epoch,
            ts_ms=ts_ms,
            alert_key=str(cand["alert_key"]),
            alert_tier=tier,  # type: ignore[arg-type]
            window_label=_TIER_WINDOW_LABEL.get(tier, ""),
            rule_id=str(cand.get("rule_id", "")),
            mode=str(cand.get("mode", tier)),
            action=str(cand.get("action", "WAIT")),
            direction=direction,
            grade=str(cand.get("grade", "A")),
            model_prob=round(float(cand.get("model_prob") or 0.5), 4),
            target_share_ask=cand.get("target_share_ask"),
            max_share_price=p_max,
            potential_multiplier=cand.get("potential_multiplier"),
            min_payout_multiplier=cand.get("min_payout_multiplier"),
            min_net_payout_ratio=min_net,
            implied_binance_prob=cand.get("implied_binance_prob"),
            true_edge=cand.get("true_edge"),
            stake_usdt=float(cand.get("stake_usdt") or 0.0),
            shares=float(cand.get("shares") or 0.0),
            title_vi=str(cand.get("summary_vi", "")),
            voice_vi=build_alert_voice_vi(
                tier,
                direction,
                p_max,
                rule_id=str(cand.get("rule_id", "")),
                min_net_payout_ratio=min_net,
            ),
            sound=_TIER_SOUND.get(tier, "chime"),
            priority=ALERT_TIER_PRIORITY.get(tier, 9),
            auto_signal_eligible=bool(cand.get("auto_signal_eligible", False)),
            r4_gated=bool(cand.get("r4_gated", True)),
            is_test=bool(cand.get("is_test", False)),
            summary_vi=str(cand.get("summary_vi", "")),
            summary_en=str(cand.get("summary_en", "")),
        )
        self._recent_alerts.append(ev)
        if len(self._recent_alerts) > 50:
            self._recent_alerts = self._recent_alerts[-50:]
        return ev

    async def recompute_now(
        self,
        broadcast: bool = True,
        _allow_ta_schedule: bool = True,
        _capture_forward: bool = True,
    ) -> LiveDashboardPayload:
        async with self._lock:
            ts_ms = self._now_ms()
            now_sec = ts_ms / 1000.0
            epoch = current_epoch_from_ts(now_sec)

            b_snap = self._get_binance_snapshot()
            p_prelim = self._get_poly_snapshot(epoch)
            strike_state = await self.round_sync.tick(b_snap, p_prelim, now_ms=ts_ms)
            active_strike = (
                strike_state.active_strike
                or b_snap.binance_index
                or b_snap.spot_price
                or 0.0
            )

            fv = self.extractor.compute(b_snap, active_strike, now_sec)
            probs = self.prob_model.predict(fv)
            p_snap = self._get_poly_snapshot(epoch, synthetic_fair_up=probs.p_phys_up)

            depth_age_fn = getattr(self.binance_feed, "spot_depth_age_ms", None)
            spot_depth_age_ms = int(depth_age_fn(now_ms=ts_ms)) if callable(depth_age_fn) else b_snap.feed_age_ms
            fut_agg_fn = getattr(self.binance_feed, "fut_agg_age_ms", None)
            fut_agg_age_ms = int(fut_agg_fn(now_ms=ts_ms)) if callable(fut_agg_fn) else b_snap.feed_age_ms
            staleness_limit = self.settings.risk.feed_staleness_ms
            live_ob = b_snap.spot_connected and (spot_depth_age_ms < staleness_limit)
            live_lead_lag = b_snap.spot_connected and b_snap.futures_connected and (fut_agg_age_ms < staleness_limit)

            holdout_warnings = self._effective_holdout_warnings()
            holdout_guard = HoldoutGuardStatus(
                mode_a_enabled=self.mode_a_enabled,
                mode_b_enabled=self.mode_b_enabled,
                mode_c_enabled=self.mode_c_enabled,
                post_round_enabled=self.post_round_enabled,
                intra_counter_trend_enabled=self.intra_counter_trend_enabled,
                early_4m30_enabled=self.early_4m30_enabled,
                early_4m30_verdict=self.early_4m30_verdict,
                early_4m30_eligible_rules=self._effective_early_eligible_rules(),
                early_4m30_lock_alert_enabled=bool(self.early_4m30_enabled and self.early_4m30_lock_alert_enabled),
                warnings=holdout_warnings,
                evaluated_at=self.holdout_evaluated_at,
                summary=self.holdout_summary,
            )

            pattern_scan = self.pipeline.scan_patterns_cached(
                epoch=epoch,
                ts_ms=ts_ms,
                tau_sec=float(strike_state.tau_sec),
                active_strike=active_strike,
                b_snap=b_snap,
                fv=fv,
                settlement_venue=self.settlement_venue,
            )
            pre_open_signal = self.pipeline.evaluate_pre_open(
                post_round_enabled=self.post_round_enabled,
                b_snap=b_snap,
                ts_ms=ts_ms,
                tau_sec=float(strike_state.tau_sec),
                settlement_venue=self.settlement_venue,
            )
            early_4m30 = self._compute_early_4m30(
                ts_ms=ts_ms,
                tau_sec=float(strike_state.tau_sec),
                active_strike=active_strike,
                b_snap=b_snap,
                fv=fv,
                probs=probs,
                poly=p_snap,
            )
            ta_stage = self.pipeline.stage_key(float(strike_state.tau_sec), pattern_scan, probs, early_4m30)
            ta_ctx = self.pipeline.build_ta_ctx(
                epoch=epoch,
                tau_sec=float(strike_state.tau_sec),
                stage_key=ta_stage,
                binance=b_snap,
                fv=fv,
                probs=probs,
                poly=p_snap,
                pattern_scan=pattern_scan,
                holdout_guard=holdout_guard,
                early_4m30=early_4m30,
            )
            self.pipeline.last_ta_ctx = ta_ctx
            ta_eval, macro_state = self.pipeline.evaluate_macro_or_legacy(
                ta_ctx=ta_ctx,
                fv=fv,
                ts_ms=ts_ms,
                allow_ta_schedule=_allow_ta_schedule,
            )

            post_round_signal = self.signal_engine.build_post_round_signal(
                fv=fv,
                probs=probs,
                poly=p_snap,
                pattern_scan=pattern_scan,
                trading_agents=ta_eval,
                post_round_enabled=self.post_round_enabled,
                intra_counter_trend_enabled=self.intra_counter_trend_enabled,
            )
            early_4m30_signal = self.signal_engine.build_early_4m30_signal(
                fv=fv,
                scan=early_4m30,
                trading_agents=ta_eval,
                early_enabled=self.early_4m30_enabled,
                eligible_rules=self._effective_early_eligible_rules(),
                rule_stats=self.early_4m30_rule_stats,
                poly=p_snap,
            )

            decision = self.signal_engine.evaluate(
                fv,
                probs,
                p_snap,
                self.risk_manager.state,
                profile_name=self.profile,
                live_orderbook_available=live_ob,
                live_lead_lag_available=live_lead_lag,
                mode_a_enabled=self.mode_a_enabled,
                mode_b_enabled=self.mode_b_enabled,
                mode_c_enabled=self.mode_c_enabled,
                holdout_warnings=holdout_warnings,
            )

            mode_a_status = build_mode_status(self.signal_engine, self.profile, "MODE_A_SNIPER", fv, probs, p_snap, live_ob, mode_enabled=self.mode_a_enabled)
            mode_b_status = build_mode_status(self.signal_engine, self.profile, "MODE_B_REVERSAL", fv, probs, p_snap, live_ob, live_lead_lag=live_lead_lag, mode_enabled=self.mode_b_enabled)
            mode_c_status = build_mode_status(self.signal_engine, self.profile, "MODE_C_EARLY", fv, probs, p_snap, live_ob, mode_enabled=self.mode_c_enabled)

            prev_risk_state = self.risk_manager.state
            effective_feed_age_ms = (
                max(b_snap.feed_age_ms, p_snap.feed_age_ms)
                if p_snap.status in ("ACTIVE", "DEGRADED")
                else b_snap.feed_age_ms
            )
            order = self.risk_manager.size_trade(
                decision,
                feed_age_ms=effective_feed_age_ms,
                now_ms=ts_ms,
                sigma_1m_bps=fv.sigma_1m * 10000.0,
                vol_ratio=fv.vol_ratio,
                macro_size_multiplier=macro_state.size_multiplier,
            )

            alert_candidates: list[dict[str, Any]] = []
            emit_key = (epoch, decision.mode)
            if (
                _capture_forward
                and decision.action in ("BUY_UP", "BUY_DOWN")
                and order.approved
                and emit_key not in self._emitted_keys
            ):
                self.risk_manager.record_signal_emitted(epoch)
                await self.db.record_signal(epoch, decision, probs, order)
                self._emitted_keys.add(emit_key)
                self._last_round_order[epoch] = order
                self._emitted_keys = {k for k in self._emitted_keys if k[0] >= epoch - 3600}
                self._last_round_order = {k: v for k, v in self._last_round_order.items() if k >= epoch - 3600}
                alert_candidates.append(
                    {
                        "alert_key": f"{decision.mode}_SIGNAL",
                        "tier": "PRIORITY_4M30" if decision.mode == "MODE_C_EARLY" else "MODE_SIGNAL",
                        "rule_id": decision.mode,
                        "mode": decision.mode,
                        "action": decision.action,
                        "direction": decision.direction,
                        "grade": decision.grade,
                        "model_prob": decision.model_prob,
                        "target_share_ask": decision.target_share_ask,
                        "max_share_price": decision.max_share_price,
                        "potential_multiplier": decision.potential_multiplier,
                        "min_payout_multiplier": decision.min_payout_multiplier,
                        "min_net_payout_ratio": decision.min_net_payout_ratio,
                        "implied_binance_prob": decision.implied_binance_prob,
                        "true_edge": decision.true_edge,
                        "stake_usdt": order.stake_usdt,
                        "shares": order.shares,
                        "auto_signal_eligible": True,
                        "r4_gated": False,
                        "summary_vi": decision.summary_vi,
                        "summary_en": decision.summary_en,
                    }
                )

            if _capture_forward and self.risk_manager.state != prev_risk_state:
                try:
                    await self.db.save_risk_state(self.risk_manager.state, updated_at_ms=ts_ms)
                except Exception as exc:
                    logger.warning("Failed to persist updated RiskState: %s", exc)

            display_order = order
            if not order.approved and order.block_reason == "Max signals per round reached" and epoch in self._last_round_order:
                display_order = self._last_round_order[epoch]

            now_int_sec = int(now_sec)
            if _capture_forward and b_snap.spot_price > 0 and now_int_sec - self._last_market_tick_saved_sec >= 5:
                self._last_market_tick_saved_sec = now_int_sec
                try:
                    await self.db.record_market_tick(
                        epoch=epoch,
                        ts_ms=ts_ms,
                        spot_price=b_snap.spot_price,
                        futures_mark=b_snap.futures_mark,
                        up_mid=p_snap.up_mid,
                        down_mid=p_snap.down_mid,
                        p_cal_up=probs.p_cal_up,
                    )
                except Exception:
                    pass

            session_stats = await self.db.get_session_stats()
            recent_signals = await self.db.get_recent_signals(limit=20)
            recent_rounds = await self.db.get_recent_rounds(limit=15)

            if _capture_forward:
                await self._capture_forward_prediction(
                    epoch=epoch,
                    ts_ms=ts_ms,
                    strike_state=strike_state,
                    fv=fv,
                    probs=probs,
                    poly=p_snap,
                    mode_a_status=mode_a_status,
                    mode_b_status=mode_b_status,
                    mode_c_status=mode_c_status,
                    pattern_scan=pattern_scan,
                    trading_agents=ta_eval,
                    early_4m30=early_4m30,
                    binance=b_snap,
                )
                await self._settle_pending_forward_rounds(current_epoch=epoch)
            current_pred = await self.db.get_prediction(epoch)

            emitted_alerts: list[AlertEvent] = []
            if _capture_forward:
                alert_candidates.extend(
                    self.pipeline.collect_entry_alert_candidates(
                        epoch=epoch,
                        tau_sec=float(strike_state.tau_sec),
                        early_4m30_enabled=self.early_4m30_enabled,
                        early_4m30_lock_alert_enabled=self.early_4m30_lock_alert_enabled,
                        post_round_enabled=self.post_round_enabled,
                        intra_counter_trend_enabled=self.intra_counter_trend_enabled,
                        early_signal=early_4m30_signal,
                        post_round_signal=post_round_signal,
                        pre_open_signal=pre_open_signal,
                        trading_agents=ta_eval,
                        current_pred=current_pred,
                        alert_keys=self._alert_keys,
                        settlement_venue=self.settlement_venue,
                    )
                )
                emitted_alerts = self._emit_alerts(epoch, ts_ms, alert_candidates)
            alert_event: Optional[AlertEvent] = emitted_alerts[0] if emitted_alerts else None
            alert_dir = (
                mode_a_status.direction
                if mode_a_status.triggered
                else (mode_c_status.direction if mode_c_status.triggered else (mode_b_status.direction if mode_b_status.triggered else None))
            )
            scan_dir_live = ("UP" if probs.p_cal_up > 0.5 else "DOWN") if abs(probs.p_cal_up - 0.5) > 1e-6 else mode_a_status.candidate_direction
            strike_delta_usd = round(float(fv.spot_price - fv.active_strike), 2) if fv.active_strike > 0 else 0.0
            p_ai_dir = probs.p_cal_up if probs.ai_dir == "UP" else probs.p_cal_down
            ai_dir_vi = "TĂNG" if probs.ai_dir == "UP" else "GIẢM"
            spot_dir_vi = "trên" if fv.z_dist >= 0 else "dưới"

            hold_info = self.pipeline.ai_live_gate.get(epoch)
            p240_dir = current_pred.get("pred_dir_240") if current_pred else None
            p180_dir = current_pred.get("pred_dir_180") if current_pred else None
            p60_dir = current_pred.get("pred_dir_60") if current_pred else None
            ai_locked_dir = alert_dir or p240_dir or p180_dir or p60_dir
            lock_meta_240 = self.pipeline.ai_lock_meta.get((epoch, "240"))
            lock_meta_180 = self.pipeline.ai_lock_meta.get((epoch, "180"))
            lock_meta_60 = self.pipeline.ai_lock_meta.get((epoch, "60"))
            m240 = (lock_meta_240 or {}).get("mode") or (current_pred.get("lock_mode_240") if current_pred else None)
            m180 = (lock_meta_180 or {}).get("mode") or (current_pred.get("lock_mode_180") if current_pred else None)
            skip_modes = ("ABSTAIN_SKIP", "OVERPRICED_SKIP")

            drv_text = " • ".join(probs.drivers_vi) if probs.drivers_vi else "Đang đo Futures/Index & Taker NTVI"
            mu_sign_opposes = (probs.ai_dir == "UP" and probs.mu_drift_z < -0.02) or (probs.ai_dir == "DOWN" and probs.mu_drift_z > 0.02)
            mu_vs_z_note = (
                f"Giá Spot đang cách Strike {fv.z_dist:+.2f}σ ({spot_dir_vi} ${abs(strike_delta_usd):.2f}) áp đảo nhịp hồi ngắn ({probs.mu_drift_z:+.2f}σ)"
                if mu_sign_opposes
                else f"Vị thế {fv.z_dist:+.2f}σ + Xung lực AI {probs.mu_drift_z:+.2f}σ ({drv_text})"
            )
            ta_note = f"MacroGuard: {macro_state.macro_risk} ({macro_state.status})" if not self.settings.trading_agents.legacy_council_enabled else (
                f"TradingAgents: {ta_eval.rating}" if ta_eval is not None else "TradingAgents"
            )
            ai_intervention_reason_vi = ""

            if hold_info is not None:
                ai_lock_status = "HOLDING"
                ai_active_window = hold_info["window_label"]
                ai_intervention_reason_vi = str(hold_info.get("hold_reason_vi") or "")
                ai_status_headline_vi = f"{ai_active_window}: ⏳ AI đang lọc nhiễu ({hold_info['hold_reason_vi']}) — còn {hold_info['rem_sec']:.0f}s"
                ai_status_detail_vi = f"AI giữ chưa chốt để tránh bẫy sát Strike; {ta_note}. {mu_vs_z_note}."
            elif p240_dir in ("UP", "DOWN") or p180_dir in ("UP", "DOWN"):
                ai_lock_status = "LOCKED"
                if p240_dir in ("UP", "DOWN") and m240 not in skip_modes:
                    ai_active_window, lk_dir, lk_pup, lk_meta = "@4p–3p30", p240_dir, current_pred.get("p_up_240"), lock_meta_240
                elif p180_dir in ("UP", "DOWN") and m180 not in skip_modes:
                    ai_active_window, lk_dir, lk_pup, lk_meta = "@3:00", p180_dir, current_pred.get("p_up_180"), lock_meta_180
                else:
                    ai_active_window, lk_dir, lk_pup, lk_meta = "@1:00", p60_dir, current_pred.get("p_up_60"), lock_meta_60
                lk_prob = (float(lk_pup) if lk_dir == "UP" else (1.0 - float(lk_pup))) if lk_pup is not None else p_ai_dir
                lk_dir_vi = "TĂNG" if lk_dir == "UP" else "GIẢM"
                ai_intervention_reason_vi = str((lk_meta or {}).get("intervention_reason_vi") or "")
                if lk_meta and lk_meta.get("mode") == "AI_COUNTER_TREND":
                    ai_status_headline_vi = f"{ai_active_window} Chốt {lk_dir_vi} ({lk_prob * 100:.1f}%) • 🔄 AI Ngược Xu Thế"
                elif ai_active_window == "@4p–3p30":
                    if lk_prob >= 0.85 or (lk_meta and lk_meta.get("thin_margin_warning")):
                        ai_status_headline_vi = f"{ai_active_window} Chốt {lk_dir_vi} ({lk_prob * 100:.1f}%) • ⚡ Đã chạy khá xa — chỉ vào nếu còn ≥ 1.15x"
                    else:
                        ai_status_headline_vi = f"{ai_active_window} Chốt {lk_dir_vi} ({lk_prob * 100:.1f}%) • 🎯 Vào sớm khi Binance trả ≥ 1.20x (0% phí)"
                elif ai_active_window == "@3:00":
                    ai_status_headline_vi = f"{ai_active_window} Chốt {lk_dir_vi} ({lk_prob * 100:.1f}%) • 🎯 Chỉ vào nếu Binance còn trả ≥ 1.20x"
                else:
                    ai_status_headline_vi = f"{ai_active_window} Chốt {lk_dir_vi} • ✅ AI Đã Chốt ({lk_prob * 100:.1f}%)"
                ai_status_detail_vi = f"AI hiện tại: {ai_dir_vi} ({p_ai_dir * 100:.1f}%) • {ta_note} • {mu_vs_z_note}."
            elif m240 in skip_modes:
                ai_lock_status = "SKIPPED"
                ai_active_window = "@3:00" if m180 in skip_modes else "@4p–3p30"
                if m180 in skip_modes:
                    ai_intervention_reason_vi = str((lock_meta_180 or {}).get("intervention_reason_vi") or "")
                    ai_status_headline_vi = (
                        "⛔ BỎ QUA PHIÊN NÀY (Quá đắt / Ăn mỏng — Bảo toàn vốn)"
                        if (m240 == "OVERPRICED_SKIP" or m180 == "OVERPRICED_SKIP")
                        else "⏸ BỎ QUA PHIÊN NÀY (Thị trường Chop/Nhiễu — Bảo toàn vốn)"
                    )
                else:
                    ai_intervention_reason_vi = str((lock_meta_240 or {}).get("intervention_reason_vi") or "")
                    ai_status_headline_vi = (
                        "⛔ @4p–3p30 QUÁ ĐẮT / ĂN MỎNG — BỎ KÈO (Chờ @3:00 nếu hồi giá)"
                        if m240 == "OVERPRICED_SKIP"
                        else "⏸ @4p–3p30 BỎ QUA (Nhiễu/Chop) — Đang chờ xác nhận @3:00"
                    )
                ai_status_detail_vi = f"Không ép kèo để giữ WR thật; {ta_note}. {mu_vs_z_note}."
            else:
                ai_lock_status, ai_active_window = "MONITORING", None
                tau_now = float(strike_state.tau_sec)
                if pre_open_signal.active:
                    ai_status_headline_vi = pre_open_signal.headline_vi
                elif 240.5 <= tau_now <= 250.0 and p_ai_dir >= 0.62:
                    sec_pre = max(1, int(math.ceil(tau_now - 240.0)))
                    ai_status_headline_vi = (
                        f"⏳ CÒN {sec_pre}s TỚI @4:00 — CHUẨN BỊ {ai_dir_vi} ({p_ai_dir * 100:.0f}%) • Kê sẵn Binance (chỉ vào nếu còn ≥ 1.20x)"
                    )
                elif post_round_signal.auto_signal_eligible and post_round_signal.action != "WAIT":
                    ai_intervention_reason_vi = post_round_signal.explanation_vi
                    ai_status_headline_vi = f"@5:00 {post_round_signal.action_label_vi} [{post_round_signal.rule_id}] • {ta_note}"
                elif probs.counter_chart:
                    ai_status_headline_vi = f"⚡ AI Quét Ngược Giá Spot: Nghiêng {ai_dir_vi} ({p_ai_dir * 100:.1f}%) • {ta_note}"
                else:
                    ai_status_headline_vi = f"AI Canh Chốt: {ai_dir_vi} ({p_ai_dir * 100:.1f}%) • {ta_note}"
                ai_status_detail_vi = f"{mu_vs_z_note} • {post_round_signal.action_label_vi}."

            live_forward_info = {
                "epoch": epoch,
                "tau_sec": round(float(strike_state.tau_sec), 1),
                "settlement_venue": self.settlement_venue,
                "market_regime": fv.market_regime,
                "scan_dir": scan_dir_live,
                "price_scan_dir": probs.chart_dir,
                "ai_dir": probs.ai_dir,
                "ai_locked_dir": ai_locked_dir,
                "ai_lock_status": ai_lock_status,
                "ai_active_window": ai_active_window,
                "ai_hold_info": hold_info,
                "ai_status_headline_vi": ai_status_headline_vi,
                "ai_status_detail_vi": ai_status_detail_vi,
                "ai_intervention_reason_vi": ai_intervention_reason_vi,
                "ta_rating": ta_eval.rating if ta_eval else None,
                "ta_trader_action": ta_eval.trader_action if ta_eval else None,
                "ta_intervention_action": ta_eval.intervention_action if ta_eval else None,
                "post_round_action_label_vi": post_round_signal.action_label_vi,
                "post_round_rule_id": post_round_signal.rule_id,
                "z_dist": round(float(fv.z_dist), 3),
                "strike_delta_usd": strike_delta_usd,
                "p_up": round(float(probs.p_cal_up), 4),
                "chart_dir": probs.chart_dir,
                "counter_chart": bool(probs.counter_chart),
                "mu_drift_z": round(float(probs.mu_drift_z), 4),
                "vol_scale": round(float(probs.vol_scale), 3),
                "drivers_vi": list(probs.drivers_vi),
                "model_version": probs.model_version,
                "strike": strike_state.active_strike,
                "spot": b_snap.spot_price,
                "mode_a_triggered": bool(mode_a_status.triggered),
                "mode_b_triggered": bool(mode_b_status.triggered),
                "mode_c_triggered": bool(mode_c_status.triggered),
                "pmax_a": mode_a_status.max_share_price,
                "pmax_b": mode_b_status.max_share_price,
                "pmax_c": mode_c_status.max_share_price,
                "pmax_post_round": post_round_signal.p_max,
                "alert_dir": alert_dir,
                "captured_240": bool(current_pred and current_pred.get("pred_dir_240")),
                "captured_60": bool(current_pred and current_pred.get("pred_dir_60")),
                "captured_180": bool(current_pred and current_pred.get("pred_dir_180")),
                "pred_dir_240": p240_dir,
                "p_up_240": current_pred.get("p_up_240") if current_pred else None,
                "pred_dir_180": p180_dir,
                "p_up_180": current_pred.get("p_up_180") if current_pred else None,
                "pred_dir_60": p60_dir,
                "p_up_60": current_pred.get("p_up_60") if current_pred else None,
                "lock_meta_240": lock_meta_240,
                "lock_meta_180": lock_meta_180,
                "lock_meta_60": lock_meta_60,
                "lock_mode_240": m240,
                "lock_mode_180": m180,
                "early_lock_verdict": early_4m30.lock_verdict if early_4m30 is not None else None,
                "early_p_up_4m30": early_4m30.p_up_4m30 if early_4m30 is not None else None,
                "early_action": early_4m30_signal.action,
                "early_setup_id": early_4m30_signal.setup_id,
                "early_action_label_vi": early_4m30_signal.action_label_vi,
            }
            forward_summary = await self.db.get_forward_summary(
                live_info=live_forward_info,
                limit=320,
                fee_rate=self.signal_engine.fee_config.fee_rate,
            )

            candles_1m = [CandlePoint(open_time_ms=b.open_time_ms, open=b.open, high=b.high, low=b.low, close=b.close, volume=b.volume, is_closed=b.is_closed) for b in b_snap.klines_1m[-45:]]
            candles_5m = [CandlePoint(open_time_ms=b.open_time_ms, open=b.open, high=b.high, low=b.low, close=b.close, volume=b.volume, is_closed=b.is_closed) for b in b_snap.klines_5m[-24:]]

            binance_ok = b_snap.spot_price > 0 and b_snap.feed_age_ms <= 10_000
            binance_degraded = b_snap.feed_age_ms > staleness_limit
            feed_warning = (
                f"Binance feed trễ {b_snap.feed_age_ms}ms (> {staleness_limit}ms)"
                if b_snap.feed_age_ms > staleness_limit
                else (f"Polymarket CLOB trễ {p_snap.feed_age_ms}ms (> {staleness_limit}ms)" if (p_snap.status in ("ACTIVE", "DEGRADED") and p_snap.feed_age_ms > staleness_limit and self.settlement_venue == "POLYMARKET") else None)
            )

            payload = LiveDashboardPayload(
                ts_ms=ts_ms,
                server_time_iso=datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat(),
                epoch=epoch,
                profile=self.profile,
                settlement_venue=self.settlement_venue,
                fee_rate=self.signal_engine.fee_config.fee_rate,
                slippage_buffer=self.signal_engine.fee_config.default_slippage,
                market=MarketSummary(
                    ts_ms=b_snap.ts_ms,
                    spot_price=b_snap.spot_price,
                    futures_mark=b_snap.futures_mark,
                    binance_index=b_snap.binance_index,
                    funding_rate=b_snap.funding_rate,
                    basis_bps=round(b_snap.basis_bps, 2),
                    lead_lag_10s=b_snap.lead_lag_10s,
                    cvd_15s=round(b_snap.cvd_15s, 4),
                    cvd_60s=round(b_snap.cvd_60s, 4),
                    cvd_300s=round(b_snap.cvd_300s, 4),
                    spot_obi5=round(b_snap.spot_obi5, 4),
                    fut_obi5=round(b_snap.fut_obi5, 4),
                    feed_age_ms=b_snap.feed_age_ms,
                    spot_connected=b_snap.spot_connected,
                    futures_connected=b_snap.futures_connected,
                ),
                candles_1m=candles_1m,
                candles_5m=candles_5m,
                polymarket=p_snap,
                strike_state=strike_state,
                features=fv,
                probs=probs,
                decision=decision,
                mode_a_status=mode_a_status,
                mode_b_status=mode_b_status,
                mode_c_status=mode_c_status,
                sized_order=display_order,
                risk_state=self.risk_manager.state,
                session_stats=session_stats,
                recent_signals=recent_signals,
                recent_rounds=recent_rounds,
                feed_health=FeedHealth(
                    binance_ok=binance_ok,
                    binance_degraded=binance_degraded,
                    binance_age_ms=b_snap.feed_age_ms,
                    spot_connected=b_snap.spot_connected,
                    futures_connected=b_snap.futures_connected,
                    polymarket_status=p_snap.status,
                    polymarket_age_ms=p_snap.feed_age_ms,
                    feed_warning=feed_warning,
                    db_ok=True,
                    uptime_sec=round(time.monotonic() - self._started_mono, 1),
                    ws_clients=self.broadcaster.client_count,
                    enable_live_feeds=self.enable_live_feeds,
                ),
                lan_urls=self.lan_urls,
                primary_lan_url=self.primary_lan_url,
                alert_event=alert_event,
                alert_events=emitted_alerts,
                recent_alerts=list(self._recent_alerts[-10:]),
                alert_seq=self._alert_seq,
                boot_id=self.boot_id,
                forward_summary=forward_summary,
                holdout_guard=holdout_guard,
                pattern_scan=pattern_scan,
                post_round_signal=post_round_signal,
                pre_open_signal=pre_open_signal,
                early_4m30=early_4m30,
                early_4m30_signal=early_4m30_signal,
                trading_agents=ta_eval,
                macro_regime=macro_state,
                external_intel=ExternalIntelState(**self.gemini_intel.get_state_dict()),
            )
            self._latest_payload = payload

        if broadcast:
            await self.broadcast(payload)
        return payload

    async def emit_test_alert(
        self, direction: Optional[Literal["UP", "DOWN"]] = None
    ) -> AlertEvent:
        payload = self._latest_payload or await self.recompute_now(broadcast=False)
        if direction not in ("UP", "DOWN"):
            es = payload.early_4m30_signal
            if es is not None and es.direction in ("UP", "DOWN"):
                direction = es.direction  # type: ignore[assignment]
            elif payload.early_4m30 is not None and payload.early_4m30.is_valid:
                direction = payload.early_4m30.direction_4m30
            else:
                direction = payload.probs.ai_dir
        ts_ms = self._now_ms()
        epoch = int(payload.epoch)
        dir_vi = "TĂNG" if direction == "UP" else "GIẢM"
        p_max = payload.early_4m30.p_max_4m30 if payload.early_4m30 is not None else None
        conf = float(payload.early_4m30.confidence_4m30) if payload.early_4m30 is not None else float(max(payload.probs.p_cal_up, payload.probs.p_cal_down))
        async with self._lock:
            ev = self._make_alert_event(
                epoch,
                ts_ms,
                {
                    "alert_key": f"TEST_4M30:{self._alert_seq + 1}",
                    "tier": "TEST",
                    "rule_id": "TEST_4M30",
                    "mode": "TEST_4M30",
                    "action": "BUY_UP" if direction == "UP" else "BUY_DOWN",
                    "direction": direction,
                    "grade": "TEST",
                    "model_prob": conf,
                    "max_share_price": p_max,
                    "auto_signal_eligible": False,
                    "r4_gated": True,
                    "is_test": True,
                    "summary_vi": f"🔔 TEST KÈO 5P @4P–3P30S: VÀO {dir_vi} (âm báo thử, không phải tín hiệu thật)",
                    "summary_en": f"TEST 5m @4:00–3:30 entry alert: {direction} (audio test only)",
                },
            )
            self._alert_keys.add((epoch, ev.alert_key))
            updated = (self._latest_payload or payload).model_copy(
                update={
                    "alert_event": ev,
                    "alert_events": [ev],
                    "recent_alerts": list(self._recent_alerts[-10:]),
                    "alert_seq": self._alert_seq,
                }
            )
            self._latest_payload = updated
        await self.broadcast(updated)
        return ev

    def get_recent_alerts(self, limit: int = 20) -> list[AlertEvent]:
        return list(self._recent_alerts[-max(1, int(limit)):])

    async def evaluate_trading_agents(self, force: bool = True) -> TradingAgentsEvaluation:
        if self._latest_payload is None or self.pipeline.last_ta_ctx is None:
            await self.recompute_now(broadcast=False)
        if self.pipeline.last_ta_ctx is None:
            raise RuntimeError("TradingAgents context unavailable")
        ev = await self.trading_agents_bridge.evaluate_async(self.pipeline.last_ta_ctx, force=force)
        await self.recompute_now(broadcast=True)
        return ev

    def get_gemini_intel_state(self) -> ExternalIntelState:
        return ExternalIntelState(**self.gemini_intel.get_state_dict())

    def _schedule_gemini_intel_refresh(self, force: bool = False) -> None:
        if self._intel_bg_task is not None and not self._intel_bg_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._intel_bg_task = loop.create_task(
            self._run_gemini_intel_bg(force=force), name="gemini-external-intel"
        )

    async def _run_gemini_intel_bg(self, force: bool = False) -> None:
        try:
            await self.refresh_gemini_intel(force=force)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Background Gemini external intel error: %s", exc)

    async def configure_gemini_intel(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        use_for_trading_agents: Optional[bool] = None,
        clear: bool = False,
        fetch_now: bool = True,
    ) -> ExternalIntelState:
        self.gemini_intel.configure(
            api_key=api_key,
            model=model,
            use_for_trading_agents=use_for_trading_agents,
            clear=clear,
        )
        self.trading_agents_bridge.reset_external_client()
        if fetch_now and self.gemini_intel.is_configured():
            return await self.refresh_gemini_intel(force=True)
        await self.recompute_now(broadcast=True)
        return self.get_gemini_intel_state()

    async def refresh_gemini_intel(self, force: bool = True) -> ExternalIntelState:
        spot = (
            float(self._latest_payload.market.spot_price)
            if self._latest_payload is not None and self._latest_payload.market.spot_price > 0
            else 0.0
        )
        await self.gemini_intel.fetch_intel(force=force, spot_price=spot)
        self.trading_agents_bridge.reset_external_client()
        await self.recompute_now(broadcast=True)
        return self.get_gemini_intel_state()

    async def set_manual_strike(
        self,
        price: Optional[float] = None,
        epoch: Optional[int] = None,
        clear: bool = False,
    ) -> LiveDashboardPayload:
        ts_ms = self._now_ms()
        target_epoch = epoch if epoch is not None else current_epoch_from_ts(ts_ms / 1000.0)
        if clear:
            await self.round_sync.clear_manual_strike(target_epoch, now_ms=ts_ms)
        else:
            if price is None or price <= 0:
                raise ValueError("Strike price must be > 0 when clear is false")
            await self.round_sync.set_manual_strike(target_epoch, float(price), now_ms=ts_ms)
        return await self.recompute_now(broadcast=True)

    async def nudge_manual_strike(
        self,
        delta: float,
        epoch: Optional[int] = None,
    ) -> LiveDashboardPayload:
        ts_ms = self._now_ms()
        target_epoch = epoch if epoch is not None else current_epoch_from_ts(ts_ms / 1000.0)
        fallback_px = (
            self._latest_payload.market.binance_index or self._latest_payload.market.spot_price
            if self._latest_payload is not None
            else 0.0
        )
        await self.round_sync.nudge_manual_strike(
            target_epoch, float(delta), now_ms=ts_ms, fallback_price=fallback_px
        )
        return await self.recompute_now(broadcast=True)

    async def update_settings(
        self,
        profile: Optional[Literal["ULTRA_STRICT", "STANDARD"]] = None,
        bankroll_usdt: Optional[float] = None,
        fee_rate: Optional[float] = None,
        slippage_buffer: Optional[float] = None,
        reset_kill_switch: bool = False,
        mode_a_enabled: Optional[bool] = None,
        mode_b_enabled: Optional[bool] = None,
        mode_c_enabled: Optional[bool] = None,
        post_round_enabled: Optional[bool] = None,
        intra_counter_trend_enabled: Optional[bool] = None,
        early_4m30_enabled: Optional[bool] = None,
        settlement_venue: Optional[SettlementVenue] = None,
        legacy_council_enabled: Optional[bool] = None,
        macro_regime_guard_enabled: Optional[bool] = None,
    ) -> LiveDashboardPayload:
        risk_changed = False
        if profile is not None:
            self.profile = profile
        if bankroll_usdt is not None:
            self.risk_manager.set_bankroll(float(bankroll_usdt))
            risk_changed = True
        if fee_rate is not None:
            if not (0.0 <= fee_rate <= 0.25):
                raise ValueError("fee_rate must be between 0.0 and 0.25")
            self.signal_engine.fee_config.fee_rate = float(fee_rate)
            self.round_sync.fee_rate = float(fee_rate)
        if slippage_buffer is not None:
            if not (0.0 <= slippage_buffer <= 0.20):
                raise ValueError("slippage_buffer must be between 0.0 and 0.20")
            self.signal_engine.fee_config.default_slippage = float(slippage_buffer)
        if mode_a_enabled is not None:
            self.mode_a_enabled = bool(mode_a_enabled)
        if mode_b_enabled is not None:
            self.mode_b_enabled = bool(mode_b_enabled)
        if mode_c_enabled is not None:
            self.mode_c_enabled = bool(mode_c_enabled)
        if post_round_enabled is not None:
            self.post_round_enabled = bool(post_round_enabled)
        if intra_counter_trend_enabled is not None:
            self.intra_counter_trend_enabled = bool(intra_counter_trend_enabled)
        if early_4m30_enabled is not None:
            self.early_4m30_enabled = bool(early_4m30_enabled)
        if settlement_venue is not None:
            self.settlement_venue = settlement_venue
            self.settings.settlement_venue = settlement_venue
            self.settings.holdout_guard.settlement_venue = settlement_venue
            self.round_sync.set_settlement_venue(settlement_venue)
        if legacy_council_enabled is not None:
            self.settings.trading_agents.legacy_council_enabled = bool(legacy_council_enabled)
        if macro_regime_guard_enabled is not None:
            self.settings.trading_agents.macro_regime_guard_enabled = bool(macro_regime_guard_enabled)
            self.pipeline.macro_guard.enabled = bool(macro_regime_guard_enabled)
        if reset_kill_switch:
            self.risk_manager.reset_kill_switch()
            risk_changed = True
        if risk_changed:
            await self.db.save_risk_state(self.risk_manager.state, updated_at_ms=self._now_ms())
        return await self.recompute_now(broadcast=True)

    def get_latest_payload(self) -> Optional[LiveDashboardPayload]:
        return self._latest_payload

    async def register_ws(self, ws: WebSocket) -> None:
        await self.broadcaster.register(ws, self._latest_payload)

    def unregister_ws(self, ws: WebSocket) -> None:
        self.broadcaster.unregister(ws)

    async def broadcast(self, payload: LiveDashboardPayload) -> None:
        await self.broadcaster.broadcast(payload)
