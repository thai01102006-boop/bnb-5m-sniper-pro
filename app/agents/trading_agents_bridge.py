from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
import contextvars
from dataclasses import dataclass, replace as dc_replace
from datetime import UTC, datetime, timedelta
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal, Optional

import pandas as pd
try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.runnables import RunnableLambda
    from tradingagents.agents import context as ta_context, schemas as ta_schemas
    from tradingagents.agents.analysts import sentiment_analyst
    from tradingagents.agents.rating import is_review
    from tradingagents.dataflows import router
    from tradingagents.dataflows.date_window import get_current_date
    from tradingagents.dataflows.vendors.yahoo import market as yahoo_market, snapshot as yahoo_snapshot
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph import trading_graph as ta_trading_graph
    _LEGACY_TA_AVAILABLE = True
except ImportError:  # pragma: no cover - slim cloud image without vendor/TradingAgents
    _LEGACY_TA_AVAILABLE = False
    BaseChatModel = object  # type: ignore[assignment,misc]
    AIMessage = BaseMessage = HumanMessage = ToolMessage = Any  # type: ignore[assignment,misc]
    ChatGeneration = ChatResult = RunnableLambda = Any  # type: ignore[assignment,misc]
    ta_context = ta_schemas = sentiment_analyst = router = None  # type: ignore[assignment]
    yahoo_market = yahoo_snapshot = ta_trading_graph = None  # type: ignore[assignment]
    DEFAULT_CONFIG = {}
    is_review = lambda *_a, **_k: False  # noqa: E731
    get_current_date = lambda: datetime.now(UTC).strftime("%Y-%m-%d")  # noqa: E731

from pydantic import Field
from app.config import BASE_DIR, TradingAgentsConfig
from app.models import (
    BinanceSnapshot,
    FeatureVector,
    HoldoutGuardStatus,
    KlineBar,
    PolymarketSnapshot,
    ProbEstimate,
    TradingAgentsEvaluation,
)
from app.quant.patterns import PatternScanResult
from app.quant.signals import evaluate_early_4m30_execution_guards

try:  # Optional: frozen causal @4p-3p30 scanner (app/quant/early_4m30.py, owned by quant-4m30)
    from app.quant.early_4m30 import evaluate_early_4m30 as _evaluate_early_4m30
except Exception:  # pragma: no cover - module absent/broken -> bridge degrades gracefully
    _evaluate_early_4m30 = None

logger = logging.getLogger(__name__)

STAGE_4M30_PREFIX = "@4p-3p30"


@dataclass
class LiveBTC5mContext:
    epoch: int
    tau_sec: float
    stage_key: str
    binance: BinanceSnapshot
    fv: FeatureVector
    probs: ProbEstimate
    poly: PolymarketSnapshot
    pattern_scan: PatternScanResult
    holdout_guard: HoldoutGuardStatus
    # Optional Early4m30ScanResult (or duck-typed object / dict). None -> bridge computes it lazily
    # inside the @4p-3p30 window from ctx.binance klines via app.quant.early_4m30.evaluate_early_4m30.
    early_4m30: Optional[Any] = None


_CTX_VAR: contextvars.ContextVar[Optional[LiveBTC5mContext]] = contextvars.ContextVar(
    "btc5m_ta_ctx", default=None
)
_EXTERNAL_INTEL_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "btc5m_ta_ext_intel", default=""
)
_CTX_LOCK = threading.RLock()
_ACTIVE_CTX: Optional[LiveBTC5mContext] = None
_ROUTER_PATCH_LOCK = threading.Lock()
_GRAPH_EXEC_LOCK = threading.Lock()
_ROUTER_PATCHED = False
_ORIG_PATCH_BACKUP: dict[str, Any] = {}


def _get_active_ctx() -> Optional[LiveBTC5mContext]:
    ctx = _CTX_VAR.get()
    if ctx is not None:
        return ctx
    with _CTX_LOCK:
        return _ACTIVE_CTX


def stage_key_for_context(
    tau_sec: float,
    pattern_scan: Optional[PatternScanResult] = None,
    probs: Optional[ProbEstimate] = None,
    early_4m30: Optional[Any] = None,
) -> str:
    if tau_sec >= 280.0:
        base = "@5:00"
    elif 210.0 <= tau_sec <= 240.0:
        base = STAGE_4M30_PREFIX
    elif 165.0 <= tau_sec <= 185.0:
        base = "@3:00"
    elif 45.0 <= tau_sec <= 65.0:
        base = "@1:00"
    else:
        base = "@MONITOR"

    tags: list[str] = [base]
    if pattern_scan is not None:
        if pattern_scan.intra_eligible:
            tags.append("INTRA_CT")
        elif pattern_scan.post_round_rec.auto_signal_eligible:
            tags.append(pattern_scan.post_round_rec.rule_id)
    if probs is not None and probs.counter_chart:
        tags.append(f"CC_{probs.ai_dir}")
    if base == STAGE_4M30_PREFIX and early_4m30 is not None:
        # Re-key the council when the @4p-3p30 lock verdict / triggered sniper setup changes.
        verdict = str(_g(early_4m30, "lock_verdict", "") or "")
        if verdict and verdict != "OUT_OF_WINDOW":
            lock_dir = str(_g(early_4m30, "lock_direction", "NONE") or "NONE")
            tags.append(f"E4_{verdict}" + (f"_{lock_dir}" if lock_dir in ("UP", "DOWN") else ""))
        best = _g(early_4m30, "best_setup", None)
        if best is not None and bool(_g(best, "triggered", False)):
            tags.append(str(_g(best, "setup_id", "SNIPER_4M30")))
        d_early = _g(early_4m30, "diagnostics", None)
        e_flags = {str(f) for f in (_g(d_early, "failure_flags", []) or [])}
        if "STRIKE_BASIS_GAP_HIGH" in e_flags or _fnum(_g(d_early, "strike_gap_usd", 0.0)) > 0.50:
            tags.append("BASIS_GAP")
    return "|".join(tags)


# ---------------------------------------------------------------------------
# @4p-3p30 Early4m30ScanResult adapters (duck-typed: pydantic model, object, or dict)
# ---------------------------------------------------------------------------


def _g(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        val = obj.get(name, default)
    else:
        val = getattr(obj, name, default)
    return default if val is None else val


def _fnum(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _fopt(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _usd(val: Optional[float]) -> str:
    return f"${val:.2f}" if val is not None else "N/A"


def _is_4m30_stage(ctx: LiveBTC5mContext) -> bool:
    return str(ctx.stage_key or "").startswith(STAGE_4M30_PREFIX)


def _ctx_now_ms(ctx: LiveBTC5mContext) -> int:
    cands = [int(_fnum(_g(ctx.fv, "ts_ms", 0))), int(_fnum(_g(ctx.binance, "ts_ms", 0)))]
    now_ms = max(cands)
    if now_ms <= 0:
        now_ms = int((ctx.epoch + (300.0 - float(ctx.tau_sec))) * 1000)
    return now_ms


def _ensure_early_4m30(ctx: LiveBTC5mContext) -> LiveBTC5mContext:
    """Attach a causal Early4m30ScanResult to @4p-3p30 contexts that arrive without one (<2ms)."""
    if ctx.early_4m30 is not None or not _is_4m30_stage(ctx) or _evaluate_early_4m30 is None:
        return ctx
    try:
        b = ctx.binance
        res = _evaluate_early_4m30(
            bars_1m=list(_g(b, "klines_1m", []) or []),
            now_ms=_ctx_now_ms(ctx),
            tau_sec=float(ctx.tau_sec),
            active_strike=_fnum(_g(ctx.fv, "active_strike", 0.0)),
            spot_price=_fnum(_g(b, "spot_price", 0.0)) or _fnum(_g(ctx.fv, "spot_price", 0.0)),
            fut_bars_1m=list(_g(b, "fut_klines_1m", []) or []) or None,
            index_bars_1m=list(_g(b, "index_klines_1m", []) or []) or None,
            feat=ctx.fv,
            probs=ctx.probs,
            poly=ctx.poly,
        )
    except Exception as exc:  # never let the scanner break the council
        logger.warning("evaluate_early_4m30 failed inside TradingAgents bridge: %s", exc)
        return ctx
    return dc_replace(ctx, early_4m30=res)


_FLAG_VI: dict[str, str] = {
    "CHOP_NEAR_STRIKE": "Chop sát Strike (|z| < 0.25σ)",
    "TIGHT_USD_DISTANCE": "Khoảng cách Spot–Strike < $15",
    "BLOWOFF_WICK_1M": "Râu xả ngược nến phút 1 ≥ 35%",
    "NTVI_DIVERGENCE": "Phân kỳ Taker NTVI với thân nến phút 1",
    "STRIKE_BASIS_GAP_HIGH": "Lệch Strike Binance vs Polymarket/Chainlink lớn",
    "SUBMINUTE_STRIKE_WHIPSAW": "Giá lắc qua Strike ≥ 2 lần trong phút 2",
}
_TRAP_FLAGS = {"BLOWOFF_WICK_1M", "NTVI_DIVERGENCE", "SUBMINUTE_STRIKE_WHIPSAW", "STRIKE_BASIS_GAP_HIGH"}
_CHOP_FLAGS = {"CHOP_NEAR_STRIKE", "TIGHT_USD_DISTANCE"}


def _setup_snapshot(s: Any) -> dict[str, Any]:
    return {
        "setup_id": str(_g(s, "setup_id", "SNIPER_4M30")),
        "name_vi": str(_g(s, "name_vi", "")),
        "family": str(_g(s, "family", "CONTINUATION")),
        "direction": str(_g(s, "direction", "UP")),
        "triggered": bool(_g(s, "triggered", False)),
        "structural_match": bool(_g(s, "structural_match", False)),
        "price_ok": bool(_g(s, "price_ok", False)),
        "model_prob": _fnum(_g(s, "model_prob", 0.5), 0.5),
        "p_max": _fopt(_g(s, "p_max", None)),
        "poly_ask": _fopt(_g(s, "poly_ask", None)),
        "expected_value": _fopt(_g(s, "expected_value", None)),
        "edge_vs_ask": _fopt(_g(s, "edge_vs_ask", None)),
        "max_share_ask": _fnum(_g(s, "max_share_ask", 0.72), 0.72),
        "train_wr": _fnum(_g(s, "train_wr", 0.0)),
        "train_n": int(_fnum(_g(s, "train_n", 0))),
        "val_wr": _fnum(_g(s, "val_wr", 0.0)),
        "val_n": int(_fnum(_g(s, "val_n", 0))),
        "auto_signal_eligible": bool(_g(s, "auto_signal_eligible", False)),
        "r4_gated": bool(_g(s, "r4_gated", True)),
        "explanation_vi": str(_g(s, "explanation_vi", "")),
    }


def _early_snapshot(ctx: LiveBTC5mContext) -> Optional[dict[str, Any]]:
    """Normalize ctx.early_4m30 into a plain dict (None when absent)."""
    e = ctx.early_4m30
    if e is None:
        return None
    d = _g(e, "diagnostics", None)
    setups = [_setup_snapshot(s) for s in (_g(e, "setups", []) or [])]
    best_raw = _g(e, "best_setup", None)
    best = _setup_snapshot(best_raw) if best_raw is not None else None
    flags = [str(f) for f in (_g(d, "failure_flags", []) or [])]
    p_up = _fnum(_g(e, "p_up_4m30", 0.5), 0.5)
    ptb = _fopt(_g(ctx.poly, "gamma_price_to_beat", None))
    active_strike = _fnum(_g(ctx.fv, "active_strike", 0.0))
    computed_gap = abs(active_strike - ptb) if (ptb is not None and ptb > 0.0 and active_strike > 0.0) else 0.0
    strike_gap_usd = max(_fnum(_g(d, "strike_gap_usd", 0.0)), computed_gap)
    return {
        "valid": bool(_g(e, "is_valid", True)),
        "in_window": bool(_g(e, "in_window", 210.0 <= float(ctx.tau_sec) <= 240.0)),
        "model_version": str(_g(e, "model_version", "early-4m30")),
        "p_up": p_up,
        "p_down": _fnum(_g(e, "p_down_4m30", 1.0 - p_up), 1.0 - p_up),
        "conf": _fnum(_g(e, "confidence_4m30", max(p_up, 1.0 - p_up)), 0.5),
        "direction": str(_g(e, "direction_4m30", "UP" if p_up >= 0.5 else "DOWN")),
        "lock_verdict": str(_g(e, "lock_verdict", "OUT_OF_WINDOW")),
        "should_lock": bool(_g(e, "should_lock", False)),
        "lock_direction": str(_g(e, "lock_direction", "NONE")),
        "lock_reason_vi": str(_g(e, "lock_reason_vi", "")),
        "veto_reasons_vi": [str(x) for x in (_g(e, "veto_reasons_vi", []) or [])],
        "setups": setups,
        "best_setup": best,
        "recommended_action": str(_g(e, "recommended_action", "WAIT")),
        "recommended_direction": str(_g(e, "recommended_direction", "NONE")),
        "p_max": _fopt(_g(e, "p_max_4m30", None)),
        "poly_ask": _fopt(_g(e, "poly_ask_4m30", None)),
        "poly_edge": _fopt(_g(e, "poly_edge_4m30", None)),
        "latency_ms": _fnum(_g(e, "eval_latency_ms", 0.0)),
        "first_bar_closed": bool(_g(d, "first_bar_closed", False)),
        "z_dist": _fnum(_g(d, "z_dist", _g(ctx.fv, "z_dist", 0.0))),
        "strike_dist_usd": _fnum(_g(d, "strike_dist_usd", 0.0)),
        "strike_gap_usd": strike_gap_usd,
        "sigma_1m_bps": _fnum(_g(d, "sigma_1m_bps", 0.0)),
        "clv_1m": _fnum(_g(d, "clv_1m", 0.0)),
        "body_ratio": _fnum(_g(d, "body_ratio", 0.0)),
        "uw_ratio": _fnum(_g(d, "uw_ratio", 0.0)),
        "lw_ratio": _fnum(_g(d, "lw_ratio", 0.0)),
        "opp_wick_ratio": _fnum(_g(d, "opp_wick_ratio", 0.0)),
        "ret_1m_z": _fnum(_g(d, "ret_1m_z", 0.0)),
        "z_vwap60": _fnum(_g(d, "z_vwap60", 0.0)),
        "pct_b20": _fnum(_g(d, "pct_b20", 0.5), 0.5),
        "rsi2": _fnum(_g(d, "rsi2", 50.0), 50.0),
        "mtf_score": int(_fnum(_g(d, "mtf_score", 0))),
        "spot_ntvi_1m": _fnum(_g(d, "spot_ntvi_1m", 0.0)),
        "fut_ntvi_1m": _fnum(_g(d, "fut_ntvi_1m", 0.0)),
        "ntvi_align": _fnum(_g(d, "ntvi_align", 0.0)),
        "z_bs60": _fnum(_g(d, "z_bs60", 0.0)),
        "subminute_flip_count": int(_fnum(_g(d, "subminute_flip_count", 0))),
        "failure_flags": flags,
        "failure_flags_vi": [_FLAG_VI.get(f, f) for f in flags],
    }


def _format_early_4m30_text(ctx: LiveBTC5mContext, section: Literal["indicators", "poly", "flow"]) -> str:
    """Router tool text block for the @4p-3p30 scanner (empty outside the window / when absent)."""
    if not _is_4m30_stage(ctx):
        return ""
    e = _early_snapshot(ctx)
    if e is None:
        return "\n\n## @4p-3p30 Early Scanner\n- Early4m30ScanResult chưa sẵn sàng (đang chờ engine / thiếu nến 1m)."
    if section == "indicators":
        setups = "; ".join(
            f"{s['setup_id']}({s['direction']}, struct={s['structural_match']}, triggered={s['triggered']}, "
            f"P={s['model_prob']*100:.1f}%, TrainWR={s['train_wr']*100:.1f}%/n={s['train_n']}, "
            f"ValWR={s['val_wr']*100:.1f}%/n={s['val_n']}, eligible={s['auto_signal_eligible']})"
            for s in e["setups"]
        ) or "NONE"
        return (
            f"\n\n## @4p-3p30 Early Scanner ({e['model_version']}, valid={e['valid']}, latency={e['latency_ms']:.3f}ms)\n"
            f"- Calibrated p_up_4m30={e['p_up']:.4f} | p_down_4m30={e['p_down']:.4f} | dir={e['direction']} conf={e['conf']*100:.1f}%\n"
            f"- Anti-Whipsaw Lock: verdict={e['lock_verdict']}, should_lock={e['should_lock']}, lock_dir={e['lock_direction']} — {e['lock_reason_vi']}\n"
            f"- 1st-min candle: first_bar_closed={e['first_bar_closed']}, CLV={e['clv_1m']:+.2f}, body={e['body_ratio']*100:.0f}%, "
            f"upper_wick={e['uw_ratio']*100:.0f}%, lower_wick={e['lw_ratio']*100:.0f}%, opp_wick={e['opp_wick_ratio']*100:.0f}%, "
            f"ret_1m_z={e['ret_1m_z']:+.2f}, Z_VWAP60={e['z_vwap60']:+.2f}, BB%B={e['pct_b20']:.2f}, RSI(2)={e['rsi2']:.1f}, MTF={e['mtf_score']:+d}\n"
            f"- Failure flags: {', '.join(e['failure_flags']) or 'NONE'}\n"
            f"- SNIPER_4M30 setups: {setups}"
        )
    if section == "poly":
        best = e["best_setup"]
        return (
            f"\n\n## @4p-3p30 Polymarket Edge vs P_max\n"
            f"- Ask@4p-3p30={_usd(e['poly_ask'])} | P_max={_usd(e['p_max'])} | "
            f"edge_after_fee={('%+.4f' % e['poly_edge']) if e['poly_edge'] is not None else 'N/A'} | "
            f"Strike gap Binance-vs-Poly=${e['strike_gap_usd']:.1f}\n"
            f"- Best setup: {best['setup_id'] + ' ' + best['direction'] + ' (price_ok=' + str(best['price_ok']) + ', eligible=' + str(best['auto_signal_eligible']) + ', r4_gated=' + str(best['r4_gated']) + ')' if best else 'NONE'}\n"
            f"- Recommended: {e['recommended_action']} ({e['recommended_direction']}) — R4: chỉ tự động khi setup đạt Holdout EV>0."
        )
    return (
        f"\n\n## @4p-3p30 1st-Minute Flow Diagnostics\n"
        f"- Spot NTVI 1m={e['spot_ntvi_1m']:+.2f}, Fut NTVI 1m={e['fut_ntvi_1m']:+.2f}, NTVI_align={e['ntvi_align']:+.2f}, "
        f"Basis Z60={e['z_bs60']:+.2f}, sub-minute strike flips={e['subminute_flip_count']}\n"
        f"- Lock verdict={e['lock_verdict']} | veto: {' | '.join(e['veto_reasons_vi'][:4]) or 'không'}"
    )


# ---------------------------------------------------------------------------
# Thread-Safe Live BTC 5m Context -> TradingAgents Vendor Router Adapters
# ---------------------------------------------------------------------------


def _format_ohlcv_text(ctx: LiveBTC5mContext, symbol: str, start_date: str, end_date: str) -> str:
    bars_5m = [b for b in ctx.binance.klines_5m if b.is_closed][-12:]
    bars_1m = [b for b in ctx.binance.klines_1m if b.is_closed][-15:]
    lines = [
        f"# Live BTC 5m/1m Market Feed for {symbol} ({start_date}..{end_date})",
        f"- Spot: ${ctx.binance.spot_price:,.2f} | Futures Mark: ${ctx.binance.futures_mark:,.2f} | Index: ${ctx.binance.binance_index:,.2f}",
        f"- Epoch: {ctx.epoch} | Tau: {ctx.tau_sec:.1f}s | Active Strike: ${ctx.fv.active_strike:,.2f} | z_dist: {ctx.fv.z_dist:+.3f}",
        "",
        "## Recent Closed 1m Bars (last 10):",
        "| OpenTimeMs | Open | High | Low | Close | Vol | TakerBuy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for b in bars_1m[-10:]:
        lines.append(
            f"| {b.open_time_ms} | {b.open:.2f} | {b.high:.2f} | {b.low:.2f} | {b.close:.2f} | {b.volume:.3f} | {b.taker_buy_base_vol:.3f} |"
        )
    if bars_5m:
        lines.append("")
        lines.append("## Recent Closed 5m Bars (last 6):")
        for b in bars_5m[-6:]:
            lines.append(
                f"- [{b.open_time_ms}] O={b.open:.2f} H={b.high:.2f} L={b.low:.2f} C={b.close:.2f} V={b.volume:.2f}"
            )
    return "\n".join(lines)


def _format_indicators_text(ctx: LiveBTC5mContext, symbol: str, indicator: str, curr_date: str) -> str:
    fv = ctx.fv
    ct = ctx.pattern_scan.counter_trend_state
    rec = ctx.pattern_scan.post_round_rec
    pat_list = ", ".join(f"{p.id}({p.direction})" for p in ctx.pattern_scan.patterns[:8]) or "NONE"
    return (
        f"# BTC 5m Microstructure & Technical Indicators ({symbol} @ {curr_date}, req={indicator})\n"
        f"- z_dist={fv.z_dist:+.3f}σ, sigma_1m={fv.sigma_1m*10000:.2f}bps, vol_ratio={fv.vol_ratio:.2f}x, er_15m={fv.er_15m:.2f}\n"
        f"- MTF Confluence={fv.mtf_score:+d} (1m:{fv.mtf_1m:+d}, 5m:{fv.mtf_5m:+d}, 15m:{fv.mtf_15m:+d})\n"
        f"- Counter-Trend State: active={ct.active}, dir={ct.direction}, RSI(2)={ct.rsi2:.1f}, BB%B={ct.bb_pct_b:.2f}, Z_VWAP60={ct.z_vwap:+.2f}, streak_1m={ct.streak_1m:+d}, streak_5m={ct.streak_5m:+d}\n"
        f"- Multi-Feed Parity & Flow: idx_minus_spot_z={fv.idx_minus_spot_z:+.2f}, fut_minus_spot_z={fv.fut_minus_spot_z:+.2f}, basis_bps={fv.basis_bps:+.2f}\n"
        f"- Orderflow NTVI/CVD/OBI: spot_ntvi_1m={fv.spot_ntvi_1m:+.2f}, fut_ntvi_1m={fv.fut_ntvi_1m:+.2f}, cvd_15s={fv.cvd_zscore_15s:+.2f}σ, cvd_60s={fv.cvd_zscore_60s:+.2f}σ, obi_blended={fv.obi_blended:+.2f}\n"
        f"- Candle Patterns Detected: {pat_list}\n"
        f"- @5:00 Post-Round Rule: {rec.rule_id} ({rec.status}, eligible={rec.auto_signal_eligible}, d4_p_up={ctx.pattern_scan.d4_p_up:.4f})"
        + _format_early_4m30_text(ctx, "indicators")
    )


def _format_orderflow_sentiment_text(ctx: LiveBTC5mContext) -> str:
    fv = ctx.fv
    ct = ctx.pattern_scan.counter_trend_state
    return (
        f"BTC 5m Orderflow & Sentiment Telemetry:\n"
        f"- Taker CVD 15s={fv.cvd_zscore_15s:+.2f}σ, CVD 60s={fv.cvd_zscore_60s:+.2f}σ, Spot NTVI 1m={fv.spot_ntvi_1m:+.2f}, Fut NTVI 1m={fv.fut_ntvi_1m:+.2f}\n"
        f"- L2 OBI Blended={fv.obi_blended:+.2f} (Spot OBI5={ctx.binance.spot_obi5:+.2f}, Fut OBI5={ctx.binance.fut_obi5:+.2f})\n"
        f"- Futures vs Spot Z={fv.fut_minus_spot_z:+.2f}, Index vs Spot Z={fv.idx_minus_spot_z:+.2f}, LeadLag10s={fv.lead_lag_10s*10000:+.2f}bps\n"
        f"- Counter-Trend Absorption={ct.absorption_score:.2f}, CVD_div={ct.cvd_divergence:+.2f}, RSI(2)={ct.rsi2:.1f}"
        + _format_early_4m30_text(ctx, "flow")
    )


def _format_polymarket_and_r4_text(ctx: LiveBTC5mContext) -> str:
    p = ctx.poly
    hg = ctx.holdout_guard
    rec = ctx.pattern_scan.post_round_rec
    up_ask = f"${p.up_best_ask:.2f}" if p.up_best_ask is not None else "N/A"
    dn_ask = f"${p.down_best_ask:.2f}" if p.down_best_ask is not None else "N/A"
    spr_up = (
        f"${(p.up_best_ask - p.up_best_bid):.2f}"
        if (p.up_best_ask is not None and p.up_best_bid is not None)
        else "N/A"
    )
    return (
        f"# Polymarket BTC 5m CLOB & R4 Holdout Guardrails\n"
        f"- Market: {p.slug} (status={p.status}, age={p.feed_age_ms}ms)\n"
        f"- UP Ask={up_ask} (spread={spr_up}, depth=${p.up_book_depth_usdc:.0f}) | DOWN Ask={dn_ask} (depth=${p.down_book_depth_usdc:.0f})\n"
        f"- Gamma PriceToBeat={p.gamma_price_to_beat} | Model P(UP)={ctx.probs.p_cal_up:.4f} (ai_dir={ctx.probs.ai_dir}, counter_chart={ctx.probs.counter_chart})\n"
        f"- R4 Holdout Guard: mode_a={hg.mode_a_enabled}, mode_b={hg.mode_b_enabled}, mode_c={hg.mode_c_enabled}, post_round={hg.post_round_enabled}, intra_ct={hg.intra_counter_trend_enabled}\n"
        f"- M2 @5:00 Rec: {rec.rule_id} -> {rec.direction} (eligible={rec.auto_signal_eligible}, holdout_wr={rec.holdout_wr}, ev={rec.holdout_ev_post_fee})"
        + _format_early_4m30_text(ctx, "poly")
    )


def _build_ohlcv_dataframe(ctx: LiveBTC5mContext, as_of_date: str) -> pd.DataFrame:
    bars = [b for b in ctx.binance.klines_1m if b.is_closed][-90:]
    if len(bars) < 30:
        base_px = ctx.binance.spot_price or ctx.fv.spot_price or 450.0
        bars = [
            KlineBar(
                open_time_ms=ctx.epoch * 1000 - (60 - i) * 60_000,
                open=base_px - (60 - i) * 1.5,
                high=base_px - (60 - i) * 1.5 + 8.0,
                low=base_px - (60 - i) * 1.5 - 8.0,
                close=base_px - (59 - i) * 1.5,
                volume=25.0 + (i % 5) * 3.0,
                close_time_ms=ctx.epoch * 1000 - (59 - i) * 60_000 - 1,
                taker_buy_base_vol=13.0,
                is_closed=True,
            )
            for i in range(60)
        ]
    dates = pd.date_range(end=pd.to_datetime(as_of_date), periods=len(bars), freq="D")
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [float(b.open) for b in bars],
            "High": [float(b.high) for b in bars],
            "Low": [float(b.low) for b in bars],
            "Close": [float(b.close) for b in bars],
            "Volume": [max(1.0, float(b.volume)) for b in bars],
        }
    )


def _install_live_router_adapters() -> None:
    """Install thread-safe live BTC 5m adapters on TradingAgents router & fetchers once."""
    if not _LEGACY_TA_AVAILABLE:
        return
    global _ROUTER_PATCHED
    with _ROUTER_PATCH_LOCK:
        if _ROUTER_PATCHED:
            return

        _ORIG_PATCH_BACKUP["load_ohlcv"] = yahoo_snapshot.load_ohlcv
        _ORIG_PATCH_BACKUP["fetch_stocktwits"] = sentiment_analyst.fetch_stocktwits_messages
        _ORIG_PATCH_BACKUP["fetch_reddit"] = sentiment_analyst.fetch_reddit_posts
        _ORIG_PATCH_BACKUP["get_company_profile"] = ta_context.get_company_profile
        _ORIG_PATCH_BACKUP["vendor_methods"] = {
            m: dict(vmap) for m, vmap in router.VENDOR_METHODS.items()
        }

        def _live_get_stock_data(symbol: str, start_date: str, end_date: str, *args: Any, **kwargs: Any) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                orig = _ORIG_PATCH_BACKUP["vendor_methods"]["get_stock_data"]["yfinance"]
                return orig(symbol, start_date, end_date, *args, **kwargs)
            return _format_ohlcv_text(ctx, symbol, start_date, end_date)

        def _live_get_indicators(
            symbol: str, indicator: str, curr_date: str, look_back_days: int = 30, *args: Any, **kwargs: Any
        ) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                orig = _ORIG_PATCH_BACKUP["vendor_methods"]["get_indicators"]["yfinance"]
                return orig(symbol, indicator, curr_date, look_back_days, *args, **kwargs)
            return _format_indicators_text(ctx, symbol, indicator, curr_date)

        def _live_get_news(symbol: str, start_date: str, end_date: str, *args: Any, **kwargs: Any) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                orig = _ORIG_PATCH_BACKUP["vendor_methods"]["get_news"]["yfinance"]
                return orig(symbol, start_date, end_date, *args, **kwargs)
            base_txt = _format_orderflow_sentiment_text(ctx) + "\n\n" + _format_polymarket_and_r4_text(ctx)
            ext = (_EXTERNAL_INTEL_VAR.get("") or "").strip()
            if ext:
                return base_txt + "\n\n🌐 TIN TỨC NGOÀI (Gemini + Google Search):\n" + ext
            return base_txt + "\n\n🌐 Tin tức ngoài: Chưa gắn Gemini API Key (chỉ dùng dữ liệu Binance & Polymarket nội bộ)."

        def _live_get_global_news(
            curr_date: str, look_back_days: Optional[int] = None, limit: Optional[int] = None, *args: Any, **kwargs: Any
        ) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                orig = _ORIG_PATCH_BACKUP["vendor_methods"]["get_global_news"]["yfinance"]
                return orig(curr_date, look_back_days, limit, *args, **kwargs)
            base_txt = (
                f"Crypto Microstructure & BTC-USD Context ({curr_date}): "
                f"Spot=${ctx.binance.spot_price:,.2f}, Funding={ctx.binance.funding_rate*10000:+.2f}bps, "
                f"Basis={ctx.fv.basis_bps:+.2f}bps, Spot-Index Z={ctx.fv.idx_minus_spot_z:+.2f}, Fut-Spot Z={ctx.fv.fut_minus_spot_z:+.2f}."
            )
            ext = (_EXTERNAL_INTEL_VAR.get("") or "").strip()
            if ext:
                return base_txt + "\n\nTin vĩ mô / BTC ngoài (Gemini Google Search):\n" + ext
            return base_txt

        def _live_get_macro_indicators(
            indicator: str, curr_date: str, look_back_days: Optional[int] = None, *args: Any, **kwargs: Any
        ) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                orig = _ORIG_PATCH_BACKUP["vendor_methods"]["get_macro_indicators"]["fred"]
                return orig(indicator, curr_date, look_back_days, *args, **kwargs)
            return (
                f"BTC 5m Microstructure Volatility Regime ({indicator} @ {curr_date}): "
                f"sigma_1m={ctx.fv.sigma_1m*10000:.2f}bps, vol_ratio={ctx.fv.vol_ratio:.2f}x, "
                f"ATR15={ctx.fv.atr15_bps:.2f}bps, ER_15m={ctx.fv.er_15m:.2f}."
            )

        def _live_get_prediction_markets(
            topic: str, limit: Optional[int] = None, trade_date: Optional[str] = None, *args: Any, **kwargs: Any
        ) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                orig = _ORIG_PATCH_BACKUP["vendor_methods"]["get_prediction_markets"]["polymarket"]
                return orig(topic, limit, trade_date, *args, **kwargs)
            return _format_polymarket_and_r4_text(ctx)

        def _live_load_ohlcv(symbol: str, as_of_date: str, fill_gaps: bool = False, *args: Any, **kwargs: Any) -> pd.DataFrame:
            ctx = _get_active_ctx()
            if ctx is None:
                return _ORIG_PATCH_BACKUP["load_ohlcv"](symbol, as_of_date, fill_gaps=fill_gaps, *args, **kwargs)
            return _build_ohlcv_dataframe(ctx, as_of_date)

        def _live_fetch_stocktwits(*args: Any, **kwargs: Any) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                return _ORIG_PATCH_BACKUP["fetch_stocktwits"](*args, **kwargs)
            return _format_orderflow_sentiment_text(ctx)

        def _live_fetch_reddit(*args: Any, **kwargs: Any) -> str:
            ctx = _get_active_ctx()
            if ctx is None:
                return _ORIG_PATCH_BACKUP["fetch_reddit"](*args, **kwargs)
            rec = ctx.pattern_scan.post_round_rec
            e4 = _early_snapshot(ctx) if _is_4m30_stage(ctx) else None
            return (
                f"Crypto Microstructure & Pattern Feed: {rec.rule_id} ({rec.status}), "
                f"CounterTrend={ctx.pattern_scan.counter_trend_state.summary_vi}"
                + (
                    f" | @4p-3p30 lock={e4['lock_verdict']} ({e4['lock_reason_vi']})"
                    if e4
                    else ""
                )
            )

        def _live_get_company_profile(ticker: str, *args: Any, **kwargs: Any) -> dict[str, str]:
            ctx = _get_active_ctx()
            if ctx is not None or ticker.upper().endswith("-USD"):
                return {
                    "longName": f"Bitcoin ({ticker.upper()})",
                    "sector": "Cryptocurrency",
                    "industry": "Digital Assets / 5m Prediction Microstructure",
                    "exchange": "Binance Spot+Perp / Polymarket CLOB",
                }
            return _ORIG_PATCH_BACKUP["get_company_profile"](ticker, *args, **kwargs)

        method_map = {
            "get_stock_data": _live_get_stock_data,
            "get_indicators": _live_get_indicators,
            "get_news": _live_get_news,
            "get_global_news": _live_get_global_news,
            "get_macro_indicators": _live_get_macro_indicators,
            "get_prediction_markets": _live_get_prediction_markets,
        }
        for method_name, fn in method_map.items():
            vendors = router.VENDOR_METHODS.get(method_name, {})
            for vendor_key in list(vendors.keys()):
                vendors[vendor_key] = fn

        yahoo_snapshot.load_ohlcv = _live_load_ohlcv
        sentiment_analyst.fetch_stocktwits_messages = _live_fetch_stocktwits
        sentiment_analyst.fetch_reddit_posts = _live_fetch_reddit
        ta_context.get_company_profile = _live_get_company_profile
        ta_context._identity.cache_clear()

        _ROUTER_PATCHED = True


# ---------------------------------------------------------------------------
# Quantitative Council Scoring & Vietnamese Reasoning Synthesis
# ---------------------------------------------------------------------------


def _compute_council_scores(ctx: LiveBTC5mContext) -> dict[str, Any]:
    fv = ctx.fv
    probs = ctx.probs
    ps = ctx.pattern_scan
    rec = ps.post_round_rec
    ct = ps.counter_trend_state
    poly = ctx.poly

    # Base directional conviction from calibrated Student-t5 model + live drift
    p_up = float(probs.p_cal_up)
    model_edge = (p_up - 0.50) * 10.0  # in [-5, +5]

    bull_pts = max(0.0, 5.0 + model_edge)
    bear_pts = max(0.0, 5.0 - model_edge)

    # Orderflow & Cross-venue parity contributions
    flow_score = (
        0.35 * max(-3.0, min(3.0, fv.cvd_zscore_15s))
        + 0.35 * max(-3.0, min(3.0, fv.cvd_zscore_60s))
        + 0.80 * max(-1.0, min(1.0, fv.obi_blended))
        + 0.30 * max(-3.0, min(3.0, fv.fut_minus_spot_z))
        + 0.25 * max(-3.0, min(3.0, fv.idx_minus_spot_z))
        + 0.25 * max(-2.5, min(2.5, fv.spot_ntvi_1m))
        + 0.25 * max(-2.5, min(2.5, fv.fut_ntvi_1m))
    )
    if flow_score >= 0:
        bull_pts += min(3.0, flow_score * 0.65)
    else:
        bear_pts += min(3.0, abs(flow_score) * 0.65)

    # M2 Holdout-verified pattern bonuses (@5:00 & @3:00 INTRA_B3)
    if rec.auto_signal_eligible and rec.direction == "UP":
        bull_pts += 1.6
    elif rec.auto_signal_eligible and rec.direction == "DOWN":
        bear_pts += 1.6

    intra_pat = next((p for p in ps.patterns if p.id == "INTRA_B3_VWAP_WICK_tau180"), None)
    if intra_pat is not None:
        if intra_pat.direction == "UP":
            bull_pts += 1.35
        else:
            bear_pts += 1.35

    # Chop & near-strike noise penalty
    sigma_bps = fv.sigma_1m * 10000.0
    is_low_vol_chop = (sigma_bps < 4.5) and (abs(fv.z_dist) < 0.45)
    is_tight_coinflip = abs(fv.z_dist) < 0.30 and abs(flow_score) < 0.80

    bull_score = round(min(10.0, max(0.0, bull_pts)), 2)
    bear_score = round(min(10.0, max(0.0, bear_pts)), 2)
    net = round(bull_score - bear_score, 2)

    # Determine 5-tier PortfolioRating & TraderAction
    if is_low_vol_chop or (is_tight_coinflip and not rec.auto_signal_eligible and intra_pat is None):
        rating = ta_schemas.PortfolioRating.HOLD
        trader_action = ta_schemas.TraderAction.HOLD
        direction: Literal["UP", "DOWN", "NONE"] = "NONE"
        intervention_action: Literal["CONFIRM", "DELAY_VETO", "COUNTER_TREND", "NEUTRAL"] = "DELAY_VETO"
        confidence_adj = -0.045
    elif intra_pat is not None and intra_pat.direction != probs.chart_dir:
        direction = intra_pat.direction
        rating = (
            ta_schemas.PortfolioRating.OVERWEIGHT
            if direction == "UP"
            else ta_schemas.PortfolioRating.UNDERWEIGHT
        )
        trader_action = (
            ta_schemas.TraderAction.BUY if direction == "UP" else ta_schemas.TraderAction.SELL
        )
        intervention_action = "COUNTER_TREND"
        confidence_adj = 0.035
    elif probs.counter_chart and abs(net) >= 1.2:
        direction = "UP" if net > 0 else "DOWN"
        rating = (
            ta_schemas.PortfolioRating.OVERWEIGHT
            if direction == "UP"
            else ta_schemas.PortfolioRating.UNDERWEIGHT
        )
        trader_action = (
            ta_schemas.TraderAction.BUY if direction == "UP" else ta_schemas.TraderAction.SELL
        )
        intervention_action = "COUNTER_TREND"
        confidence_adj = 0.03
    elif net >= 2.2:
        direction = "UP"
        rating = ta_schemas.PortfolioRating.BUY
        trader_action = ta_schemas.TraderAction.BUY
        intervention_action = "CONFIRM"
        confidence_adj = 0.04
    elif net >= 0.85:
        direction = "UP"
        rating = ta_schemas.PortfolioRating.OVERWEIGHT
        trader_action = ta_schemas.TraderAction.BUY
        intervention_action = "CONFIRM"
        confidence_adj = 0.02
    elif net <= -2.2:
        direction = "DOWN"
        rating = ta_schemas.PortfolioRating.SELL
        trader_action = ta_schemas.TraderAction.SELL
        intervention_action = "CONFIRM"
        confidence_adj = 0.04
    elif net <= -0.85:
        direction = "DOWN"
        rating = ta_schemas.PortfolioRating.UNDERWEIGHT
        trader_action = ta_schemas.TraderAction.SELL
        intervention_action = "CONFIRM"
        confidence_adj = 0.02
    else:
        direction = "NONE"
        rating = ta_schemas.PortfolioRating.HOLD
        trader_action = ta_schemas.TraderAction.HOLD
        intervention_action = "DELAY_VETO" if abs(fv.z_dist) < 0.50 else "NEUTRAL"
        confidence_adj = -0.02 if intervention_action == "DELAY_VETO" else 0.0

    # Polymarket spread / price awareness
    poly_note = "CLOB chưa ACTIVE"
    if poly.status == "ACTIVE":
        up_a = f"${poly.up_best_ask:.2f}" if poly.up_best_ask is not None else "N/A"
        dn_a = f"${poly.down_best_ask:.2f}" if poly.down_best_ask is not None else "N/A"
        poly_note = f"Polymarket UP={up_a}, DOWN={dn_a}"

    out: dict[str, Any] = {
        "bull_score": bull_score,
        "bear_score": bear_score,
        "net": net,
        "flow_score": round(flow_score, 2),
        "rating": rating,
        "trader_action": trader_action,
        "direction": direction,
        "intervention_action": intervention_action,
        "confidence_adj": round(confidence_adj, 4),
        "is_low_vol_chop": is_low_vol_chop,
        "is_tight_coinflip": is_tight_coinflip,
        "poly_note": poly_note,
        "intra_pat": intra_pat,
        "ct": ct,
        "rec": rec,
        "is_4m30": False,
        "early": None,
        "e4_class": None,
        "e4_entry_ok": False,
        "e4_sizing_vi": None,
        "e4_reason_vi": "",
        "e4_traps_vi": [],
    }
    if _is_4m30_stage(ctx):
        _apply_4m30_intervention(ctx, out)
    return out


def _dir_rating(direction: str, strong: bool) -> Any:
    if direction == "UP":
        return ta_schemas.PortfolioRating.BUY if strong else ta_schemas.PortfolioRating.OVERWEIGHT
    return ta_schemas.PortfolioRating.SELL if strong else ta_schemas.PortfolioRating.UNDERWEIGHT


def _dir_trade(direction: str) -> Any:
    return ta_schemas.TraderAction.BUY if direction == "UP" else ta_schemas.TraderAction.SELL


def _apply_4m30_intervention(ctx: LiveBTC5mContext, sc: dict[str, Any]) -> None:
    """@4p-3p30 council override driven by the frozen Early4m30ScanResult.

    Three explicit verdicts (consumed by LiveRunner AI Smart-Lock):
      * DELAY_VETO    -> 1st-min reversal trap / chop / low-confidence / model conflict: direction NONE, Hold.
      * CONFIRM       -> genuine non-exhausted continuation passing the anti-whipsaw lock: lock_direction.
      * COUNTER_TREND -> extreme 1st-min stretch + blowoff wick: reversal direction with |net| >= 2.2 so
                         the runner refuses to chase the stretched trend; entry only at cheap ask <= setup cap.
    """
    sc["is_4m30"] = True
    e = _early_snapshot(ctx)
    sc["early"] = e
    if e is None or not e["valid"] or not e["in_window"] or e["lock_verdict"] == "OUT_OF_WINDOW":
        sc["e4_reason_vi"] = (
            "Chưa có Early4m30ScanResult hợp lệ cho cửa sổ @4p–3p30s — Hội đồng giữ logic vi cấu trúc nền."
            if e is None or not e["valid"]
            else "Ngoài cửa sổ @4p–3p30s — Hội đồng giữ logic vi cấu trúc nền."
        )
        return

    probs = ctx.probs
    p_up = e["p_up"]
    conf = e["conf"]
    verdict = e["lock_verdict"]
    lock_dir = e["lock_direction"]
    flags = set(e["failure_flags"])
    traps_vi: list[str] = list(e["veto_reasons_vi"])
    if not traps_vi:
        traps_vi = [_FLAG_VI.get(f, f) for f in e["failure_flags"] if f in _TRAP_FLAGS]

    base_ai_dir = str(probs.ai_dir)
    base_conf = max(float(probs.p_cal_up), float(probs.p_cal_down))
    flow = float(sc["flow_score"])
    setups = e["setups"]
    cont = next((s for s in setups if s["family"] == "CONTINUATION"), None)
    ct_setup = next((s for s in setups if s["family"] == "COUNTER_TREND"), None)

    # Chainlink vs Binance Spot priceToBeat divergence guard (covers high-conf >= 0.75 cases where
    # frozen early_4m30 emits CONFIRM alongside STRIKE_BASIS_GAP_HIGH or Spot sits on the wrong side
    # of Polymarket/Chainlink gamma_price_to_beat relative to lock_dir).
    if verdict == "CONFIRM" and lock_dir in ("UP", "DOWN"):
        ptb = _fopt(_g(ctx.poly, "gamma_price_to_beat", None))
        spot_px = _fnum(_g(ctx.fv, "spot_price", 0.0)) or _fnum(_g(ctx.binance, "spot_price", 0.0))
        gap_usd = float(e["strike_gap_usd"])
        high_basis_gap = ("STRIKE_BASIS_GAP_HIGH" in flags) or (gap_usd > 50.0)
        ptb_opposite_side = (
            ptb is not None
            and ptb > 0.0
            and spot_px > 0.0
            and gap_usd > 15.0
            and ((lock_dir == "UP" and spot_px < ptb) or (lock_dir == "DOWN" and spot_px > ptb))
        )
        if high_basis_gap or ptb_opposite_side:
            verdict = "DELAY_VETO"
            flags.add("STRIKE_BASIS_GAP_HIGH")
            if ptb_opposite_side and ptb is not None:
                traps_vi.append(
                    f"Phân kỳ Binance vs Chainlink priceToBeat (lệch ${gap_usd:.1f}): "
                    f"Spot ${spot_px:,.2f} đang ở phía ngược priceToBeat ${ptb:,.2f} so với hướng khóa {lock_dir}"
                )
            else:
                traps_vi.append(
                    f"Lệch Strike Binance vs Polymarket/Chainlink quá lớn (${gap_usd:.1f} > $50.0)"
                )

    # Council-level reversal-trap guard: the frozen lock CONFIRMs but the base Student-t5 model AND
    # live multi-venue orderflow both disagree -> downgrade to DELAY_VETO (classic 1st-min fakeout).
    if verdict == "CONFIRM" and lock_dir in ("UP", "DOWN"):
        flow_against = (flow <= -1.6) if lock_dir == "UP" else (flow >= 1.6)
        if base_ai_dir != lock_dir and base_conf >= 0.62 and flow_against:
            verdict = "DELAY_VETO"
            traps_vi.append(
                f"Xung đột: mô hình nền nghiêng {base_ai_dir} {base_conf*100:.1f}% và dòng tiền {flow:+.2f} ngược hướng khóa {lock_dir}"
            )

    # Plan B execution guards: Futures+1m Taker bull/bear trap & active Polymarket CLOB disagreement
    if verdict == "CONFIRM" and lock_dir in ("UP", "DOWN"):
        guards = evaluate_early_4m30_execution_guards(
            epoch=ctx.epoch,
            direction=lock_dir,
            p_up_eff=p_up,
            fv=ctx.fv,
            poly=ctx.poly,
            binance=ctx.binance,
        )
        if guards["fut_taker_trap_veto"] or guards["poly_clob_veto"]:
            verdict = "DELAY_VETO"
            traps_vi.extend(guards["veto_reasons_vi"])

    if verdict == "COUNTER_TREND":
        ct_dir = ct_setup["direction"] if ct_setup else ("DOWN" if e["z_dist"] > 0 else "UP")
        entry_ok = bool(ct_setup and ct_setup["triggered"])
        cap = ct_setup["max_share_ask"] if ct_setup else 0.30
        sc.update(
            direction=ct_dir,
            rating=_dir_rating(ct_dir, strong=False),
            trader_action=_dir_trade(ct_dir) if entry_ok else ta_schemas.TraderAction.HOLD,
            intervention_action="COUNTER_TREND",
            confidence_adj=0.02 if entry_ok else 0.0,
            bull_score=6.3 if ct_dir == "UP" else 3.7,
            bear_score=3.7 if ct_dir == "UP" else 6.3,
            e4_class="STRETCH_REVERSAL",
            e4_entry_ok=entry_ok,
            e4_sizing_vi=(
                f"0.5%–1.0% bankroll (vé rẻ ≤ ${cap:.2f}, WR kỳ vọng ~33%, R4 gated)" if entry_ok
                else f"0% — chờ vé {ct_dir} ≤ ${cap:.2f} (không đuổi xu hướng quá giãn)"
            ),
            e4_reason_vi=(
                f"ĐẢO CHIỀU QUÁ GIÃN PHÚT 1: nến phút 1 kéo cực trị (z={e['z_dist']:+.2f}σ, Z_VWAP60={e['z_vwap60']:+.2f}, "
                f"BB%B={e['pct_b20']:.2f}) kèm râu xả {max(e['uw_ratio'], e['lw_ratio'])*100:.0f}% → CẤM đuổi theo hướng cũ; "
                f"chỉ cân nhắc {ct_dir} khi ask ≤ ${cap:.2f} "
                f"({'ĐANG ĐẠT giá ' + _usd(ct_setup['poly_ask']) if entry_ok and ct_setup else 'chưa đạt giá'})."
            ),
        )
    elif verdict == "CONFIRM" and lock_dir in ("UP", "DOWN"):
        strong = conf >= 0.75 or bool(cont and cont["structural_match"] and cont["direction"] == lock_dir)
        if cont is not None and cont["direction"] == lock_dir:
            entry_ok = bool(cont["triggered"])
        else:
            entry_ok = e["poly_ask"] is not None and e["p_max"] is not None and e["poly_ask"] <= e["p_max"] + 1e-9
        tilt = max(0.9, min(4.5, (p_up - 0.5) * 12.0 if lock_dir == "UP" else (0.5 - p_up) * 12.0))
        bull = 5.0 + tilt if lock_dir == "UP" else 5.0 - tilt
        sc.update(
            direction=lock_dir,
            rating=_dir_rating(lock_dir, strong=strong),
            trader_action=_dir_trade(lock_dir) if entry_ok else ta_schemas.TraderAction.HOLD,
            intervention_action="CONFIRM",
            confidence_adj=0.04 if strong else 0.025,
            bull_score=round(bull, 2),
            bear_score=round(10.0 - bull, 2),
            e4_class="CONTINUATION",
            e4_entry_ok=entry_ok,
            e4_sizing_vi=(
                ("2.0%–3.0% bankroll Fractional Kelly" if strong else "1.0%–2.0% bankroll")
                + f" (ask {_usd(e['poly_ask'])} ≤ P_max {_usd(e['p_max'])})"
                + ("" if (cont and cont["auto_signal_eligible"]) else "; R4 gated — chỉ cảnh báo, chưa tự động vào lệnh")
                if entry_ok
                else f"0% — chờ ask ≤ P_max {_usd(e['p_max'])} (hiện {_usd(e['poly_ask'])})"
            ),
            e4_reason_vi=(
                f"TIẾP DIỄN THẬT (CHƯA KIỆT SỨC): khóa {lock_dir} với P={conf*100:.1f}% (|z|={abs(e['z_dist']):.2f}σ, "
                f"CLV={e['clv_1m']:+.2f}, râu cản {e['opp_wick_ratio']*100:.0f}%, NTVI_align={e['ntvi_align']:+.2f}, "
                f"Z_VWAP60={e['z_vwap60']:+.2f}) — vượt bộ lọc Anti-Whipsaw (Train 76.3% / Val 75.4%)."
            ),
        )
    else:
        trap_cls = (
            "REVERSAL_TRAP" if (flags & _TRAP_FLAGS) else ("CHOP" if (flags & _CHOP_FLAGS) else "LOW_CONVICTION")
        )
        tilt = max(-0.95, min(0.95, (p_up - 0.5) * 10.0 * 0.35))
        label = {
            "REVERSAL_TRAP": "BẪY ĐẢO CHIỀU PHÚT 1",
            "CHOP": "CHOP SÁT STRIKE",
            "LOW_CONVICTION": "ĐỘ TIN CẬY CHƯA ĐỦ",
        }[trap_cls]
        sc.update(
            direction="NONE",
            rating=ta_schemas.PortfolioRating.HOLD,
            trader_action=ta_schemas.TraderAction.HOLD,
            intervention_action="DELAY_VETO",
            confidence_adj=-0.045,
            bull_score=round(5.0 + tilt, 2),
            bear_score=round(5.0 - tilt, 2),
            e4_class=trap_cls,
            e4_entry_ok=False,
            e4_sizing_vi="0% (Đứng ngoài — trì hoãn khóa @4p–3p30s)",
            e4_reason_vi=(
                f"{label}: trì hoãn khóa @4p–3p30s (P_{e['direction']}={conf*100:.1f}%, z={e['z_dist']:+.2f}σ, "
                f"râu ngược {e['opp_wick_ratio']*100:.0f}%, NTVI_align={e['ntvi_align']:+.2f}). Lý do: "
                + (" | ".join(t.rstrip(". ") for t in traps_vi[:4]) or e["lock_reason_vi"].rstrip(". ") or "vùng nhiễu")
                + "."
            ),
        )
    sc["net"] = round(float(sc["bull_score"]) - float(sc["bear_score"]), 2)
    sc["e4_traps_vi"] = traps_vi


def _e4_role_text(sc: dict[str, Any], ctx: LiveBTC5mContext, role: str) -> str:
    """Role-specific Vietnamese @4p-3p30 paragraph for every TradingAgents node (empty outside window)."""
    if not sc.get("is_4m30"):
        return ""
    e = sc.get("early")
    if e is None or sc.get("e4_class") is None:
        return f"\n\n**@4p–3p30s:** {sc.get('e4_reason_vi') or 'Chưa có dữ liệu Early4m30.'}"
    best = e["best_setup"]
    cls = sc["e4_class"]
    verdict = sc["intervention_action"]
    traps = " | ".join(sc.get("e4_traps_vi", [])[:4]) or "không phát hiện"
    head = f"\n\n**🎯 @4p–3p30s [{verdict} · {cls}]** "
    if role == "market":
        return head + (
            f"Nến phút 1: CLV={e['clv_1m']:+.2f}, thân {e['body_ratio']*100:.0f}%, râu trên {e['uw_ratio']*100:.0f}% / dưới {e['lw_ratio']*100:.0f}%, "
            f"ret_1m_z={e['ret_1m_z']:+.2f}, Z_VWAP60={e['z_vwap60']:+.2f}, BB%B={e['pct_b20']:.2f}, RSI(2)={e['rsi2']:.1f}. "
            f"Mô hình hiệu chỉnh {e['model_version']}: P(UP)={e['p_up']*100:.1f}% / P(DOWN)={e['p_down']*100:.1f}%. {sc['e4_reason_vi']}"
        )
    if role in ("news", "poly"):
        return head + (
            f"Polymarket @4p–3p30: ask={_usd(e['poly_ask'])} vs P_max={_usd(e['p_max'])}, "
            f"edge sau phí={('%+.4f' % e['poly_edge']) if e['poly_edge'] is not None else 'N/A'}, lệch Strike=${e['strike_gap_usd']:.1f}. "
            f"Setup tốt nhất: {best['setup_id'] + ' ' + best['direction'] + (' (ĐÃ KÍCH HOẠT)' if best['triggered'] else ' (chưa đạt giá)') if best else 'không có'}; "
            f"R4: {'đủ chuẩn Holdout' if best and best['auto_signal_eligible'] else 'vẫn khóa R4 (chưa Holdout EV>0), chỉ cảnh báo'}."
        )
    if role == "sentiment":
        return head + (
            f"Dòng tiền phút 1: Spot NTVI={e['spot_ntvi_1m']:+.2f}, Fut NTVI={e['fut_ntvi_1m']:+.2f}, NTVI_align={e['ntvi_align']:+.2f}, "
            f"Basis Z60={e['z_bs60']:+.2f}, số lần lắc qua Strike={e['subminute_flip_count']}. Cờ bẫy: {traps}."
        )
    if role == "bull":
        if sc["direction"] == "UP":
            return head + f"Phe Tăng được Hội đồng @4p–3p30 ủng hộ: {sc['e4_reason_vi']}"
        return head + f"Phe Tăng thừa nhận chưa đủ điều kiện mở TĂNG ở @4p–3p30s ({cls}); cờ rủi ro: {traps}."
    if role == "bear":
        if sc["direction"] == "DOWN":
            return head + f"Phe Giảm được Hội đồng @4p–3p30 ủng hộ: {sc['e4_reason_vi']}"
        return head + (
            f"Phe Giảm phản biện bẫy phút 1: râu ngược {e['opp_wick_ratio']*100:.0f}%, NTVI_align={e['ntvi_align']:+.2f}, "
            f"lắc Strike {e['subminute_flip_count']} lần — cờ: {traps}."
        )
    if role == "aggressive":
        return head + (
            f"Mạo hiểm: {'vào ngay ' + sc['direction'] + ' — ' + str(sc['e4_sizing_vi']) if sc['e4_entry_ok'] else 'sẵn sàng vào khi giá đạt chuẩn — ' + str(sc['e4_sizing_vi'])}."
        )
    if role == "conservative":
        return head + (
            f"Thận trọng: {'VETO đuổi lệnh — ' + sc['e4_reason_vi'] if verdict != 'CONFIRM' else 'chấp nhận khóa nhưng giữ cap P_max ' + _usd(e['p_max']) + ' và R4 gated khi chưa Holdout EV>0.'}"
        )
    if role == "neutral":
        return head + (
            f"Trung lập: phân loại {cls} → {verdict} ({sc['direction']}), điều chỉnh tin cậy {sc['confidence_adj']:+.1%}; khối lượng {sc['e4_sizing_vi']}."
        )
    return head + sc["e4_reason_vi"]


def _detect_prompt_role(messages: list[BaseMessage], run_manager: Any) -> str:
    node = ((run_manager.metadata or {}).get("langgraph_node") if run_manager else None) or ""
    joined = "\n".join(str(m.content) for m in messages).lower()
    if node in ("Market Analyst", "agent", "wrap_up") and ("get_verified_market_snapshot" in joined or "moving averages" in joined):
        return "market"
    if node in ("News Analyst", "agent", "wrap_up") and ("news researcher" in joined or "get_prediction_markets" in joined):
        return "news"
    if "bull analyst advocating" in joined or node == "Bull Researcher":
        return "bull"
    if "bear analyst making the case" in joined or node == "Bear Researcher":
        return "bear"
    if "aggressive risk analyst" in joined or node == "Aggressive Analyst":
        return "aggressive"
    if "conservative risk analyst" in joined or node == "Conservative Analyst":
        return "conservative"
    if "neutral risk analyst" in joined or node == "Neutral Analyst":
        return "neutral"
    if "research manager" in joined or node == "Research Manager":
        return "research_manager"
    if "proposed investment plan" in joined or node == "Trader":
        return "trader"
    if "portfolio manager" in joined or node == "Portfolio Manager":
        return "portfolio_manager"
    if node == "Sentiment Analyst" or "financial market sentiment analyst" in joined:
        return "sentiment"
    return "generic"


class QuantMicrostructureChatModel(BaseChatModel):
    """Deterministic zero-key quantitative LangChain ChatModel for BTC 5m TradingAgentsGraph."""

    tools: tuple[Any, ...] = ()
    llm_type_name: str = "quant_microstructure_btc5m"
    structured_schema: Optional[Any] = None

    @property
    def _llm_type(self) -> str:
        return self.llm_type_name

    def bind_tools(self, tools: Any, **kwargs: Any) -> "QuantMicrostructureChatModel":
        return self.model_copy(update={"tools": tuple(tools)})

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        return RunnableLambda(lambda prompt_input: self._structured_response(schema, prompt_input))

    def _structured_response(self, schema: Any, prompt_input: Any) -> Any:
        ctx = _get_active_ctx()
        if ctx is None:
            raise RuntimeError("No active LiveBTC5mContext for QuantMicrostructureChatModel")
        sc = _compute_council_scores(ctx)
        fv = ctx.fv
        probs = ctx.probs
        rec = sc["rec"]
        ct = sc["ct"]
        intra_pat = sc["intra_pat"]

        if schema is ta_schemas.SentimentReport:
            flow = sc["flow_score"]
            if flow >= 1.6:
                band = ta_schemas.SentimentBand.BULLISH
                score = min(9.5, 6.5 + flow * 0.6)
            elif flow >= 0.5:
                band = ta_schemas.SentimentBand.MILDLY_BULLISH
                score = 5.6 + min(0.8, flow * 0.4)
            elif flow <= -1.6:
                band = ta_schemas.SentimentBand.BEARISH
                score = max(0.5, 3.4 - abs(flow) * 0.6)
            elif flow <= -0.5:
                band = ta_schemas.SentimentBand.MILDLY_BEARISH
                score = 4.3 - min(0.8, abs(flow) * 0.4)
            elif abs(fv.fut_minus_spot_z - fv.cvd_zscore_60s) >= 1.5:
                band = ta_schemas.SentimentBand.MIXED
                score = 5.0
            else:
                band = ta_schemas.SentimentBand.NEUTRAL
                score = 5.0

            conf: Literal["low", "medium", "high"] = (
                "high"
                if (ctx.binance.spot_connected and ctx.binance.futures_connected)
                else ("medium" if ctx.binance.spot_connected else "low")
            )
            narrative = (
                f"Phân tích Dòng tiền & Tâm lý Vi cấu trúc BTC-USD (Phiên {ctx.epoch}, còn {ctx.tau_sec:.0f}s):\n"
                f"- Taker CVD 15s={fv.cvd_zscore_15s:+.2f}σ, CVD 60s={fv.cvd_zscore_60s:+.2f}σ, "
                f"Spot NTVI={fv.spot_ntvi_1m:+.2f}, Futures NTVI={fv.fut_ntvi_1m:+.2f}.\n"
                f"- L2 OBI tổng hợp={fv.obi_blended:+.2f}, Futures-Spot Z={fv.fut_minus_spot_z:+.2f}, Index-Spot Z={fv.idx_minus_spot_z:+.2f}.\n"
                f"- Trạng thái ngược xu thế: {ct.summary_vi}\n\n"
                f"| Chỉ số | Giá trị | Ý nghĩa |\n|---|---:|---|\n"
                f"| Taker CVD 15s / 60s | {fv.cvd_zscore_15s:+.2f}σ / {fv.cvd_zscore_60s:+.2f}σ | Áp lực mua/bán chủ động |\n"
                f"| L2 OBI / Basis Z | {fv.obi_blended:+.2f} / {fv.fut_minus_spot_z:+.2f} | Cân bằng sổ lệnh & dẫn dắt Futures |"
                + _e4_role_text(sc, ctx, "sentiment")
            )
            return ta_schemas.SentimentReport(
                overall_band=band,
                overall_score=round(score, 2),
                confidence=conf,
                narrative=narrative,
            )

        if schema is ta_schemas.ResearchPlan:
            rationale = (
                f"Tranh luận Bull ({sc['bull_score']:.1f}/10) vs Bear ({sc['bear_score']:.1f}/10) cho BTC-USD phiên {ctx.epoch} (@{ctx.stage_key}): "
                f"Xác suất hiệu chỉnh Student-t5 P(UP)={probs.p_cal_up*100:.1f}% (z_dist={fv.z_dist:+.2f}σ, mu_drift={probs.mu_drift_z:+.2f}σ), "
                f"điểm dòng tiền tổng hợp={sc['flow_score']:+.2f}. "
                f"Quy tắc @5:00 M2: {rec.rule_id} ({rec.action_label_vi}). "
                + (
                    f"Phát hiện kèo ngược xu thế @3:00 INTRA_B3_VWAP_WICK_tau180 -> {intra_pat.direction}."
                    if intra_pat is not None
                    else f"RSI(2)={ct.rsi2:.1f}, Z_VWAP60={ct.z_vwap:+.2f}."
                )
                + _e4_role_text(sc, ctx, "research_manager")
            )
            strategic = (
                f"Đề xuất {sc['rating'].value}: ưu tiên {'giữ kỷ luật lọc nhiễu WAIT' if sc['direction'] == 'NONE' else 'bám hướng ' + sc['direction']} "
                f"kèm kiểm tra {sc['poly_note']} và tuân thủ R4 Holdout Guardrails (chỉ tự động mở @5:00 B3_REV/D4_56 và @3:00 INTRA_B3 khi <= $0.28)."
                + (
                    f" @4p–3p30s: {sc['intervention_action']} ({sc['e4_class']}) — khối lượng {sc['e4_sizing_vi']}."
                    if sc.get("e4_class")
                    else ""
                )
            )
            return ta_schemas.ResearchPlan(
                recommendation=sc["rating"],
                rationale=rationale,
                strategic_actions=strategic,
            )

        if schema is ta_schemas.TraderProposal:
            spot = round(float(ctx.binance.spot_price or fv.spot_price), 2)
            strike = round(float(fv.active_strike or spot), 2)
            stop_px = round(strike - 35.0 if sc["direction"] == "UP" else strike + 35.0, 2)
            reasoning = (
                f"Chuyển hóa kế hoạch {sc['rating'].value} thành đề xuất {sc['trader_action'].value}: "
                f"Spot=${spot:,.2f} so với Strike=${strike:,.2f} (z_dist={fv.z_dist:+.2f}σ), "
                f"P_AI({probs.ai_dir})={max(probs.p_cal_up, probs.p_cal_down)*100:.1f}%, {sc['poly_note']}. "
                f"Can thiệp AI: {sc['intervention_action']} (điều chỉnh tin cậy {sc['confidence_adj']:+.1%})."
                + _e4_role_text(sc, ctx, "trader")
            )
            sizing = (
                str(sc["e4_sizing_vi"])
                if sc.get("e4_class")
                else (
                    "0% (Đứng ngoài lọc nhiễu)"
                    if sc["trader_action"] == ta_schemas.TraderAction.HOLD
                    else ("1.5% bankroll (Cẩn trọng cỡ mẫu nhỏ INTRA_B3 <= $0.28)" if intra_pat is not None else "2.0%–3.0% bankroll theo Fractional Kelly sau phí")
                )
            )
            return ta_schemas.TraderProposal(
                action=sc["trader_action"],
                reasoning=reasoning,
                entry_price=spot if spot > 0 else None,
                stop_loss=stop_px if stop_px > 0 else None,
                position_sizing=sizing,
            )

        if schema is ta_schemas.PortfolioDecision:
            spot = round(float(ctx.binance.spot_price or fv.spot_price), 2)
            exec_sum = (
                f"Phán quyết Hội đồng TradingAgents: **{sc['rating'].value}** "
                f"(Can thiệp: {sc['intervention_action']} | Hướng: {sc['direction']} | "
                f"Bull {sc['bull_score']:.1f} vs Bear {sc['bear_score']:.1f}). "
                f"{'@5:00 M2: ' + rec.action_label_vi + ' [' + rec.rule_id + ']. ' if rec.auto_signal_eligible else ''}"
                f"Tuân thủ R4 Holdout Guardrails (Mode A={ctx.holdout_guard.mode_a_enabled}, "
                f"Mode B={ctx.holdout_guard.mode_b_enabled}, Mode C={ctx.holdout_guard.mode_c_enabled})."
                + (f" @4p–3p30s: {sc['e4_reason_vi']}" if sc.get("e4_class") else "")
            )
            thesis = (
                f"1) Định lượng đa nguồn: Spot=${spot:,.2f}, Strike=${fv.active_strike:,.2f}, z_dist={fv.z_dist:+.2f}σ, "
                f"P(UP)={probs.p_cal_up*100:.1f}%, drift={probs.mu_drift_z:+.2f}σ, CVD15/60=({fv.cvd_zscore_15s:+.2f}, {fv.cvd_zscore_60s:+.2f})σ, "
                f"Fut-Spot Z={fv.fut_minus_spot_z:+.2f}, Idx-Spot Z={fv.idx_minus_spot_z:+.2f}.\n"
                f"2) Mẫu hình & Ngược xu thế: @5:00={rec.rule_id} (Holdout EV={rec.holdout_ev_post_fee}), "
                f"CT={ct.summary_vi}\n"
                f"3) Sổ lệnh & Phí: {sc['poly_note']}; Mode A/B/C vẫn khóa R4 mặc định."
                + (
                    "\n4) @4p–3p30s Early Scanner:" + _e4_role_text(sc, ctx, "poly").replace("\n\n", " ")
                    if sc.get("is_4m30")
                    else ""
                )
            )
            return ta_schemas.PortfolioDecision(
                rating=sc["rating"],
                executive_summary=exec_sum,
                investment_thesis=thesis,
                price_target=spot if spot > 0 else None,
                time_horizon="5 phút (Phiên BTC Polymarket)",
            )

        raise NotImplementedError(f"Unsupported structured schema: {schema}")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        ctx = _get_active_ctx()
        if ctx is None:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Chưa có ngữ cảnh BTC 5m."))]
            )

        # Tool-calling turn (exact max_tool_rounds=1 pattern, zero sleep)
        if self.tools and not isinstance(messages[-1], ToolMessage):
            trade_date = get_current_date()
            start_date = (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=7)).strftime(
                "%Y-%m-%d"
            )
            arg_pool = {
                "symbol": "BTC-USD",
                "ticker": "BTC-USD",
                "start_date": start_date,
                "end_date": trade_date,
                "curr_date": trade_date,
                "indicator": "rsi,macd,boll,atr,vwma",
                "look_back_days": 30,
                "topic": "BTC 5m Polymarket",
                "limit": 5,
            }
            calls = []
            for idx, tool_obj in enumerate(self.tools):
                props = tool_obj.tool_call_schema.model_json_schema().get("properties", {})
                calls.append(
                    {
                        "name": tool_obj.name,
                        "id": f"btc5m_call_{idx}",
                        "args": {k: v for k, v in arg_pool.items() if k in props},
                    }
                )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=calls))])

        role = _detect_prompt_role(messages, run_manager)
        sc = _compute_council_scores(ctx)
        fv = ctx.fv
        probs = ctx.probs
        ct = sc["ct"]
        rec = sc["rec"]
        spot = ctx.binance.spot_price or fv.spot_price
        strike = fv.active_strike or spot

        if role == "market":
            text = (
                f"### Báo Cáo Kỹ Thuật & Vi Cấu Trúc BTC-USD (Phiên {ctx.epoch} • Còn {ctx.tau_sec:.0f}s)\n"
                f"- Giá Spot hiện tại **${spot:,.2f}** vs Strike **${strike:,.2f}** (z_dist={fv.z_dist:+.2f}σ, biến động σ_1m={fv.sigma_1m*10000:.1f}bps, vol_ratio={fv.vol_ratio:.2f}x).\n"
                f"- Đa khung MTF={fv.mtf_score:+d} (1m:{fv.mtf_1m:+d}, 5m:{fv.mtf_5m:+d}, 15m:{fv.mtf_15m:+d}), RSI(2)={ct.rsi2:.1f}, BB%B={ct.bb_pct_b:.2f}, Z_VWAP60={ct.z_vwap:+.2f}.\n"
                f"- Xác suất Student-t5: P(UP)={probs.p_cal_up*100:.1f}% | P(DOWN)={probs.p_cal_down*100:.1f}% (mu_drift={probs.mu_drift_z:+.2f}σ).\n"
                f"- Bộ quét mẫu hình @5:00: **{rec.rule_id}** ({rec.action_label_vi}).\n\n"
                f"| Hạng mục | Chỉ số thực | Nhận định |\n|---|---:|---|\n"
                f"| Vị thế vs Strike | {fv.z_dist:+.2f}σ (${spot-strike:+.1f}) | {'Trên Strike' if fv.z_dist >= 0 else 'Dưới Strike'} |\n"
                f"| Ngược xu thế | Z_VWAP60={ct.z_vwap:+.2f}, RSI2={ct.rsi2:.1f} | {'Kích hoạt ' + ct.direction if ct.active else 'Bình thường'} |"
            )
        elif role == "news":
            ext_intel = (_EXTERNAL_INTEL_VAR.get("") or "").strip()
            ext_block = (
                f"\n\n🌐 **Tin tức BTC & Vĩ mô ngoài (Gemini Google Search):**\n{ext_intel}"
                if ext_intel
                else "\n\n🌐 **Tin tức ngoài / Vĩ mô:** Chưa gắn Gemini API Key — chỉ phân tích dữ liệu Binance/Polymarket nội bộ."
            )
            text = (
                f"### Báo Cáo Polymarket CLOB, Basis & R4 Holdout (BTC-USD)\n"
                f"- Thị trường Polymarket: {sc['poly_note']} (status={ctx.poly.status}, phí taker 0.05·p·(1-p)).\n"
                f"- Chênh lệch liên sàn: Index-Spot Z={fv.idx_minus_spot_z:+.2f}, Futures-Spot Z={fv.fut_minus_spot_z:+.2f}, Basis={fv.basis_bps:+.2f}bps.\n"
                f"- R4 Holdout Guardrails: Mode A/B/C vẫn TẮT mặc định do Holdout EV <= 0 ở độ trễ thực. "
                f"Chỉ 3 quy tắc M2 đạt chuẩn Holdout EV > 0: B3_VWAP240_Z2.0_S2.0_REV, D4_LOGIT_CONF_56 và INTRA_B3_VWAP_WICK_tau180 (cỡ mẫu Poly N=10).\n\n"
                f"| Nguồn | Trạng thái | Ghi chú |\n|---|---|---|\n"
                f"| Polymarket CLOB | {ctx.poly.status} | {sc['poly_note']} |\n"
                f"| Quy tắc @5:00 M2 | {rec.rule_id} | Eligible={rec.auto_signal_eligible} |"
                + ext_block
            )
        elif role == "sentiment":
            sent_report = self._structured_response(ta_schemas.SentimentReport, messages)
            text = ta_schemas.render_sentiment_report(sent_report)
        elif role == "bull":
            text = (
                f"Phe Tăng (Bull={sc['bull_score']:.1f}/10): Xác suất P(UP)={probs.p_cal_up*100:.1f}%, "
                f"vị thế z_dist={fv.z_dist:+.2f}σ, Futures-Spot Z={fv.fut_minus_spot_z:+.2f}, Index-Spot Z={fv.idx_minus_spot_z:+.2f}, "
                f"CVD15s={fv.cvd_zscore_15s:+.2f}σ, CVD60s={fv.cvd_zscore_60s:+.2f}σ, OBI={fv.obi_blended:+.2f}. "
                + (
                    f"Mẫu hình {rec.rule_id} ủng hộ TĂNG với Holdout WR {rec.holdout_wr*100:.1f}%."
                    if rec.auto_signal_eligible and rec.direction == "UP"
                    else (
                        "Kèo ngược xu thế INTRA_B3 @3:00 phát hiện râu rút chân dưới quá giãn VWAP -> kỳ vọng bật TĂNG."
                        if sc["intra_pat"] is not None and sc["intra_pat"].direction == "UP"
                        else "Động lực tăng cần giữ CVD60s dương và cách Strike >= 0.55σ để tránh quét râu."
                    )
                )
            )
        elif role == "bear":
            text = (
                f"Phe Giảm (Bear={sc['bear_score']:.1f}/10): Xác suất P(DOWN)={probs.p_cal_down*100:.1f}%, "
                f"rủi ro đảo chiều khi σ_1m={fv.sigma_1m*10000:.1f}bps, vol_ratio={fv.vol_ratio:.2f}x, "
                f"Z_VWAP60={ct.z_vwap:+.2f}, RSI(2)={ct.rsi2:.1f}, mu_drift={probs.mu_drift_z:+.2f}σ. "
                + (
                    f"Quy tắc {rec.rule_id} cảnh báo GIẢM (Holdout WR {rec.holdout_wr*100:.1f}%)."
                    if rec.auto_signal_eligible and rec.direction == "DOWN"
                    else "Cần cảnh giác rủi ro trượt giá Polymarket (spread + phí taker 5%·p·(1-p)) và bẫy sát Strike khiến tỷ lệ thắng thực suy giảm."
                )
            )
        elif role == "aggressive":
            text = (
                f"Phe Mạo Hiểm (Aggressive): Nếu độ lệch đạt |z_dist|={abs(fv.z_dist):.2f}σ hoặc có tín hiệu ngược xu thế "
                f"{'INTRA_B3_VWAP_WICK_tau180 (' + sc['intra_pat'].direction + ')' if sc['intra_pat'] else rec.rule_id}, "
                f"có thể tận dụng biên giá {sc['poly_note']} khi dòng tiền {sc['flow_score']:+.2f} đồng thuận để tối đa hóa kỳ vọng."
            )
        elif role == "conservative":
            text = (
                f"Phe Thận Trọng (Conservative): Kiểm tra chặt chẽ rủi ro R4 — "
                f"{'Phát hiện vùng sideway/sát Strike (σ=' + f'{fv.sigma_1m*10000:.1f}bps, |z|={abs(fv.z_dist):.2f}σ), đề nghị TRÌ HOÃN/VETO để tránh kèo 50/50.' if sc['is_low_vol_chop'] or sc['is_tight_coinflip'] else 'Giữ chặt cap giá share (<= $0.28 cho kèo ngược xu thế @3:00 cỡ mẫu nhỏ N=10, hoặc theo P_max sau phí) và không mở Mode A/B/C khi Holdout EV <= 0.'}"
            )
        elif role == "neutral":
            text = (
                f"Phe Trung Lập (Neutral): Cân bằng Bull ({sc['bull_score']:.1f}) vs Bear ({sc['bear_score']:.1f}) -> "
                f"Hành động hợp lý là **{sc['rating'].value}** ({sc['intervention_action']}, điều chỉnh tin cậy {sc['confidence_adj']:+.1%}), "
                f"chỉ xác nhận khi cả cấu trúc giá và Taker CVD/OBI cùng hội tụ."
            )
        elif role == "research_manager":
            plan = self._structured_response(ta_schemas.ResearchPlan, messages)
            text = ta_schemas.render_research_plan(plan)
        elif role == "trader":
            prop = self._structured_response(ta_schemas.TraderProposal, messages)
            text = ta_schemas.render_trader_proposal(prop)
        elif role == "portfolio_manager":
            dec = self._structured_response(ta_schemas.PortfolioDecision, messages)
            text = ta_schemas.render_pm_decision(dec)
        else:
            text = (
                f"**Rating**: {sc['rating'].value}\n\n"
                f"Phân tích BTC-USD phiên {ctx.epoch}: {sc['intervention_action']} -> {sc['direction']}."
            )

        if role in ("market", "news", "bull", "bear", "aggressive", "conservative", "neutral", "generic"):
            text += _e4_role_text(sc, ctx, role)

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# ---------------------------------------------------------------------------
# TradingAgentsBridge — Real TradingAgentsGraph + Async Non-Blocking Cache
# ---------------------------------------------------------------------------


class _QuantTierClient:
    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def get_llm(self) -> BaseChatModel:
        return self._model


class TradingAgentsBridge:
    """Thread-safe, async-cached bridge running real TauricResearch/TradingAgents 0.7.x graph."""

    def __init__(
        self,
        config: Optional[TradingAgentsConfig] = None,
        artifacts_dir: Optional[Path] = None,
        external_intel_provider: Optional[Callable[[], str]] = None,
    ) -> None:
        self.cfg = config or TradingAgentsConfig()
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else (BASE_DIR / "artifacts")
        self._external_intel_provider = external_intel_provider
        self.runtime_dir = self.artifacts_dir / "tradingagents_runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        (self.runtime_dir / "results").mkdir(parents=True, exist_ok=True)
        (self.runtime_dir / "cache").mkdir(parents=True, exist_ok=True)
        (self.runtime_dir / "memory").mkdir(parents=True, exist_ok=True)

        _install_live_router_adapters()

        self._cache_lock = threading.RLock()
        self._cache: dict[tuple[int, str], TradingAgentsEvaluation] = {}
        self._council_4m30: dict[tuple[int, str], Optional[dict[str, Any]]] = {}
        self._latest_eval: Optional[TradingAgentsEvaluation] = None
        self._inflight_keys: set[tuple[int, str]] = set()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        self._quant_graph: Optional[ta_trading_graph.TradingAgentsGraph] = None
        self._ext_graph: Optional[ta_trading_graph.TradingAgentsGraph] = None

    def set_external_intel_provider(self, provider: Optional[Callable[[], str]]) -> None:
        self._external_intel_provider = provider

    def reset_external_client(self) -> None:
        """Reset external LLM graph & evaluation caches after API key or external news updates."""
        with self._cache_lock:
            self._ext_graph = None
            self._cache.clear()
            self._council_4m30.clear()
            self._latest_eval = None

    def _has_external_llm_credentials(self) -> bool:
        if not self.cfg.use_external_llm_if_configured:
            return False
        keys = (
            "OPENAI_API_KEY",
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "ANTHROPIC_API_KEY",
            "TRADINGAGENTS_LLM_BACKEND_URL",
        )
        return any(bool(os.environ.get(k, "").strip()) for k in keys)

    def _build_ta_config(self) -> dict[str, Any]:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg.update(
            {
                "results_dir": str(self.runtime_dir / "results"),
                "data_cache_dir": str(self.runtime_dir / "cache"),
                "memory_log_path": str(self.runtime_dir / "memory" / "trading_memory.md"),
                "memory_log_max_entries": int(self.cfg.memory_log_max_entries),
                "max_debate_rounds": int(self.cfg.max_debate_rounds),
                "max_risk_discuss_rounds": int(self.cfg.max_risk_discuss_rounds),
                "max_tool_rounds": int(self.cfg.max_tool_rounds),
                "checkpoint_enabled": bool(self.cfg.checkpoint_enabled),
                "output_language": str(self.cfg.output_language),
            }
        )
        if os.environ.get("ANTHROPIC_API_KEY", "").strip() and not os.environ.get("OPENAI_API_KEY", "").strip():
            cfg["llm_provider"] = "anthropic"
            cfg["deep_think_llm"] = os.environ.get("TRADINGAGENTS_DEEP_THINK_LLM", "claude-sonnet-4-5")
            cfg["quick_think_llm"] = os.environ.get("TRADINGAGENTS_QUICK_THINK_LLM", "claude-haiku-4-5")
        elif (
            os.environ.get("GOOGLE_API_KEY", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
        ) and not os.environ.get("OPENAI_API_KEY", "").strip():
            cfg["llm_provider"] = "google"
            cfg["deep_think_llm"] = os.environ.get("TRADINGAGENTS_DEEP_THINK_LLM", "gemini-3.5-flash")
            cfg["quick_think_llm"] = os.environ.get("TRADINGAGENTS_QUICK_THINK_LLM", "gemini-3.5-flash-lite")
        return cfg

    def _get_quant_graph(self) -> ta_trading_graph.TradingAgentsGraph:
        if self._quant_graph is not None:
            return self._quant_graph
        ta_cfg = self._build_ta_config()
        orig_create = ta_trading_graph.create_tier_client
        quant_model = QuantMicrostructureChatModel()
        try:
            ta_trading_graph.create_tier_client = (
                lambda config, tier, **k: _QuantTierClient(quant_model)
            )
            graph = ta_trading_graph.TradingAgentsGraph(
                selected_analysts=tuple(self.cfg.selected_analysts),
                debug=False,
                config=ta_cfg,
            )
        finally:
            ta_trading_graph.create_tier_client = orig_create
        self._quant_graph = graph
        return graph

    def _get_external_graph(self) -> Optional[ta_trading_graph.TradingAgentsGraph]:
        if not self._has_external_llm_credentials():
            return None
        if self._ext_graph is not None:
            return self._ext_graph
        orig_create = ta_trading_graph.create_tier_client
        req_timeout = max(1.0, float(self.cfg.llm_timeout_sec))
        try:
            ta_cfg = self._build_ta_config()
            ta_trading_graph.create_tier_client = (
                lambda config, tier, **k: orig_create(
                    config, tier, timeout=req_timeout, max_retries=1, **k
                )
            )
            self._ext_graph = ta_trading_graph.TradingAgentsGraph(
                selected_analysts=tuple(self.cfg.selected_analysts),
                debug=False,
                config=ta_cfg,
            )
            return self._ext_graph
        except Exception as exc:
            logger.warning("External TradingAgents LLM client init failed (%s); falling back to QuantMicrostructureChatModel", exc)
            return None
        finally:
            ta_trading_graph.create_tier_client = orig_create

    def _parse_trader_action(self, trader_plan: str, fallback: str) -> str:
        low = (trader_plan or "").lower()
        if "final transaction proposal: **buy**" in low or "**action**: buy" in low:
            return "Buy"
        if "final transaction proposal: **sell**" in low or "**action**: sell" in low:
            return "Sell"
        if "final transaction proposal: **hold**" in low or "**action**: hold" in low:
            return "Hold"
        return fallback

    def _run_ext_with_timeout(
        self,
        ext_graph: ta_trading_graph.TradingAgentsGraph,
        ticker: str,
        trade_date: str,
        asset_type: str,
        timeout_sec: float,
    ) -> tuple[dict[str, Any], Any]:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ta-ext")
        ctx_copy = contextvars.copy_context()
        fut = pool.submit(ctx_copy.run, ext_graph.propagate, ticker, trade_date, asset_type=asset_type)
        try:
            return fut.result(timeout=max(0.05, float(timeout_sec)))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def evaluate_sync(self, ctx: LiveBTC5mContext) -> TradingAgentsEvaluation:
        """Run real TradingAgentsGraph.propagate('BNB-USD', trade_date) synchronously (thread-safe)."""
        global _ACTIVE_CTX
        t0 = time.perf_counter()
        if not _LEGACY_TA_AVAILABLE:
            return TradingAgentsEvaluation(
                available=True,
                ticker=self.cfg.ticker,
                asset_type=self.cfg.asset_type,
                trade_date=datetime.now(UTC).strftime("%Y-%m-%d"),
                epoch=ctx.epoch,
                stage_key=ctx.stage_key,
                evaluated_at=datetime.now(UTC).isoformat(),
                engine_mode="QUANT_MICROSTRUCTURE",
                rating="Hold",
                trader_action="Hold",
                direction="NONE",
                explanation_vi="Cloud lightweight mode: MacroRegimeGuard + Quant engine active.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cached=False,
            )
        ctx = _ensure_early_4m30(ctx)
        trade_date = get_current_date()
        sc = _compute_council_scores(ctx)

        engine_mode: Literal["QUANT_MICROSTRUCTURE", "EXTERNAL_LLM"] = "QUANT_MICROSTRUCTURE"
        error_detail: Optional[str] = None
        final_state: dict[str, Any] = {}
        signal = "Hold"

        ext_text = ""
        if callable(self._external_intel_provider):
            try:
                ext_text = str(self._external_intel_provider() or "").strip()
            except Exception:
                ext_text = ""

        with _GRAPH_EXEC_LOCK:
            token = _CTX_VAR.set(ctx)
            ext_token = _EXTERNAL_INTEL_VAR.set(ext_text)
            with _CTX_LOCK:
                prev_ctx = _ACTIVE_CTX
                _ACTIVE_CTX = ctx
            try:
                ext_graph = self._get_external_graph()
                if ext_graph is not None:
                    try:
                        final_state, signal = self._run_ext_with_timeout(
                            ext_graph,
                            self.cfg.ticker,
                            trade_date,
                            self.cfg.asset_type,
                            self.cfg.llm_timeout_sec,
                        )
                        engine_mode = "EXTERNAL_LLM"
                    except Exception as exc:
                        logger.warning(
                            "External TradingAgents LLM propagate failed (%s); safe fallback to QuantMicrostructureChatModel",
                            exc,
                        )
                        error_detail = f"External LLM fallback: {type(exc).__name__}"
                        final_state = {}

                if not final_state:
                    q_graph = self._get_quant_graph()
                    final_state, signal = q_graph.propagate(
                        self.cfg.ticker, trade_date, asset_type=self.cfg.asset_type
                    )
                    engine_mode = "QUANT_MICROSTRUCTURE"
            finally:
                with _CTX_LOCK:
                    _ACTIVE_CTX = prev_ctx
                _EXTERNAL_INTEL_VAR.reset(ext_token)
                _CTX_VAR.reset(token)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rating_str = str(signal if not is_review(str(signal)) else sc["rating"].value)
        trader_plan = str(final_state.get("trader_investment_plan") or "")

        inv_debate = final_state.get("investment_debate_state") or {}
        risk_debate = final_state.get("risk_debate_state") or {}

        market_rep = str(final_state.get("market_report") or "").strip()
        sent_rep = str(final_state.get("sentiment_report") or "").strip()
        news_rep = str(final_state.get("news_report") or "").strip()
        bull_hist = str(inv_debate.get("bull_history") or "").strip()
        bear_hist = str(inv_debate.get("bear_history") or "").strip()
        research_plan = str(final_state.get("investment_plan") or "").strip()
        agg_hist = str(risk_debate.get("aggressive_history") or "").strip()
        cons_hist = str(risk_debate.get("conservative_history") or "").strip()
        neut_hist = str(risk_debate.get("neutral_history") or "").strip()
        pm_dec = str(final_state.get("final_trade_decision") or "").strip()

        direction: Literal["UP", "DOWN", "NONE"]
        if engine_mode == "EXTERNAL_LLM" and not is_review(str(signal)):
            if rating_str in ("Buy", "Overweight"):
                direction = "UP"
            elif rating_str in ("Sell", "Underweight"):
                direction = "DOWN"
            elif rating_str == "Hold":
                direction = "NONE"
            else:
                direction = sc["direction"]
        else:
            direction = sc["direction"]
            if rating_str in ("Buy", "Overweight") and direction == "NONE":
                direction = "UP"
            elif rating_str in ("Sell", "Underweight") and direction == "NONE":
                direction = "DOWN"
            elif rating_str == "Hold":
                direction = "NONE"

        eff_intervention: Literal["CONFIRM", "DELAY_VETO", "COUNTER_TREND", "NEUTRAL"] = sc[
            "intervention_action"
        ]
        eff_conf_adj: float = float(sc["confidence_adj"])
        eff_bull: float = float(sc["bull_score"])
        eff_bear: float = float(sc["bear_score"])
        eff_net: float = float(sc["net"])

        if engine_mode == "EXTERNAL_LLM" and not is_review(str(signal)):
            if direction == "NONE":
                eff_intervention = (
                    "DELAY_VETO"
                    if (sc["is_low_vol_chop"] or sc["is_tight_coinflip"] or abs(ctx.fv.z_dist) < 0.50)
                    else "NEUTRAL"
                )
                eff_conf_adj = -0.045 if eff_intervention == "DELAY_VETO" else 0.0
                if sc["direction"] != "NONE":
                    eff_bull = 5.0
                    eff_bear = 5.0
                    eff_net = 0.0
            elif direction != sc["direction"]:
                eff_intervention = "COUNTER_TREND" if direction != ctx.probs.chart_dir else "CONFIRM"
                eff_conf_adj = 0.04 if rating_str in ("Buy", "Sell") else 0.02
                if direction == "UP":
                    eff_bull, eff_bear = (7.5, 2.5) if rating_str == "Buy" else (6.2, 3.8)
                else:
                    eff_bull, eff_bear = (2.5, 7.5) if rating_str == "Sell" else (3.8, 6.2)
                eff_net = round(eff_bull - eff_bear, 2)

        # @4p-3p30 frozen anti-whipsaw guard: an external LLM may agree or abstain, but cannot
        # override the Train/Val-validated DELAY_VETO / CONFIRM / COUNTER_TREND verdict direction.
        e4_active = bool(sc.get("is_4m30") and sc.get("e4_class"))
        e4_override_note = ""
        if e4_active and engine_mode == "EXTERNAL_LLM" and direction != sc["direction"]:
            e4_override_note = (
                f" External LLM ({rating_str}->{direction}) bị ghi đè bởi bộ lọc @4p–3p30s đã đóng băng "
                f"({sc['intervention_action']} -> {sc['direction']})."
            )
            direction = sc["direction"]
            rating_str = sc["rating"].value
            eff_intervention = sc["intervention_action"]
            eff_conf_adj = float(sc["confidence_adj"])
            eff_bull, eff_bear, eff_net = float(sc["bull_score"]), float(sc["bear_score"]), float(sc["net"])
        elif e4_active and engine_mode == "EXTERNAL_LLM" and sc["intervention_action"] == "DELAY_VETO":
            eff_intervention = "DELAY_VETO"
            eff_conf_adj = float(sc["confidence_adj"])

        fallback_trader = (
            (sc["trader_action"].value if e4_override_note else
             ("Buy" if direction == "UP" else ("Sell" if direction == "DOWN" else "Hold")))
            if (engine_mode == "EXTERNAL_LLM" and not is_review(str(signal)))
            else sc["trader_action"].value
        )
        trader_action = (
            sc["trader_action"].value if e4_override_note else self._parse_trader_action(trader_plan, fallback_trader)
        )

        e4 = sc.get("early") if e4_active else None
        analyst_summary_vi = (
            f"Market: Spot ${ctx.binance.spot_price:,.2f} (z={ctx.fv.z_dist:+.2f}σ, P(UP)={ctx.probs.p_cal_up*100:.1f}%) | "
            f"Orderflow: CVD15={ctx.fv.cvd_zscore_15s:+.2f}σ, OBI={ctx.fv.obi_blended:+.2f}, Fut-Spot={ctx.fv.fut_minus_spot_z:+.2f} | "
            f"Poly: {sc['poly_note']}."
            + (
                f" | @4p–3p30: P(UP)={e4['p_up']*100:.1f}%, lock={e4['lock_verdict']}, "
                f"ask {_usd(e4['poly_ask'])} vs P_max {_usd(e4['p_max'])}."
                if e4
                else ""
            )
        )
        risk_debate_vi = " | ".join(
            part for part in (agg_hist, neut_hist, cons_hist) if part
        )

        explanation_vi = (
            f"Hội đồng TradingAgents ({engine_mode}) chấm **{rating_str}** | Đề xuất Trader: **{trader_action}** | "
            f"Can thiệp: **{eff_intervention}** ({direction}, điều chỉnh {eff_conf_adj:+.1%}). "
            f"Bull {eff_bull:.1f} vs Bear {eff_bear:.1f}. "
            + (
                f"🎯 @4p–3p30s [{sc['e4_class']}]: {sc['e4_reason_vi']} Khối lượng: {sc['e4_sizing_vi']}.{e4_override_note}"
                if e4_active
                else f"{ctx.pattern_scan.post_round_rec.action_label_vi} [{ctx.pattern_scan.post_round_rec.rule_id}]."
            )
        )

        council_4m30: Optional[dict[str, Any]] = None
        if sc.get("is_4m30"):
            best = e4["best_setup"] if e4 else None
            council_4m30 = {
                "active": e4_active,
                "verdict": eff_intervention if e4_active else None,
                "verdict_class": sc.get("e4_class"),
                "direction": direction,
                "entry_ok": bool(sc.get("e4_entry_ok")),
                "reason_vi": sc.get("e4_reason_vi", ""),
                "sizing_vi": sc.get("e4_sizing_vi"),
                "traps_vi": list(sc.get("e4_traps_vi", [])),
                "p_up_4m30": e4["p_up"] if e4 else None,
                "confidence_4m30": e4["conf"] if e4 else None,
                "lock_verdict": e4["lock_verdict"] if e4 else None,
                "lock_direction": e4["lock_direction"] if e4 else None,
                "poly_ask_4m30": e4["poly_ask"] if e4 else None,
                "p_max_4m30": e4["p_max"] if e4 else None,
                "poly_edge_4m30": e4["poly_edge"] if e4 else None,
                "best_setup_id": best["setup_id"] if best else None,
                "best_setup_triggered": bool(best["triggered"]) if best else False,
                "auto_signal_eligible": bool(best["auto_signal_eligible"]) if best else False,
                "external_overridden": bool(e4_override_note),
            }
        with self._cache_lock:
            self._council_4m30[(ctx.epoch, ctx.stage_key)] = council_4m30

        extra_fields: dict[str, Any] = {}
        if "council_4m30" in getattr(TradingAgentsEvaluation, "model_fields", {}):
            extra_fields["council_4m30"] = council_4m30

        ev = TradingAgentsEvaluation(
            available=True,
            ticker=self.cfg.ticker,
            asset_type=self.cfg.asset_type,
            trade_date=trade_date,
            epoch=ctx.epoch,
            stage_key=ctx.stage_key,
            evaluated_at=datetime.now(UTC).isoformat(),
            engine_mode=engine_mode,
            rating=rating_str,
            trader_action=trader_action,
            direction=direction,
            bull_score=eff_bull,
            bear_score=eff_bear,
            bull_vs_bear_score=eff_net,
            analyst_summary_vi=analyst_summary_vi,
            market_report_vi=market_rep,
            sentiment_report_vi=sent_rep,
            news_report_vi=news_rep,
            bull_summary_vi=bull_hist,
            bear_summary_vi=bear_hist,
            research_plan_vi=research_plan,
            trader_proposal_vi=trader_plan,
            risk_debate_vi=risk_debate_vi,
            aggressive_risk_vi=agg_hist,
            conservative_risk_vi=cons_hist,
            neutral_risk_vi=neut_hist,
            portfolio_decision_vi=pm_dec,
            intervention_action=eff_intervention,
            confidence_adj=eff_conf_adj,
            explanation_vi=explanation_vi,
            latency_ms=latency_ms,
            cached=False,
            error_detail=error_detail,
            **extra_fields,
        )

        with self._cache_lock:
            self._cache[(ctx.epoch, ctx.stage_key)] = ev
            self._latest_eval = ev
            # Keep cache bounded to recent epochs
            if len(self._cache) > 64:
                self._cache = {
                    k: v for k, v in self._cache.items() if k[0] >= ctx.epoch - 1800
                }
            if len(self._council_4m30) > 64:
                self._council_4m30 = {
                    k: v for k, v in self._council_4m30.items() if k[0] >= ctx.epoch - 1800
                }
        return ev

    def get_council_4m30(self, epoch: int, stage_key: str) -> Optional[dict[str, Any]]:
        """@4p-3p30 council verdict dict for (epoch, stage_key) — O(1), safe for the 1Hz loop."""
        with self._cache_lock:
            hit = self._council_4m30.get((epoch, stage_key))
            return dict(hit) if hit is not None else None

    async def evaluate_async(
        self, ctx: LiveBTC5mContext, force: bool = False
    ) -> TradingAgentsEvaluation:
        key = (ctx.epoch, ctx.stage_key)
        if not force:
            with self._cache_lock:
                hit = self._cache.get(key)
                if hit is not None:
                    return hit.model_copy(update={"cached": True})
        return await asyncio.to_thread(self.evaluate_sync, ctx)

    def get_cached_or_schedule(
        self, ctx: LiveBTC5mContext, allow_schedule: bool = True
    ) -> Optional[TradingAgentsEvaluation]:
        """Zero-blocking (<1ms) cache lookup for 1Hz WS loop; schedules async graph run in background."""
        key = (ctx.epoch, ctx.stage_key)
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                return hit.model_copy(update={"cached": True})
            already_inflight = key in self._inflight_keys
            latest_same_epoch = (
                self._latest_eval.model_copy(update={"cached": True})
                if (self._latest_eval is not None and self._latest_eval.epoch == ctx.epoch)
                else None
            )
            if allow_schedule and not already_inflight:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None:
                    self._inflight_keys.add(key)
                    task = loop.create_task(self._run_background(ctx))
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._bg_tasks.discard)
            return latest_same_epoch

    async def _run_background(self, ctx: LiveBTC5mContext) -> None:
        key = (ctx.epoch, ctx.stage_key)
        try:
            await asyncio.to_thread(self.evaluate_sync, ctx)
        except Exception as exc:
            logger.warning("Background TradingAgents evaluation failed (%s): %s", key, exc)
        finally:
            with self._cache_lock:
                self._inflight_keys.discard(key)

    def get_latest(self) -> Optional[TradingAgentsEvaluation]:
        with self._cache_lock:
            return self._latest_eval

    async def close(self) -> None:
        tasks = list(self._bg_tasks)
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._bg_tasks.clear()
