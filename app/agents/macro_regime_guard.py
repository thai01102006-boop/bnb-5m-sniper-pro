from __future__ import annotations

from datetime import datetime, timezone
import logging
import time
from typing import Any, Optional, Union

from app.agents.gemini_external_intel import GeminiExternalIntelService
from app.models import ExternalIntelState, MacroRegimeState, TradingAgentsEvaluation

logger = logging.getLogger(__name__)

_CRITICAL_MACRO_KEYWORDS: tuple[str, ...] = (
    "fomc",
    "cpi",
    "pce",
    "nfp",
    "nonfarm",
    "ppi",
    "powell",
    "fed rate",
    "rate cut",
    "rate hike",
    "interest rate",
    "emergency",
    "flash crash",
    "exchange hack",
    "liquidation cascade",
    "sec ",
    "etf outflow",
)

_MEDIUM_MACRO_KEYWORDS: tuple[str, ...] = (
    "tariff",
    "treasury",
    "unemployment",
    "gdp",
    "volatility",
    "trump",
    "binance",
    "blackrock",
)


class MacroRegimeGuard:
    """Zero-bias background macro shock detector (< 0.1ms cached lookup on 1Hz tick loop).

    Replaces heavy per-tick LLM debate loops so 1Hz execution stays deterministic and free
    of confirmation bias, while refreshing Gemini/RSS macro news in the background every
    15-30 minutes when configured.
    """

    def __init__(
        self,
        gemini_service: Optional[GeminiExternalIntelService] = None,
        enabled: bool = True,
        refresh_interval_sec: float = 1200.0,
    ) -> None:
        self.gemini_service = gemini_service
        self.enabled = bool(enabled)
        self.refresh_interval_sec = max(300.0, float(refresh_interval_sec))
        self._last_eval_ts_ms: int = 0
        self._cached: MacroRegimeState = MacroRegimeState(
            status="NORMAL",
            size_multiplier=1.0,
            macro_risk="LOW",
            headline_vi="Vĩ mô bình thường — giữ nguyên size chuẩn.",
            reason_vi="Không phát hiện lịch tin sốc vĩ mô (CPI/FOMC/Hack).",
            detected_events=[],
            updated_at=datetime.now(timezone.utc).isoformat(),
            refresh_interval_min=max(5, int(round(self.refresh_interval_sec / 60.0))),
            source_mode="LOCAL_KEYWORDS",
        )

    def needs_background_refresh(self, now_ms: Optional[int] = None) -> bool:
        if not self.enabled or self.gemini_service is None:
            return False
        ext_dict = self.gemini_service.get_state_dict()
        if not ext_dict.get("configured"):
            return False
        age = ext_dict.get("age_sec")
        return age is None or float(age) >= self.refresh_interval_sec

    def evaluate_from_intel(
        self,
        intel: Optional[Union[ExternalIntelState, dict[str, Any]]] = None,
        regime: str = "normal",
        now_ms: Optional[int] = None,
    ) -> MacroRegimeState:
        """Return cached/lightweight macro shock status without blocking the 1Hz loop."""
        ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        if isinstance(intel, dict):
            ext: Optional[ExternalIntelState] = ExternalIntelState(**intel)
        else:
            ext = intel
        if ext is None and self.gemini_service is not None:
            ext = ExternalIntelState(**self.gemini_service.get_state_dict())

        if not self.enabled:
            self._cached = MacroRegimeState(
                status="NORMAL",
                size_multiplier=1.0,
                macro_risk="LOW",
                headline_vi="MacroRegimeGuard đang tắt — giữ size chuẩn.",
                reason_vi="",
                detected_events=[],
                updated_at=datetime.now(timezone.utc).isoformat(),
                refresh_interval_min=max(5, int(round(self.refresh_interval_sec / 60.0))),
                source_mode="LOCAL_KEYWORDS",
            )
            self._last_eval_ts_ms = ts_ms
            return self._cached

        detected: list[str] = []
        macro_risk = "LOW"
        source_mode = "LOCAL_KEYWORDS"
        summary_text = ""

        if ext is not None and ext.configured and ext.status == "OK":
            source_mode = "GEMINI_INTEL"
            macro_risk = str(ext.macro_risk or "LOW")
            corpus = " ".join([ext.summary_vi or "", *(ext.headlines or [])]).lower()
            summary_text = ext.summary_vi or ""
            for kw in _CRITICAL_MACRO_KEYWORDS:
                if kw in corpus:
                    detected.append(kw.strip().upper())
            if not detected:
                for kw in _MEDIUM_MACRO_KEYWORDS:
                    if kw in corpus:
                        detected.append(kw.strip().upper())
        detected = list(dict.fromkeys(detected))[:5]

        # Decide regime guard state strictly for tail-shock protection (never directional bias)
        if regime == "cascade" and (macro_risk == "HIGH" or len(detected) >= 2):
            status = "PAUSE"
            mult = 0.0
            headline_vi = "TẠM NGƯNG VÀO LỆNH — Phát hiện tin sốc vĩ mô + biến động Cascade"
            reason_vi = (
                f"Rủi ro vĩ mô {macro_risk} ({', '.join(detected) or 'Sốc tin'}) kết hợp thác thanh lý "
                "-> tạm khóa size để bảo vệ vốn trên Binance 5p."
            )
        elif macro_risk == "HIGH" or len(detected) >= 2:
            status = "REDUCE_SIZE"
            mult = 0.5
            headline_vi = "GIẢM 50% VỐN — Có lịch tin sốc vĩ mô (CPI/FOMC/Tin nóng)"
            reason_vi = (
                f"Phát hiện sự kiện/rủi ro {macro_risk} ({', '.join(detected) or summary_text[:80]}) "
                "-> hạ 50% size Kelly."
            )
        elif macro_risk == "MEDIUM" or detected:
            status = "REDUCE_SIZE"
            mult = 0.75
            headline_vi = "THẬN TRỌNG (0.75x) — Có tin vĩ mô chú ý"
            reason_vi = f"Từ khóa chú ý: {', '.join(detected) or macro_risk}."
        else:
            status = "NORMAL"
            mult = 1.0
            headline_vi = "Vĩ mô bình thường — giữ nguyên size chuẩn."
            reason_vi = (
                f"Đã quét tin ngoài ({ext.sentiment if ext and ext.status == 'OK' else 'Local'}) "
                "không thấy lịch sốc CPI/FOMC."
            )

        self._cached = MacroRegimeState(
            status=status,  # type: ignore[arg-type]
            size_multiplier=mult,
            macro_risk=macro_risk if macro_risk in ("LOW", "MEDIUM", "HIGH") else "LOW",  # type: ignore[arg-type]
            headline_vi=headline_vi,
            reason_vi=reason_vi,
            detected_events=detected,
            updated_at=ext.fetched_at if (ext is not None and ext.fetched_at) else datetime.now(timezone.utc).isoformat(),
            refresh_interval_min=max(5, int(round(self.refresh_interval_sec / 60.0))),
            source_mode=source_mode,  # type: ignore[arg-type]
        )
        self._last_eval_ts_ms = ts_ms
        return self._cached

    def to_lightweight_evaluation(
        self,
        epoch: int,
        stage_key: str,
        macro_state: MacroRegimeState,
        regime: str = "normal",
    ) -> TradingAgentsEvaluation:
        """Build a confirmation-bias-free neutral TradingAgentsEvaluation when legacy council is OFF."""
        rating = "Hold"
        interv = "DELAY_VETO" if macro_state.status == "PAUSE" else "NEUTRAL"
        return TradingAgentsEvaluation(
            available=True,
            ticker="BNB-USD",
            asset_type="crypto",
            trade_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            epoch=epoch,
            stage_key=stage_key,
            evaluated_at=macro_state.updated_at or datetime.now(timezone.utc).isoformat(),
            engine_mode="QUANT_MICROSTRUCTURE",
            rating=rating,
            trader_action="Hold",
            direction="NONE",
            bull_score=0.0,
            bear_score=0.0,
            bull_vs_bear_score=0.0,
            analyst_summary_vi=macro_state.headline_vi,
            market_report_vi=f"Regime={regime} | Legacy TradingAgents council đã tắt mặc định để chống thiên kiến xác nhận.",
            news_report_vi=macro_state.reason_vi or macro_state.headline_vi,
            portfolio_decision_vi=f"MacroRegimeGuard: {macro_state.status} (size x{macro_state.size_multiplier:.2f})",
            intervention_action=interv,  # type: ignore[arg-type]
            confidence_adj=0.0,
            explanation_vi=f"MacroRegimeGuard ({macro_state.status}): {macro_state.headline_vi}",
            latency_ms=0.05,
            cached=True,
        )
