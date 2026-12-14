from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal, Optional
import xml.etree.ElementTree as ET
import httpx

logger = logging.getLogger(__name__)

ALLOWED_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-pro-preview",
    "gemini-flash-latest",
    "gemini-pro-latest",
)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_LEGACY_MODEL_MAP: dict[str, str] = {
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini-2.0-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-pro": "gemini-3.5-flash",
}
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _normalize_model(raw_model: Optional[str]) -> str:
    s = str(raw_model or "").strip()
    if s in _LEGACY_MODEL_MAP:
        return _LEGACY_MODEL_MAP[s]
    if s in ALLOWED_GEMINI_MODELS:
        return s
    return DEFAULT_GEMINI_MODEL


def mask_api_key(key: str) -> str:
    s = str(key or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:6]}...{s[-4:]}"


def _sanitize_url(uri: Any) -> str:
    raw = str(uri or "").strip()
    if raw.startswith("https://") or raw.startswith("http://"):
        return raw
    return ""


def _redact_key(text: str, api_key: str) -> str:
    out = str(text or "")
    key = str(api_key or "").strip()
    if key and key in out:
        out = out.replace(key, mask_api_key(key))
    return out


def _strip_json_fences(raw_text: str) -> str:
    s = str(raw_text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _parse_gemini_intel_payload(raw_text: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    parsed: Optional[dict[str, Any]] = None
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = None

    if parsed is not None:
        raw_sent = str(parsed.get("sentiment") or "NEUTRAL").strip().upper()
        sentiment: Literal["BULLISH", "BEARISH", "NEUTRAL"] = (
            raw_sent if raw_sent in ("BULLISH", "BEARISH", "NEUTRAL") else "NEUTRAL"
        )
        raw_risk = str(parsed.get("macro_risk") or "LOW").strip().upper()
        macro_risk: Literal["LOW", "MEDIUM", "HIGH"] = (
            raw_risk if raw_risk in ("LOW", "MEDIUM", "HIGH") else "LOW"
        )
        summary_vi = str(parsed.get("summary_vi") or "").strip()
        raw_hl = parsed.get("headlines") or []
        headlines = [str(x).strip() for x in raw_hl if str(x).strip()][:5]
        if not summary_vi and headlines:
            summary_vi = headlines[0]
        return {
            "sentiment": sentiment,
            "macro_risk": macro_risk,
            "summary_vi": summary_vi[:900],
            "headlines": [h[:240] for h in headlines],
        }

    # Plain-text fallback
    lines = [ln.lstrip("-*• ").strip() for ln in cleaned.splitlines() if ln.strip()]
    summary_vi = " ".join(lines[:2])[:900] if lines else "Đã nhận phản hồi từ Gemini."
    headlines = [ln[:240] for ln in lines[:5]]
    low = cleaned.lower()
    macro_risk = "HIGH" if any(k in low for k in ("fomc", "cpi", "nfp", "ppi", "powell", "fed")) else "LOW"
    return {
        "sentiment": "NEUTRAL",
        "macro_risk": macro_risk,
        "summary_vi": summary_vi,
        "headlines": headlines,
    }


def _extract_grounding_sources(resp_json: dict[str, Any]) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    cands = resp_json.get("candidates") or []
    if not cands or not isinstance(cands[0], dict):
        return sources
    gm = cands[0].get("groundingMetadata") or {}
    chunks = gm.get("groundingChunks") or []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        web = chunk.get("web") or {}
        if not isinstance(web, dict):
            continue
        uri = _sanitize_url(web.get("uri"))
        if not uri or uri in seen_urls:
            continue
        seen_urls.add(uri)
        title = str(web.get("title") or uri).strip()[:120]
        sources.append({"title": title, "uri": uri})
        if len(sources) >= 5:
            break
    return sources


def _parse_rss_items(xml_text: str, max_items: int = 5) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return items
    for el in root.findall(".//item"):
        title = str(el.findtext("title") or "").strip()
        link = _sanitize_url(el.findtext("link"))
        pub = str(el.findtext("pubDate") or "").strip()
        if not title:
            continue
        items.append({"title": title[:180], "uri": link, "pub": pub[:40]})
        if len(items) >= max_items:
            break
    return items


async def _fetch_public_btc_context(timeout_sec: float = 5.0) -> tuple[str, list[dict[str, str]]]:
    """Fetch live Fear & Greed + BTC/Macro RSS feeds when Gemini google_search quota is unavailable."""
    headers = {"User-Agent": "BTC5mSniperPro/1.0"}
    lines: list[str] = []
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    async with httpx.AsyncClient(timeout=timeout_sec, follow_redirects=True, headers=headers) as client:
        fng_task = client.get("https://api.alternative.me/fng/?limit=1")
        ct_task = client.get("https://cointelegraph.com/rss/tag/bitcoin")
        gn_task = client.get(
            "https://news.google.com/rss/search?q=Bitcoin+OR+CPI+OR+FOMC+when:1d&hl=en-US&gl=US&ceid=US:en"
        )
        results = await asyncio.gather(fng_task, ct_task, gn_task, return_exceptions=True)

    fng_res, ct_res, gn_res = results
    if isinstance(fng_res, httpx.Response) and fng_res.status_code == 200:
        try:
            data_row = (fng_res.json().get("data") or [])[0]
            lines.append(
                f"- Fear & Greed Index hôm nay: {data_row.get('value')}/100 ({data_row.get('value_classification')})."
            )
            sources.append({"title": "Alternative.me Fear & Greed", "uri": "https://alternative.me/crypto/fear-and-greed-index/"})
            seen_urls.add("https://alternative.me/crypto/fear-and-greed-index/")
        except Exception:
            pass

    for label, res_obj, cap in (
        ("Cointelegraph BTC", ct_res, 5),
        ("Google News Macro/BTC", gn_res, 4),
    ):
        if isinstance(res_obj, httpx.Response) and res_obj.status_code == 200:
            rss_items = _parse_rss_items(res_obj.text, max_items=cap)
            for it in rss_items:
                pub_part = f" ({it['pub']})" if it.get("pub") else ""
                lines.append(f"- [{label}] {it['title']}{pub_part}")
                uri = it.get("uri") or ""
                if uri and uri not in seen_urls and len(sources) < 5:
                    seen_urls.add(uri)
                    sources.append({"title": it["title"][:90], "uri": uri})

    return ("\n".join(lines), sources[:5])


class GeminiExternalIntelService:
    """Thread-safe Gemini API key vault + external BTC/macro news intelligence fetcher."""

    def __init__(
        self,
        data_dir: Path,
        ttl_sec: float = 180.0,
        timeout_sec: float = 15.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.key_file = self.data_dir / ".gemini_api_key"
        self.ttl_sec = max(30.0, float(ttl_sec))
        self.timeout_sec = max(3.0, float(timeout_sec))

        self._lock = threading.RLock()
        self._api_key: str = ""
        self._injected_env_key: str = ""
        self._model: str = DEFAULT_GEMINI_MODEL
        self._use_for_trading_agents: bool = False
        self._status: Literal["DISABLED", "READY", "FETCHING", "OK", "ERROR"] = "DISABLED"
        self._fetched_at: str = ""
        self._fetched_mono: float = 0.0
        self._sentiment: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
        self._macro_risk: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
        self._summary_vi: str = ""
        self._headlines: list[str] = []
        self._sources: list[dict[str, str]] = []
        self._error_detail: Optional[str] = None

        self._load_initial_config()

    def _load_initial_config(self) -> None:
        loaded_key = ""
        loaded_model = DEFAULT_GEMINI_MODEL
        loaded_use_ta = False
        needs_persist = False

        if self.key_file.exists():
            try:
                raw = self.key_file.read_text(encoding="utf-8").strip()
                if raw.startswith("{"):
                    obj = json.loads(raw)
                    loaded_key = str(obj.get("api_key") or "").strip()
                    raw_m = str(obj.get("model") or DEFAULT_GEMINI_MODEL).strip()
                    loaded_model = _normalize_model(raw_m)
                    if loaded_key and loaded_model != raw_m:
                        needs_persist = True
                    loaded_use_ta = bool(obj.get("use_for_trading_agents", False))
                else:
                    loaded_key = raw
            except Exception as exc:
                logger.warning("Failed reading %s: %s", self.key_file, exc)

        if not loaded_key:
            env_k = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
            if env_k:
                loaded_key = env_k
                loaded_use_ta = True

        self._api_key = loaded_key
        self._model = loaded_model
        self._use_for_trading_agents = loaded_use_ta
        self._status = "READY" if self._api_key else "DISABLED"
        if needs_persist:
            self._persist_file()
        if self._api_key and self._use_for_trading_agents:
            self._sync_env_for_trading_agents()

    def _sync_env_for_trading_agents(self) -> None:
        if self._api_key and self._use_for_trading_agents:
            os.environ["GEMINI_API_KEY"] = self._api_key
            os.environ["GOOGLE_API_KEY"] = self._api_key
            os.environ["TRADINGAGENTS_QUICK_THINK_LLM"] = self._model
            os.environ["TRADINGAGENTS_DEEP_THINK_LLM"] = self._model
            self._injected_env_key = self._api_key
        elif self._injected_env_key:
            for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                if os.environ.get(k, "").strip() == self._injected_env_key:
                    os.environ.pop(k, None)
            self._injected_env_key = ""

    def _persist_file(self) -> None:
        if not self._api_key:
            if self.key_file.exists():
                try:
                    self.key_file.unlink()
                except Exception:
                    pass
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "api_key": self._api_key,
            "model": self._model,
            "use_for_trading_agents": bool(self._use_for_trading_agents),
        }
        self.key_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def is_configured(self) -> bool:
        with self._lock:
            return bool(self._api_key)

    def should_refresh(self, force: bool = False) -> bool:
        with self._lock:
            if not self._api_key:
                return False
            if force or self._fetched_mono <= 0.0:
                return True
            return (time.monotonic() - self._fetched_mono) >= self.ttl_sec

    def configure(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        use_for_trading_agents: Optional[bool] = None,
        clear: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if model is not None:
                self._model = _normalize_model(model)

            if use_for_trading_agents is not None:
                self._use_for_trading_agents = bool(use_for_trading_agents)

            if clear or (api_key is not None and not str(api_key).strip()):
                old_key = self._api_key
                self._api_key = ""
                for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    if old_key and os.environ.get(env_name, "").strip() == old_key:
                        os.environ.pop(env_name, None)
                self._injected_env_key = ""
                self._status = "DISABLED"
                self._fetched_at = ""
                self._fetched_mono = 0.0
                self._sentiment = "NEUTRAL"
                self._macro_risk = "LOW"
                self._summary_vi = ""
                self._headlines = []
                self._sources = []
                self._error_detail = None
                self._persist_file()
                return self.get_state_dict()

            if api_key is not None:
                self._api_key = str(api_key).strip()
                self._fetched_mono = 0.0
                self._error_detail = None

            if self._api_key:
                if self._status == "DISABLED":
                    self._status = "READY"
                self._sync_env_for_trading_agents()
                self._persist_file()
            return self.get_state_dict()

    def get_state_dict(self) -> dict[str, Any]:
        with self._lock:
            age: Optional[float] = None
            if self._fetched_mono > 0.0:
                age = round(max(0.0, time.monotonic() - self._fetched_mono), 1)
            return {
                "configured": bool(self._api_key),
                "masked_key": mask_api_key(self._api_key),
                "model": self._model,
                "use_for_trading_agents": bool(self._use_for_trading_agents),
                "status": self._status,
                "fetched_at": self._fetched_at,
                "age_sec": age,
                "sentiment": self._sentiment,
                "macro_risk": self._macro_risk,
                "summary_vi": self._summary_vi,
                "headlines": list(self._headlines),
                "sources": [dict(s) for s in self._sources],
                "error_detail": self._error_detail,
            }

    def format_for_trading_agents(self) -> str:
        with self._lock:
            if not self._api_key or self._status != "OK" or not (self._summary_vi or self._headlines):
                return ""
            age_txt = (
                f"{max(0, int(time.monotonic() - self._fetched_mono))}s trước"
                if self._fetched_mono > 0
                else "vừa xong"
            )
            lines = [
                f"Trạng thái: {self._sentiment} | Rủi ro tin vĩ mô: {self._macro_risk} | Model: {self._model} ({age_txt})",
            ]
            if self._summary_vi:
                lines.append(f"Tóm tắt: {self._summary_vi}")
            for h in self._headlines[:4]:
                lines.append(f"- {h}")
            return "\n".join(lines)

    async def fetch_intel(
        self,
        force: bool = False,
        spot_price: float = 0.0,
    ) -> dict[str, Any]:
        with self._lock:
            if not self._api_key:
                self._status = "DISABLED"
                return self.get_state_dict()
            if not force and self._fetched_mono > 0 and (time.monotonic() - self._fetched_mono) < self.ttl_sec:
                return self.get_state_dict()
            api_key = self._api_key
            active_model = _normalize_model(self._model)
            self._status = "FETCHING"
            self._error_detail = None

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        spot_hint = f" (Spot tham chiếu ~${spot_price:,.0f})" if spot_price > 0 else ""
        base_prompt = (
            f"Bây giờ là {now_utc}{spot_hint}. Hãy tìm kiếm thông tin thị trường Bitcoin (BTC) "
            f"mới nhất trong 2 giờ gần đây bằng Google Search: dòng tiền Bitcoin ETF giao ngay, "
            f"tin nóng crypto/thanh lý lớn, và lịch sự kiện kinh tế Mỹ hôm nay hoặc sắp công bố "
            f"trong 60 phút tới (CPI, PPI, NFP, FOMC, phát biểu Fed). "
            f"Chỉ trả về đúng 1 JSON hợp lệ (tiếng Việt ngắn gọn) gồm các khóa: "
            f'{{"sentiment": "BULLISH"|"BEARISH"|"NEUTRAL", '
            f'"macro_risk": "LOW"|"MEDIUM"|"HIGH", '
            f'"summary_vi": "2-3 câu ngắn tóm tắt bối cảnh BTC và rủi ro tin vĩ mô", '
            f'"headlines": ["ý chính 1", "ý chính 2", "ý chính 3"]}}.'
        )

        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

        async def _call_api(target_model: str, prompt_txt: str, use_search_tool: bool) -> httpx.Response:
            url = f"{GEMINI_API_BASE}/{target_model}:generateContent"
            body: dict[str, Any] = {
                "contents": [{"parts": [{"text": prompt_txt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 650},
            }
            if use_search_tool:
                body["tools"] = [{"google_search": {}}]
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                return await client.post(url, headers=headers, json=body)

        try:
            resp = await _call_api(active_model, base_prompt, use_search_tool=True)
            if resp.status_code == 404 and active_model != DEFAULT_GEMINI_MODEL:
                active_model = DEFAULT_GEMINI_MODEL
                resp = await _call_api(active_model, base_prompt, use_search_tool=True)

            rss_sources: list[dict[str, str]] = []
            search_fallback_note = ""
            if resp.status_code in (400, 404, 429):
                rss_txt, rss_sources = await _fetch_public_btc_context(timeout_sec=5.0)
                if rss_txt:
                    ext_prompt = (
                        f"Bây giờ là {now_utc}{spot_hint}. Dưới đây là tin tức Bitcoin & vĩ mô mới nhất vừa thu thập từ RSS/Fear&Greed:\n"
                        f"{rss_txt}\n\n"
                        f"Dựa trên dữ liệu thực tế trên, chỉ trả về đúng 1 JSON hợp lệ (tiếng Việt ngắn gọn): "
                        f'{{"sentiment": "BULLISH"|"BEARISH"|"NEUTRAL", '
                        f'"macro_risk": "LOW"|"MEDIUM"|"HIGH", '
                        f'"summary_vi": "2-3 câu ngắn tóm tắt bối cảnh BTC và rủi ro tin vĩ mô", '
                        f'"headlines": ["ý chính 1", "ý chính 2", "ý chính 3"]}}.'
                    )
                    search_fallback_note = " (Nguồn tin RSS trực tiếp + Gemini)"
                else:
                    ext_prompt = base_prompt
                    search_fallback_note = " (Chưa có quota google_search; tóm tắt nội tại)"

                resp = await _call_api(active_model, ext_prompt, use_search_tool=False)
                if resp.status_code == 404 and active_model != DEFAULT_GEMINI_MODEL:
                    active_model = DEFAULT_GEMINI_MODEL
                    resp = await _call_api(active_model, ext_prompt, use_search_tool=False)

            if resp.status_code in (401, 403):
                raise ValueError("API Key Gemini không hợp lệ hoặc chưa bật quyền Generative Language API.")
            if resp.status_code == 429:
                raise ValueError("Gemini API hết quota hoặc vượt giới hạn tần suất (HTTP 429).")
            if resp.status_code >= 400:
                detail_msg = ""
                try:
                    err_obj = (resp.json() or {}).get("error") or {}
                    detail_msg = str(err_obj.get("message") or "").strip()[:140]
                except Exception:
                    detail_msg = (resp.text or "").strip()[:140]
                raise ValueError(
                    f"Gemini API lỗi HTTP {resp.status_code}" + (f": {detail_msg}" if detail_msg else "")
                )

            data = resp.json()
            cands = data.get("candidates") or []
            parts_text: list[str] = []
            if cands and isinstance(cands[0], dict):
                parts = ((cands[0].get("content") or {}).get("parts") or [])
                for pt in parts:
                    if isinstance(pt, dict) and pt.get("text"):
                        parts_text.append(str(pt["text"]))
            raw_text = "\n".join(parts_text).strip()
            if not raw_text:
                raise ValueError("Gemini API không trả về nội dung phân tích.")

            parsed = _parse_gemini_intel_payload(raw_text)
            sources = _extract_grounding_sources(data)
            seen_u = {s["uri"] for s in sources}
            for s in rss_sources:
                if s["uri"] not in seen_u and len(sources) < 5:
                    seen_u.add(s["uri"])
                    sources.append(s)

            with self._lock:
                self._model = active_model
                self._status = "OK"
                self._fetched_at = datetime.now(timezone.utc).isoformat()
                self._fetched_mono = time.monotonic()
                self._sentiment = parsed["sentiment"]
                self._macro_risk = parsed["macro_risk"]
                self._summary_vi = (parsed["summary_vi"] + search_fallback_note).strip()[:900]
                self._headlines = parsed["headlines"]
                self._sources = sources
                self._error_detail = None
                self._sync_env_for_trading_agents()
                self._persist_file()
                return self.get_state_dict()

        except Exception as exc:
            err_msg = _redact_key(str(exc) or type(exc).__name__, api_key)[:260]
            logger.warning("GeminiExternalIntelService fetch failed: %s", err_msg)
            with self._lock:
                self._status = "ERROR"
                self._error_detail = err_msg
                return self.get_state_dict()
