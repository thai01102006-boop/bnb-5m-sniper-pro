from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from fastapi.testclient import TestClient
import httpx

from app.agents.gemini_external_intel import GeminiExternalIntelService, mask_api_key
from app.agents.trading_agents_bridge import LiveBTC5mContext, TradingAgentsBridge
from app.config import HoldoutGuardConfig, Settings
from app.engine.live_runner import LiveRunner
from app.main import create_app
from app.models import (
    BinanceSnapshot,
    FeatureVector,
    HoldoutGuardStatus,
    KlineBar,
    PolymarketSnapshot,
    ProbEstimate,
)
from app.quant.patterns import PatternScanResult
from app.storage.db import DatabaseRepository


def _make_bars(epoch: int, n: int = 30, base: float = 95000.0) -> list[KlineBar]:
    start_ms = (epoch - n * 60) * 1000
    bars: list[KlineBar] = []
    px = base
    for i in range(n):
        op = start_ms + i * 60_000
        cl = op + 59_999
        o = px
        c = o + (8.0 if i % 2 == 0 else -4.0)
        bars.append(
            KlineBar(
                open_time_ms=op,
                close_time_ms=cl,
                open=o,
                high=max(o, c) + 6.0,
                low=min(o, c) - 6.0,
                close=c,
                volume=10.0,
                taker_buy_base_vol=5.5,
                is_closed=True,
            )
        )
        px = c
    return bars


class _StubBinance:
    def __init__(self, snap: BinanceSnapshot) -> None:
        self.snap = snap

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(self, now_ms: Optional[int] = None) -> BinanceSnapshot:
        return self.snap


class _StubPoly:
    def __init__(self, snap: PolymarketSnapshot) -> None:
        self.snap = snap

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def get_snapshot(
        self,
        epoch: int,
        now_ms: Optional[int] = None,
        synthetic_fair_up: Optional[float] = None,
    ) -> PolymarketSnapshot:
        return self.snap.model_copy(
            update={"epoch": epoch, "slug": f"btc-updown-5m-{epoch}"}
        )


def test_gemini_intel_persistence_masking_and_clear(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    svc = GeminiExternalIntelService(data_dir=tmp_path)
    assert not svc.is_configured()
    st0 = svc.get_state_dict()
    assert st0["configured"] is False
    assert st0["status"] == "DISABLED"

    raw_secret = "AIzaSyTestSecretKey1234567890"
    st1 = svc.configure(
        api_key=raw_secret,
        model="gemini-2.5-pro",
        use_for_trading_agents=True,
    )
    assert st1["configured"] is True
    assert st1["model"] == "gemini-3.5-flash"
    assert raw_secret not in json.dumps(st1)
    assert st1["masked_key"] == mask_api_key(raw_secret)
    assert (tmp_path / ".gemini_api_key").exists()
    assert os.environ.get("GEMINI_API_KEY") == raw_secret

    # Legacy saved gemini-2.5-flash auto-migrates to gemini-3.5-flash-lite on load
    (tmp_path / ".gemini_api_key").write_text(
        json.dumps({"api_key": raw_secret, "model": "gemini-2.5-flash", "use_for_trading_agents": True}),
        encoding="utf-8",
    )

    # Reload from disk into fresh instance
    svc2 = GeminiExternalIntelService(data_dir=tmp_path)
    assert svc2.is_configured()
    st2 = svc2.get_state_dict()
    assert st2["model"] == "gemini-3.5-flash-lite"
    assert st2["masked_key"] == mask_api_key(raw_secret)
    assert raw_secret not in json.dumps(st2)

    # Clear key cleanly wipes disk & env
    st3 = svc2.configure(clear=True)
    assert st3["configured"] is False
    assert st3["status"] == "DISABLED"
    assert not (tmp_path / ".gemini_api_key").exists()
    assert "GEMINI_API_KEY" not in os.environ
    assert "GOOGLE_API_KEY" not in os.environ


def test_gemini_intel_google_search_fallback_and_redaction(tmp_path: Path, monkeypatch) -> None:
    import app.agents.gemini_external_intel as gei

    calls: list[dict[str, Any]] = []
    secret = "AIzaSySecretForHTTP99998888"

    async def _fake_rss(timeout_sec: float = 5.0):
        return (
            "- Fear & Greed Index hôm nay: 22/100 (Extreme Fear).\n- [Cointelegraph BTC] Spot ETF inflows jump",
            [{"title": "Spot ETF", "uri": "https://example.com/etf"}],
        )

    monkeypatch.setattr(gei, "_fetch_public_btc_context", _fake_rss)

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> httpx.Response:
            calls.append({"url": url, "headers": headers, "body": json})
            assert secret not in url
            assert headers.get("x-goog-api-key") == secret
            if len(calls) == 1:
                return httpx.Response(429, text="grounding quota exceeded on free tier")
            if len(calls) == 2:
                assert "Spot ETF inflows jump" in json["contents"][0]["parts"][0]["text"]
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": (
                                                "```json\n"
                                                '{"sentiment": "BULLISH", "macro_risk": "HIGH", '
                                                '"summary_vi": "Dòng tiền ETF dương mạnh; sắp ra tin CPI Mỹ trong 25 phút.", '
                                                '"headlines": ["Spot ETF hút ròng +420M USD", "CPI Mỹ công bố lúc 20:30"]}'
                                                "\n```"
                                            )
                                        }
                                    ]
                                },
                                "groundingMetadata": {
                                    "groundingChunks": [
                                        {"web": {"title": "XSS", "uri": "javascript:alert(1)"}},
                                    ]
                                },
                            }
                        ]
                    },
                )
            return httpx.Response(429, text=f"quota exceeded for {secret}")

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)

    svc = GeminiExternalIntelService(data_dir=tmp_path)
    svc.configure(api_key=secret, model="gemini-3.5-flash-lite", use_for_trading_agents=False)
    res = asyncio.run(svc.fetch_intel(force=True, spot_price=95100.0))

    assert len(calls) == 2
    assert "tools" in calls[0]["body"]
    assert "tools" not in calls[1]["body"]
    assert res["status"] == "OK"
    assert res["model"] == "gemini-3.5-flash-lite"
    assert res["sentiment"] == "BULLISH"
    assert res["macro_risk"] == "HIGH"
    assert "Spot ETF hút ròng +420M USD" in res["headlines"]
    assert len(res["sources"]) == 1
    assert res["sources"][0]["uri"] == "https://example.com/etf"
    assert "🌐" not in svc.format_for_trading_agents()
    assert "HIGH" in svc.format_for_trading_agents()

    err_res = asyncio.run(svc.fetch_intel(force=True, spot_price=95100.0))
    assert err_res["status"] == "ERROR"
    assert secret not in (err_res["error_detail"] or "")


def test_trading_agents_bridge_receives_external_intel(tmp_path: Path) -> None:
    epoch = 1796652000
    bars = _make_bars(epoch, n=30)
    b_snap = BinanceSnapshot(
        ts_ms=(epoch + 60) * 1000,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 5.0,
        binance_index=bars[-1].close - 1.0,
        klines_1m=bars,
        spot_connected=True,
        futures_connected=True,
    )
    fv = FeatureVector(
        ts_ms=b_snap.ts_ms,
        epoch=epoch,
        tau_sec=240.0,
        tau_min=4.0,
        spot_price=b_snap.spot_price,
        active_strike=bars[-6].close,
        z_dist=0.8,
        sigma_1m=0.001,
        mtf_score=1,
        mtf_1m=1,
        mtf_5m=0,
        mtf_15m=0,
        vol_zscore=0.5,
        cvd_zscore_15s=0.4,
        cvd_zscore_60s=0.5,
        obi_blended=0.2,
        lead_lag_10s=0.1,
        lead_lag_z=0.3,
        basis_bps=1.0,
        wick_rejection_up=0.0,
        wick_rejection_down=0.0,
        spread_pct=0.02,
    )
    probs = ProbEstimate(
        p_phys_up=0.68,
        p_cal_up=0.68,
        p_cal_down=0.32,
        confidence_band=(0.61, 0.75),
        model_version="test-v4",
    )
    poly = PolymarketSnapshot(
        ts_ms=b_snap.ts_ms,
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        status="ACTIVE",
        up_best_ask=0.58,
        down_best_ask=0.43,
    )

    ext_note = ""
    bridge = TradingAgentsBridge(
        artifacts_dir=tmp_path,
        external_intel_provider=lambda: ext_note,
    )
    ctx = LiveBTC5mContext(
        epoch=epoch,
        tau_sec=240.0,
        stage_key="@4p-3p30|TEST",
        binance=b_snap,
        fv=fv,
        probs=probs,
        poly=poly,
        pattern_scan=PatternScanResult(round_epoch=epoch, ts_ms=b_snap.ts_ms, tau_sec=240.0),
        holdout_guard=HoldoutGuardStatus(),
    )

    ev_no_key = bridge.evaluate_sync(ctx)
    assert "Chưa gắn Gemini API Key" in ev_no_key.news_report_vi

    ext_note = "Trạng thái: BEARISH | Rủi ro tin vĩ mô: HIGH\n- FOMC công bố lãi suất trong 15 phút"
    bridge.reset_external_client()
    ev_with_key = bridge.evaluate_sync(ctx)
    assert "FOMC công bố lãi suất" in ev_with_key.news_report_vi


def test_gemini_intel_api_endpoints_and_ui_served(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    epoch = 1796652000
    bars = _make_bars(epoch, n=30)
    b_snap = BinanceSnapshot(
        ts_ms=(epoch + 60) * 1000,
        spot_price=bars[-1].close,
        futures_mark=bars[-1].close + 5.0,
        binance_index=bars[-1].close - 1.0,
        klines_1m=bars,
        spot_connected=True,
        futures_connected=True,
    )
    p_snap = PolymarketSnapshot(
        ts_ms=b_snap.ts_ms,
        epoch=epoch,
        slug=f"btc-updown-5m-{epoch}",
        status="ACTIVE",
        up_best_ask=0.52,
        down_best_ask=0.49,
    )

    secret = "AIzaSyRouteIntegrationKey7777"

    class _MockClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_MockClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": '{"sentiment":"NEUTRAL","macro_risk":"LOW","summary_vi":"Không có tin vĩ mô lớn trong 60 phút tới.","headlines":["ETF ổn định"]}'
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)

    settings = Settings(
        db_path=tmp_path / "test.db",
        artifacts_dir=tmp_path / "artifacts",
        holdout_guard=HoldoutGuardConfig(),
    )
    runner = LiveRunner(
        settings=settings,
        binance_feed=_StubBinance(b_snap),
        poly_feed=_StubPoly(p_snap),
        db=DatabaseRepository(settings.db_path),
        enable_live_feeds=False,
        now_fn=lambda: epoch + 65,
    )
    app = create_app(runner=runner, settings=settings, enable_live_feeds=False)

    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert 'id="input-gemini-key"' in html_resp.text
        assert 'id="btn-gemini-save"' in html_resp.text

        g0 = client.get("/api/gemini-intel")
        assert g0.status_code == 200
        assert g0.json()["configured"] is False

        r_unconf = client.post("/api/gemini-intel/refresh")
        assert r_unconf.status_code == 400

        cfg_resp = client.post(
            "/api/gemini-intel/config",
            json={
                "api_key": secret,
                "model": "gemini-3.5-flash-lite",
                "use_for_trading_agents": False,
                "fetch_now": True,
            },
        )
        assert cfg_resp.status_code == 200
        cfg_data = cfg_resp.json()
        assert cfg_data["configured"] is True
        assert cfg_data["status"] == "OK"
        assert cfg_data["masked_key"] == mask_api_key(secret)
        assert secret not in cfg_resp.text

        st_resp = client.get("/api/state")
        assert st_resp.status_code == 200
        st_json = st_resp.json()
        assert st_json["ui_version"] == "20261207f"
        assert st_json["external_intel"]["status"] == "OK"
        assert secret not in st_resp.text

        clr_resp = client.post("/api/gemini-intel/config", json={"clear": True, "fetch_now": False})
        assert clr_resp.status_code == 200
        assert clr_resp.json()["configured"] is False
