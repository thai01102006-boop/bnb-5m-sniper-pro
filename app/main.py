from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import csv
import hmac
from http.cookies import SimpleCookie
import io
import json
import os
from pathlib import Path
import time
from typing import Any, Literal, Optional
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import qrcode
import qrcode.image.svg

from app.config import BASE_DIR, Settings, get_settings
from app.engine.live_runner import LiveDashboardPayload, LiveRunner, build_lan_urls
from app.models import AlertEvent, ExternalIntelState, TradingAgentsEvaluation
from app.storage.cloud_sync import get_cloud_sync_status, is_cloud_sync_enabled
from app.storage.db import export_sqlite_backup_gzip

WEB_DIR = BASE_DIR / "web"


class StrikeOverrideRequest(BaseModel):
    price: Optional[float] = None
    epoch: Optional[int] = None
    clear: bool = False


class StrikeNudgeRequest(BaseModel):
    delta: float
    epoch: Optional[int] = None


class SettingsUpdateRequest(BaseModel):
    profile: Optional[Literal["ULTRA_STRICT", "STANDARD"]] = None
    bankroll_usdt: Optional[float] = None
    fee_rate: Optional[float] = None
    slippage_buffer: Optional[float] = None
    reset_kill_switch: bool = False
    mode_a_enabled: Optional[bool] = None
    mode_b_enabled: Optional[bool] = None
    mode_c_enabled: Optional[bool] = None
    post_round_enabled: Optional[bool] = None
    intra_counter_trend_enabled: Optional[bool] = None
    early_4m30_enabled: Optional[bool] = None
    settlement_venue: Optional[Literal["BINANCE_SPOT", "BINANCE_INDEX", "POLYMARKET"]] = None
    legacy_council_enabled: Optional[bool] = None
    macro_regime_guard_enabled: Optional[bool] = None


class AlertTestRequest(BaseModel):
    direction: Optional[Literal["UP", "DOWN"]] = None


class GeminiIntelConfigRequest(BaseModel):
    api_key: Optional[str] = Field(default=None, max_length=256)
    model: Optional[str] = Field(default=None, max_length=64)
    use_for_trading_agents: Optional[bool] = None
    clear: bool = False
    fetch_now: bool = True


class ManualTradeRequest(BaseModel):
    mode: Literal["A", "B", "C", "P5", "CT"]
    direction: Literal["UP", "DOWN"]
    binance_entry_price: Optional[float] = Field(default=None, ge=0.01, le=0.99)
    entry_implied_prob: Optional[float] = Field(default=None, ge=0.01, le=0.99)
    payout_ratio: Optional[float] = Field(default=None, gt=0.01, le=99.0)
    stake_usdt: float = Field(gt=0.0, le=100000.0)
    epoch: Optional[int] = None
    note: Optional[str] = Field(default=None, max_length=200)


def generate_qr_svg(target_url: str) -> bytes:
    factory = qrcode.image.svg.SvgPathImage
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(target_url)
    qr.make(fit=True)
    img = qr.make_image(image_factory=factory)
    buf = io.BytesIO()
    img.save(buf)
    return buf.getvalue()


class AccessKeyMiddleware:
    """Optional pure-ASGI cookie access-key gate for public cloud deployments."""

    COOKIE_NAME = "sniper_key"

    def __init__(self, app: Any, key: str) -> None:
        self.app = app
        self.key = key

    def _extract_cookie(self, headers: list[tuple[bytes, bytes]]) -> str:
        raw_cookie = ""
        for k, v in headers:
            if k.lower() == b"cookie":
                raw_cookie = v.decode("latin-1", "ignore")
                break
        if not raw_cookie:
            return ""
        jar = SimpleCookie()
        try:
            jar.load(raw_cookie)
        except Exception:
            return ""
        morsel = jar.get(self.COOKIE_NAME)
        return str(morsel.value) if morsel is not None else ""

    @staticmethod
    def _is_https(scope: dict[str, Any], headers: list[tuple[bytes, bytes]]) -> bool:
        for k, v in headers:
            if k.lower() == b"x-forwarded-proto" and v.decode("latin-1", "ignore").lower() == "https":
                return True
        return scope.get("scheme") == "https"

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            await self.app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        cookie_val = self._extract_cookie(headers)
        has_valid_cookie = bool(cookie_val) and hmac.compare_digest(cookie_val, self.key)

        if scope_type == "websocket":
            if has_valid_cookie:
                await self.app(scope, receive, send)
            else:
                await receive()
                await send({"type": "websocket.close", "code": 1008})
            return

        if scope_type != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "/")
        if path == "/api/health":
            await self.app(scope, receive, send)
            return

        qs = parse_qs(scope.get("query_string", b"").decode("utf-8", "ignore"))
        query_keys = qs.get("key") or []
        if query_keys and hmac.compare_digest(query_keys[0], self.key):
            cookie_parts = [
                f"{self.COOKIE_NAME}={self.key}",
                "Path=/",
                "Max-Age=31536000",
                "HttpOnly",
                "SameSite=Lax",
            ]
            if self._is_https(scope, headers):
                cookie_parts.append("Secure")
            resp_headers = [
                (b"location", (path or "/").encode("utf-8")),
                (b"set-cookie", "; ".join(cookie_parts).encode("latin-1")),
                (b"cache-control", b"no-store"),
                (b"content-length", b"0"),
            ]
            await send({"type": "http.response.start", "status": 302, "headers": resp_headers})
            await send({"type": "http.response.body", "body": b""})
            return

        if has_valid_cookie:
            await self.app(scope, receive, send)
            return

        if path == "/":
            html = (
                '<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>BTC 5m Sniper Pro — Đăng nhập</title>'
                '<style>body{background:#04060a;color:#e2e8f0;font-family:sans-serif;'
                'display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}'
                'form{background:#0b1220;border:1px solid #1e293b;padding:20px;border-radius:12px;'
                'display:flex;gap:8px;max-width:340px;width:90%}'
                'input{flex:1;padding:10px;border-radius:8px;border:1px solid #334155;'
                'background:#020617;color:#f8fafc}'
                'button{padding:10px 14px;border-radius:8px;border:0;background:#06b6d4;'
                'color:#04060a;font-weight:700;cursor:pointer}</style></head>'
                '<body><form method="get" action="/">'
                '<input name="key" type="password" placeholder="Nhập mã truy cập" required>'
                '<button type="submit">Vào</button></form></body></html>'
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"text/html; charset=utf-8"),
                        (b"cache-control", b"no-store"),
                        (b"content-length", str(len(html)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": html})
            return

        body = b'{"detail":"Unauthorized"}'
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"cache-control", b"no-store"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def create_app(
    runner: Optional[LiveRunner] = None,
    settings: Optional[Settings] = None,
    enable_live_feeds: Optional[bool] = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_runner: Optional[LiveRunner] = getattr(fastapi_app.state, "runner", None)
        if active_runner is None:
            env_flag = os.environ.get("SNIPER_ENABLE_LIVE_FEEDS", "1").strip().lower()
            live_flag = (
                enable_live_feeds
                if enable_live_feeds is not None
                else env_flag not in ("0", "false", "no")
            )
            active_runner = LiveRunner(settings=cfg, enable_live_feeds=live_flag)
            fastapi_app.state.runner = active_runner
        await active_runner.start()
        try:
            yield
        finally:
            await active_runner.stop()

    fastapi_app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        lifespan=lifespan,
    )
    access_key = os.environ.get("SNIPER_ACCESS_KEY", "").strip()
    if access_key:
        fastapi_app.add_middleware(AccessKeyMiddleware, key=access_key)
    if runner is not None:
        fastapi_app.state.runner = runner
    fastapi_app.state.settings = cfg

    if WEB_DIR.exists():
        fastapi_app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @fastapi_app.middleware("http")
    async def no_cache_ui_middleware(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    def _get_runner() -> LiveRunner:
        r = getattr(fastapi_app.state, "runner", None)
        if r is None:
            raise HTTPException(status_code=503, detail="LiveRunner is not initialized")
        return r

    def _resolve_lan_urls(r: LiveRunner, request: Request) -> tuple[list[str], str]:
        public = os.environ.get("SNIPER_PUBLIC_URL", "").strip().rstrip("/")
        if public:
            return [public], public
        req_port = request.url.port
        if req_port is None:
            host_hdr = request.headers.get("host", "")
            if ":" in host_hdr:
                port_part = host_hdr.rsplit(":", 1)[-1].strip()
                if port_part.isdigit():
                    req_port = int(port_part)
        if req_port is not None and 1 <= req_port <= 65535 and req_port != r.settings.port:
            return build_lan_urls(req_port)
        return r.lan_urls, r.primary_lan_url

    @fastapi_app.get("/", response_class=FileResponse)
    async def serve_index() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found")
        return FileResponse(
            str(index_path),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @fastapi_app.get("/api/health")
    async def get_health(request: Request) -> dict[str, Any]:
        r = _get_runner()
        payload = r.get_latest_payload()
        if payload is None:
            payload = await r.recompute_now(broadcast=False)
        h = payload.feed_health
        lan_urls, primary_lan_url = _resolve_lan_urls(r, request)
        return {
            "status": "ok",
            "app_name": cfg.app_name,
            "uptime_sec": h.uptime_sec,
            "binance_connected": h.binance_ok,
            "binance_degraded": h.binance_degraded,
            "binance_spot_connected": h.spot_connected,
            "binance_futures_connected": h.futures_connected,
            "binance_age_ms": h.binance_age_ms,
            "polymarket_status": h.polymarket_status,
            "polymarket_age_ms": h.polymarket_age_ms,
            "settlement_venue": r.settlement_venue,
            "macro_regime_guard_enabled": bool(r.settings.trading_agents.macro_regime_guard_enabled),
            "legacy_council_enabled": bool(r.settings.trading_agents.legacy_council_enabled),
            "feed_warning": h.feed_warning,
            "db_ok": h.db_ok,
            "backfill": r.binance_feed.get_backfill_status() if hasattr(r.binance_feed, "get_backfill_status") else None,
            "cloud_persistence": "POSTGRES" if is_cloud_sync_enabled() else "LOCAL_SQLITE",
            "cloud_sync": get_cloud_sync_status(),
            "ws_clients": h.ws_clients,
            "enable_live_feeds": h.enable_live_feeds,
            "lan_urls": lan_urls,
            "primary_lan_url": primary_lan_url,
        }

    @fastapi_app.get("/api/state", response_model=LiveDashboardPayload)
    async def get_state(request: Request) -> LiveDashboardPayload:
        r = _get_runner()
        payload = r.get_latest_payload()
        if payload is None:
            payload = await r.recompute_now(broadcast=False)
        lan_urls, primary_lan_url = _resolve_lan_urls(r, request)
        if primary_lan_url != payload.primary_lan_url or lan_urls != payload.lan_urls:
            return payload.model_copy(
                update={"lan_urls": lan_urls, "primary_lan_url": primary_lan_url}
            )
        return payload

    @fastapi_app.post("/api/strike/override", response_model=LiveDashboardPayload)
    async def override_strike(req: StrikeOverrideRequest) -> LiveDashboardPayload:
        r = _get_runner()
        if not req.clear and (req.price is None or req.price <= 0):
            raise HTTPException(
                status_code=422,
                detail="Provide a positive strike 'price' or set 'clear': true.",
            )
        try:
            return await r.set_manual_strike(
                price=req.price,
                epoch=req.epoch,
                clear=req.clear,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @fastapi_app.post("/api/strike/nudge", response_model=LiveDashboardPayload)
    async def nudge_strike(req: StrikeNudgeRequest) -> LiveDashboardPayload:
        r = _get_runner()
        if req.delta == 0 or abs(req.delta) > 5000:
            raise HTTPException(
                status_code=422,
                detail="Provide a non-zero strike 'delta' within [-5000, 5000].",
            )
        try:
            return await r.nudge_manual_strike(delta=req.delta, epoch=req.epoch)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @fastapi_app.post("/api/settings", response_model=LiveDashboardPayload)
    async def update_settings(req: SettingsUpdateRequest) -> LiveDashboardPayload:
        r = _get_runner()
        try:
            return await r.update_settings(
                profile=req.profile,
                bankroll_usdt=req.bankroll_usdt,
                fee_rate=req.fee_rate,
                slippage_buffer=req.slippage_buffer,
                reset_kill_switch=req.reset_kill_switch,
                mode_a_enabled=req.mode_a_enabled,
                mode_b_enabled=req.mode_b_enabled,
                mode_c_enabled=req.mode_c_enabled,
                post_round_enabled=req.post_round_enabled,
                intra_counter_trend_enabled=req.intra_counter_trend_enabled,
                early_4m30_enabled=req.early_4m30_enabled,
                settlement_venue=req.settlement_venue,
                legacy_council_enabled=req.legacy_council_enabled,
                macro_regime_guard_enabled=req.macro_regime_guard_enabled,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @fastapi_app.post("/api/alerts/test", response_model=AlertEvent)
    async def post_alert_test(req: Optional[AlertTestRequest] = None) -> AlertEvent:
        r = _get_runner()
        direction = req.direction if req is not None else None
        return await r.emit_test_alert(direction=direction)

    @fastapi_app.get("/api/alerts/recent")
    async def get_recent_alerts(limit: int = Query(default=20, ge=1, le=50)) -> dict[str, Any]:
        r = _get_runner()
        alerts = r.get_recent_alerts(limit=limit)
        return {
            "boot_id": r.boot_id,
            "alert_seq": r._alert_seq,
            "alerts": [a.model_dump() for a in alerts],
        }

    @fastapi_app.get("/api/history")
    async def get_history(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        r = _get_runner()
        stats = await r.db.get_session_stats()
        signals = await r.db.get_recent_signals(limit=limit)
        rounds = await r.db.get_recent_rounds(limit=limit)
        return {
            "session_stats": stats.model_dump(),
            "recent_signals": signals,
            "recent_rounds": rounds,
        }

    @fastapi_app.get("/api/backtest")
    async def get_backtest() -> JSONResponse:
        bt_path = Path(cfg.artifacts_dir) / "backtest_walkforward.json"
        if not bt_path.exists():
            return JSONResponse({"available": False, "detail": "Backtest artifact not generated yet"})
        try:
            data = json.loads(bt_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("available", True)
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"available": False, "detail": str(exc)}, status_code=500)

    @fastapi_app.get("/api/forward/summary")
    async def get_forward_summary(limit: int = Query(default=320, ge=1, le=1000)) -> dict[str, Any]:
        r = _get_runner()
        payload = r.get_latest_payload()
        live_info = payload.forward_summary.get("live") if payload and payload.forward_summary else None
        return await r.db.get_forward_summary(
            live_info=live_info,
            limit=limit,
            fee_rate=r.signal_engine.fee_config.fee_rate,
        )

    @fastapi_app.post("/api/forward/trades")
    async def create_forward_trade(req: ManualTradeRequest) -> dict[str, Any]:
        r = _get_runner()
        payload = r.get_latest_payload()
        epoch = req.epoch
        if epoch is None:
            if payload is not None:
                epoch = int(payload.epoch)
            else:
                now_sec = int(time.time())
                epoch = now_sec - (now_sec % 300)

        if req.payout_ratio is not None and req.payout_ratio > 0:
            payout_ratio = round(float(req.payout_ratio), 4)
            implied_prob = round(max(0.01, min(0.99, 1.0 / (1.0 + payout_ratio))), 4)
        else:
            raw_px = req.entry_implied_prob if req.entry_implied_prob is not None else req.binance_entry_price
            if raw_px is None:
                raise HTTPException(
                    status_code=422,
                    detail="Cần nhập Giá share (binance_entry_price / entry_implied_prob) hoặc Tỷ lệ ăn (payout_ratio).",
                )
            implied_prob = round(max(0.01, min(0.99, float(raw_px))), 4)
            payout_ratio = round((1.0 / implied_prob) - 1.0, 4) if 0.01 <= implied_prob < 0.99 else None

        app_pmax: Optional[float] = None
        poly_ask: Optional[float] = None
        if payload is not None:
            if req.mode in ("P5", "CT") and payload.post_round_signal is not None:
                app_pmax = payload.post_round_signal.p_max or (0.28 if req.mode == "CT" else 0.56)
            elif req.mode == "C":
                app_pmax = payload.mode_c_status.max_share_price
            elif req.mode == "B":
                app_pmax = payload.mode_b_status.max_share_price
            else:
                app_pmax = payload.mode_a_status.max_share_price
            poly = payload.polymarket
            if poly is not None:
                poly_ask = poly.up_best_ask if req.direction == "UP" else poly.down_best_ask

        above_pmax = bool(app_pmax is not None and implied_prob > app_pmax + 1e-9)
        trade = await r.db.add_manual_trade(
            epoch=int(epoch),
            mode=req.mode,
            direction=req.direction,
            binance_entry_price=implied_prob,
            entry_implied_prob=implied_prob,
            payout_ratio=payout_ratio,
            stake_usdt=req.stake_usdt,
            app_pmax=app_pmax,
            poly_ask_at_entry=poly_ask,
            above_pmax=above_pmax,
            note=req.note,
        )

        # If this trade belongs to an already-settled epoch, grade it immediately (post-fee)
        round_row = await r.db.get_round(int(epoch))
        if round_row and round_row.get("status") == "SETTLED" and round_row.get("outcome") in ("UP", "DOWN"):
            final_px = round_row.get("final_price")
            await r.db.settle_forward_round(
                epoch=int(epoch),
                final_price=float(final_px) if final_px is not None else None,
                outcome=round_row["outcome"],
                fee_rate=r.signal_engine.fee_config.fee_rate,
            )
            recent_trades = await r.db.list_manual_trades(limit=20)
            for tr in recent_trades:
                if tr.get("id") == trade.get("id"):
                    trade = tr
                    break

        await r.recompute_now(broadcast=True)
        r.schedule_cloud_backup()
        return {"trade": trade}

    @fastapi_app.delete("/api/forward/trades/{trade_id}")
    async def remove_forward_trade(trade_id: int) -> dict[str, Any]:
        r = _get_runner()
        deleted = await r.db.delete_manual_trade(trade_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Trade {trade_id} not found")
        await r.recompute_now(broadcast=True)
        r.schedule_cloud_backup()
        return {"deleted": True, "id": trade_id}

    @fastapi_app.get("/api/forward/export.csv")
    async def export_forward_csv() -> Response:
        r = _get_runner()
        data = await r.db.export_forward_rows()
        buf = io.StringIO()
        writer = csv.writer(buf)

        writer.writerow(["# ROUND_PREDICTIONS"])
        pred_cols = [
            "epoch",
            "round_start_ms",
            "round_end_ms",
            "strike_240",
            "pred_dir_240",
            "p_up_240",
            "tau_240",
            "poly_up_ask_240",
            "poly_down_ask_240",
            "strike_180",
            "pred_dir_180",
            "p_up_180",
            "tau_180",
            "strike_60",
            "pred_dir_60",
            "p_up_60",
            "tau_60",
            "had_signal",
            "signal_mode",
            "signal_dir",
            "poly_up_ask_60",
            "poly_down_ask_60",
            "final_price",
            "outcome",
            "primary_source",
            "primary_dir",
            "primary_correct",
            "correct_240",
            "correct_60",
            "correct_180",
            "settled_ts",
        ]
        from app.storage.db import _enrich_prediction_row

        writer.writerow(pred_cols)
        for row in data["predictions"]:
            enriched = _enrich_prediction_row(row)
            writer.writerow([enriched.get(c) for c in pred_cols])

        writer.writerow([])
        writer.writerow(["# MANUAL_TRADES"])
        trade_cols = [
            "id",
            "epoch",
            "mode",
            "direction",
            "binance_entry_price",
            "stake_usdt",
            "app_pmax",
            "poly_ask_at_entry",
            "above_pmax",
            "note",
            "created_ts",
            "outcome",
            "pnl_usdt",
        ]
        writer.writerow(trade_cols)
        for row in data["trades"]:
            writer.writerow([row.get(c) for c in trade_cols])

        return Response(
            content=buf.getvalue().encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="btc_5m_forward_test.csv"'},
        )

    @fastapi_app.get("/api/trading-agents/latest", response_model=TradingAgentsEvaluation)
    async def get_trading_agents_latest() -> TradingAgentsEvaluation:
        r = _get_runner()
        payload = r.get_latest_payload()
        if payload is not None and payload.trading_agents is not None:
            return payload.trading_agents
        latest = r.trading_agents_bridge.get_latest()
        if latest is not None:
            return latest
        return await r.evaluate_trading_agents(force=False)

    @fastapi_app.post("/api/trading-agents/evaluate", response_model=TradingAgentsEvaluation)
    async def evaluate_trading_agents_now() -> TradingAgentsEvaluation:
        r = _get_runner()
        return await r.evaluate_trading_agents(force=True)

    @fastapi_app.get("/api/gemini-intel", response_model=ExternalIntelState)
    async def get_gemini_intel() -> JSONResponse:
        r = _get_runner()
        st = r.get_gemini_intel_state()
        return JSONResponse(
            content=st.model_dump(mode="json"),
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.post("/api/gemini-intel/config", response_model=ExternalIntelState)
    async def configure_gemini_intel(req: GeminiIntelConfigRequest) -> JSONResponse:
        r = _get_runner()
        st = await r.configure_gemini_intel(
            api_key=req.api_key,
            model=req.model,
            use_for_trading_agents=req.use_for_trading_agents,
            clear=req.clear,
            fetch_now=req.fetch_now,
        )
        return JSONResponse(
            content=st.model_dump(mode="json"),
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.post("/api/gemini-intel/refresh", response_model=ExternalIntelState)
    async def refresh_gemini_intel() -> JSONResponse:
        r = _get_runner()
        if not r.gemini_intel.is_configured():
            raise HTTPException(
                status_code=400,
                detail="Chưa nhập Gemini API Key. Vui lòng dán key vào ô API Key Gemini trước.",
            )
        st = await r.refresh_gemini_intel(force=True)
        return JSONResponse(
            content=st.model_dump(mode="json"),
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.get("/api/backup/db.gz")
    async def download_sqlite_backup() -> Response:
        r = _get_runner()
        try:
            gz_bytes, n_rounds, n_trades = await asyncio.to_thread(
                export_sqlite_backup_gzip, r.db.db_path
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Database not initialized yet")
        return Response(
            content=gz_bytes,
            media_type="application/gzip",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'attachment; filename="bnb_sniper.db.gz"',
                "X-Round-Predictions-Count": str(n_rounds),
                "X-Manual-Trades-Count": str(n_trades),
            },
        )

    @fastapi_app.get("/api/qr.svg")
    async def get_qr_svg(request: Request, url: Optional[str] = Query(default=None)) -> Response:
        r = _get_runner()
        _, primary_lan_url = _resolve_lan_urls(r, request)
        target = url.strip() if url else primary_lan_url
        if not (target.startswith("http://") or target.startswith("https://")):
            target = primary_lan_url
        svg_bytes = generate_qr_svg(target)
        return Response(
            content=svg_bytes,
            media_type="image/svg+xml",
            headers={"Cache-Control": "no-store"},
        )

    @fastapi_app.websocket("/ws/live")
    async def websocket_live(ws: WebSocket) -> None:
        r = _get_runner()
        await ws.accept()
        try:
            await r.register_ws(ws)
            while True:
                msg = await ws.receive_text()
                stripped = msg.strip().lower()
                if stripped == "ping":
                    await ws.send_text("pong")
                elif stripped.startswith("{"):
                    try:
                        data = json.loads(msg)
                        if isinstance(data, dict) and data.get("type") == "ping":
                            await ws.send_text(json.dumps({"type": "pong"}))
                    except json.JSONDecodeError:
                        pass
        except WebSocketDisconnect:
            pass
        finally:
            r.unregister_ws(ws)

    return fastapi_app


app = create_app()
