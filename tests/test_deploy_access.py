from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from tests.test_api import _make_test_app


def test_access_key_middleware_and_public_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SNIPER_ACCESS_KEY", "testkey123")
    monkeypatch.setenv("SNIPER_PUBLIC_URL", "https://example.fly.dev")

    app, _runner, epoch = _make_test_app(tmp_path)
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["primary_lan_url"] == "https://example.fly.dev"

        r_root_unauth = client.get("/")
        assert r_root_unauth.status_code == 401
        assert "Nhập mã truy cập" in r_root_unauth.text

        r_state_unauth = client.get("/api/state")
        assert r_state_unauth.status_code == 401

        r_wrong = client.get("/?key=wrong")
        assert r_wrong.status_code == 401

        with pytest.raises(Exception):
            with client.websocket_connect("/ws/live"):
                pass

        r_login = client.get("/?key=testkey123", follow_redirects=False)
        assert r_login.status_code == 302
        assert "sniper_key=testkey123" in r_login.headers.get("set-cookie", "")

        client.cookies.set("sniper_key", "testkey123")
        assert client.get("/").status_code == 200
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        assert r_state.json()["primary_lan_url"] == "https://example.fly.dev"

        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert msg["epoch"] == epoch
