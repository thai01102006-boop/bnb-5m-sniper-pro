from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR
from app.main import create_app

FROZEN_EARLY_4M30_SHA256 = (
    "7cb519aea8902ee9f0dd0b8300362d0fc7d49d65e73b8f47c0c3e77e2ae471b4"
)


def test_position_guard_dom_and_assets_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SNIPER_DB_PATH", str(tmp_path / "pos_guard.db"))
    monkeypatch.setenv("SNIPER_ENABLE_LIVE_FEEDS", "0")

    app = create_app(enable_live_feeds=False)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "styles.css?v=20261207f" in r_idx.text
        assert "app.js?v=20261207f" in r_idx.text
        for dom_id in (
            "position-guard-bar",
            "btn-pos-confirm-auto",
            "btn-pos-enter-up",
            "btn-pos-enter-down",
            "btn-pos-exit",
            "btn-pos-snooze",
            "btn-pos-test-alarm",
            "pos-guard-badge",
            "pos-guard-status",
            "pos-guard-reason",
        ):
            assert f'id="{dom_id}"' in r_idx.text

        r_js = client.get("/static/app.js?v=20261207f")
        assert r_js.status_code == 200
        for sym in (
            "playDangerAlarmBurst",
            "evaluateActivePositionRisk",
            "confirmActivePosition",
            "clearActivePosition",
            "ACTIVE_POS_KEY",
        ):
            assert sym in r_js.text

        r_css = client.get("/static/styles.css?v=20261207f")
        assert r_css.status_code == 200
        assert ".pos-guard-bar.state-danger" in r_css.text
        assert "@keyframes posDangerPulse" in r_css.text


def test_app_js_syntax_and_position_risk_rules() -> None:
    app_js = BASE_DIR / "web" / "app.js"
    node_bin = shutil.which("node")
    assert node_bin is not None, "node must be installed for JS verification"

    syntax = subprocess.run(
        [node_bin, "--check", str(app_js)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    node_script = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[1], "utf8");

const sandbox = {
  console,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  JSON,
  Date,
  Set,
  Map,
  Infinity,
  isNaN,
  parseFloat,
  parseInt,
  setTimeout: () => 0,
  clearTimeout: () => {},
  setInterval: () => 0,
  clearInterval: () => {},
  encodeURIComponent,
  window: {
    localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
    addEventListener: () => {},
    location: { protocol: "http:", host: "localhost:8000" },
  },
  document: {
    getElementById: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  fetch: async () => ({ ok: false }),
  WebSocket: function() {},
};
sandbox.window.window = sandbox.window;
sandbox.globalThis = sandbox;
vm.runInNewContext(code, sandbox);

const evalRisk = sandbox.window.__btcSniperPositionGuard.evaluateActivePositionRisk;
if (typeof evalRisk !== "function") {
  throw new Error("evaluateActivePositionRisk missing on window.__btcSniperPositionGuard");
}

function mkPayload({ spot, strike, tau, bid, ask, futMark, pUp }) {
  return {
    epoch: 1796700000,
    market: { spot_price: spot, futures_mark: futMark },
    features: { spot_price: spot, active_strike: strike, tau_sec: tau },
    strike_state: { active_strike: strike },
    polymarket: { status: "ACTIVE", up_best_bid: bid, up_best_ask: ask, down_best_bid: 1 - ask, down_best_ask: 1 - bid },
    probs: { p_up: pUp },
    early_4m30_signal: { p_up_4m30: pUp },
  };
}

const pos = { epoch: 1796700000, direction: "UP", entryPrice: 0.60, strikeAtEntry: 47000, peakFavorUsd: 20 };

// 1. Safe when strong cushion + high bid even at tau=45
const rSafe = evalRisk(
  mkPayload({ spot: 47090, strike: 47000, tau: 45, bid: 0.88, ask: 0.90, futMark: 47092, pUp: 0.91 }),
  { ...pos, peakFavorUsd: 90 }
);

// 2. Danger when <=55s with thin cushion / sluggish bid (the 10s crash trap)
const rLastMinTrap = evalRisk(
  mkPayload({ spot: 47015, strike: 47000, tau: 40, bid: 0.62, ask: 0.64, futMark: 47005, pUp: 0.56 }),
  pos
);

// 3. Danger on strike flip against entry
const rFlip = evalRisk(
  mkPayload({ spot: 46988, strike: 47000, tau: 150, bid: 0.42, ask: 0.44, futMark: 46980, pUp: 0.35 }),
  pos
);

// 4. Danger when losing most of big earlier cushion
const rLostCushion = evalRisk(
  mkPayload({ spot: 47020, strike: 47000, tau: 120, bid: 0.64, ask: 0.66, futMark: 47018, pUp: 0.60 }),
  { ...pos, peakFavorUsd: 85 }
);

// 5. Caution when 55s < tau <= 80s and buffer thin
const rCaution = evalRisk(
  mkPayload({ spot: 47038, strike: 47000, tau: 70, bid: 0.72, ask: 0.74, futMark: 47036, pUp: 0.74 }),
  { ...pos, peakFavorUsd: 38 }
);

console.log(JSON.stringify({ rSafe, rLastMinTrap, rFlip, rLostCushion, rCaution }));
"""

    res = subprocess.run(
        [node_bin, "-e", node_script, str(app_js)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])

    assert out["rSafe"]["level"] == "safe"
    assert out["rLastMinTrap"]["level"] == "danger"
    assert out["rFlip"]["level"] == "danger"
    assert out["rLostCushion"]["level"] == "danger"
    assert out["rCaution"]["level"] == "caution"


def test_frozen_early_4m30_sha256_preserved() -> None:
    target = BASE_DIR / "app" / "quant" / "early_4m30.py"
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    assert digest == FROZEN_EARLY_4M30_SHA256
