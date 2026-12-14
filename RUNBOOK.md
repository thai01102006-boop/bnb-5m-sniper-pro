# BTC 5m Sniper Pro — Unified Runbook (Windows 11 + PowerShell + Python 3.12)

> Note: On Windows PowerShell, separate chained commands with `;` (never `&&`).

## 1. Environment Setup & `vendor/TradingAgents` (`0.7.x`)
```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; py -3.12 -m venv .venv ; .\.venv\Scripts\python.exe -m pip install --upgrade pip ; .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Installing `TauricResearch/TradingAgents` (`0.7.x` Python LangGraph Branch)
- Use branch **`0.7.x`** (the Python `tradingagents` LangGraph multi-agent package; `main` is TypeScript CLI).
- Keep `/vendor/` in `.gitignore` so the cloned repo stays untracked by git:
```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; git clone -b 0.7.x --depth 1 https://github.com/TauricResearch/TradingAgents.git vendor/TradingAgents ; .\.venv\Scripts\pip.exe install --no-deps -e .\vendor\TradingAgents
```
- If installing into a fresh `.venv` where LangGraph/LangChain runtime packages are not yet present, install `requirements.txt` first (which includes `langgraph>=1.2.12`, `langgraph-checkpoint-sqlite>=3.1.1`, `langchain-core>=1.6.5`, `langchain-openai>=1.6.6`, `langchain-google-genai>=4.4.0`, `langchain-anthropic>=1.7.4`, `yfinance`, `stockstats`, `rich`, `typer`, `questionary`, `markdown-it-py`, `pytz`). Installing `vendor/TradingAgents` with `--no-deps` prevents conflicts with FastAPI / Pydantic v2 / `httpx` / `websockets`.
- Sanity check:
```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; .\.venv\Scripts\python.exe -c "import tradingagents; from tradingagents.graph.trading_graph import TradingAgentsGraph; print('OK')"
```

## 2. TradingAgents Multi-Agent LLM Configuration (Zero-Key Default vs Optional External LLM)
`app/agents/trading_agents_bridge.py` executes `TradingAgentsGraph(selected_analysts=("market", "social", "news"), config=cfg)` for `"BTC-USD"` (`asset_type="crypto"`, `max_debate_rounds=1`, `max_risk_discuss_rounds=1`, `max_tool_rounds=1`, `checkpoint_enabled=False`, `output_language="Vietnamese"`, runtime cache under `artifacts/tradingagents_runtime/`). Live BTC 5m/1m candles, `patterns.py` signals, `FeatureVector` microstructure, Polymarket CLOB odds, and R4 guardrails are injected thread-safely into `tradingagents.dataflows.router.VENDOR_METHODS` and evaluated asynchronously via `asyncio.to_thread(...)` cached by `(epoch, stage_key)`.

- **Zero-Key Out-of-the-Box (`QUANT_MICROSTRUCTURE`)**: When no external LLM API keys are set, the bridge runs `QuantMicrostructureChatModel(BaseChatModel)` with zero network latency (`0` external API calls, deterministic Vietnamese structured `SentimentReport`, `ResearchPlan`, `TraderProposal`, `PortfolioDecision`).
- **Optional External LLM (`EXTERNAL_LLM`)**: Set any supported key / endpoint in PowerShell before launching; `TradingAgentsBridge` routes through native `create_tier_client` and automatically falls back to `QuantMicrostructureChatModel` on error or `llm_timeout_sec` (`15.0s` default):
  - `OPENAI_API_KEY`
  - `GOOGLE_API_KEY` or `GEMINI_API_KEY`
  - `ANTHROPIC_API_KEY`
  - `TRADINGAGENTS_LLM_BACKEND_URL` (optional OpenAI-compatible local/custom backend URL)

## 3. Run Automated Verification Suite (`pytest` & `node --check`)
```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; .\.venv\Scripts\python.exe -m pytest -q ; .\.venv\Scripts\python.exe -m pytest -q vendor/TradingAgents/tests/test_crypto_asset_mode.py ; node --check web/app.js
```

## 4. Acquire 90-Day Multi-Feed Dataset, Re-Run Discovery & Blind Holdout Verification
Downloads real Binance Spot/Futures/Index/Mark 1m klines and Polymarket Gamma/CLOB historical Holdout data, builds leak-free Train/Val/Holdout splits with `data/splits/MANIFEST.json`:

```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; .\.venv\Scripts\python.exe -u scripts\acquire_dataset.py ; .\.venv\Scripts\python.exe -u scripts\run_backtest.py --split-mode train_val --folds 5 --profile ULTRA_STRICT
```

### Reproduce `@5:00` Post-Round Discovery (Train/Val Only) & Independent Sealed Holdout Audit
```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; .\.venv\Scripts\python.exe -u research\discover_post_round_patterns.py ; .\.venv\Scripts\python.exe -u research\verify_post_round_holdout.py
```
- `research/discover_post_round_patterns.py` evaluates strictly on `data/splits/train_1m.csv` (`11,205` rounds) and `data/splits/val_1m.csv` (`5,673` rounds), outputting `artifacts/post_round_patterns_freeze.json` and `artifacts/discovery_train_val_report.md`.
- `research/verify_post_round_holdout.py` verifies `app/quant/patterns.py` SHA256 (`5265ecc5fe96643a247df7858eb36ce59529afde1c969e80c3c7f4f10c52c7ae`) and sealed Holdout checksums against `MANIFEST.json`, then evaluates frozen rules once blindly on `holdout_1m.csv` (`8,589` full-warmup rounds), `holdout_block_b_1m.csv` (`162` direct / `137` 250m-warmup rounds), and `holdout_poly_5m.jsonl` (`1,624` real Polymarket CLOB markets; `1,593` aligned epochs across Block A `1,431` + Block B `162` at `0s` and `+3s` latency).

### Reproduce `@4p–3p30s` Early Optimization (Train/Val Only) & Blind Holdout Audit
```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; .\.venv\Scripts\python.exe -u research\optimize_4m_3m30.py ; .\.venv\Scripts\python.exe -u research\verify_4m30_holdout.py
```
- `research/optimize_4m_3m30.py` trains and freezes `early-4m30-l2-v1` strictly on `data/splits/train_1m.csv` (`11,204` rounds), `data/splits/val_1m.csv` (`5,672` rounds), and `data/btc_sniper.db` diagnostics (`artifacts/early_4m30_freeze.json`, `artifacts/optimize_4m30_train_val.md`).
- `research/verify_4m30_holdout.py` verifies `app/quant/early_4m30.py` SHA256 (`7cb519aea8902ee9f0dd0b8300362d0fc7d49d65e73b8f47c0c3e77e2ae471b4`) and zero Holdout leaks, then runs blind out-of-time evaluation across `holdout_1m.csv` (`8,589` rounds), `holdout_block_b_1m.csv` (`162` rounds), `holdout_poly_5m.jsonl` (`1,592` aligned real CLOB markets at `+3s/+5s` with `0.05*p*(1-p)` taker fee + `$0.01` slippage), and DB forward replay (`artifacts/expert_verification_4m30_quant.md` & `.json`).
- **Honest R4 Guardrail Verdict**: Causality & leak audit is **CLEAN**, but `early_4m30_eligible_rules = []` (`R4_GATED`; `LOCK_CONFIRM` 76.05% WR on Holdout A comes from 41.5% coverage filtering with MM-proxy EV `-0.56¢`, while `SNIPER_4M30_CONT_CLEAN_EDGE` & `SNIPER_4M30_CT_BLOWOFF_WICK` lack statistical significance on executable real CLOB fills). Therefore `@4p–3p30s` remains surfaced in the priority card `🎯 KÈO SỚM 4P–3P30S (ƯU TIÊN)` with `TradingAgents` council diagnostics and Chainlink-vs-Spot basis divergence protection (`DELAY_VETO`), without auto-emitting unverified live entries.

## 5. Start the Unified Live Realtime Web Dashboard
Start via PowerShell launcher (prints `http://localhost:8000` and `http://<LAN_IP>:8000` for Wi-Fi pairing):

```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; pwsh -ExecutionPolicy Bypass -File .\scripts\run_server.ps1 -Port 8000
```

Or run directly via `main.py`:

```powershell
cd "C:\Users\thaiv\.gemini\antigravity\scratch\btc-5m-sniper-pro" ; .\.venv\Scripts\python.exe main.py --port 8000
```

### Environment Variables
- `SNIPER_PORT`: Bound server port (`1..65535`, default `8000`). Propagated to LAN URLs and `/api/qr.svg`.
- `SNIPER_DB_PATH`: Override unified SQLite database path (default `data/btc_sniper.db`).
- `SNIPER_ENABLE_LIVE_FEEDS`: Set `"0"` to disable external Binance/Polymarket connections in offline mode (default `"1"`).
- `SNIPER_ACCESS_KEY`: Optional cookie-based access-key gate for remote deployments.
- `SNIPER_PUBLIC_URL`: Optional explicit public URL for QR / LAN sharing.

## 6. Connecting a Phone Over Wi-Fi & 5m Entry Audio / TTS Alerts
1. Ensure PC and phone are on the **same Wi-Fi network** and allow TCP port `8000` on Private networks if prompted by Windows Firewall.
2. Open `http://localhost:8000` on PC, open **QR Wi-Fi**, and scan from your phone.
3. First `pointerdown`/`keydown` anywhere on the page (or clicking **🔔 Âm báo kèo 5p**) auto-unlocks `AudioContext` + Vietnamese `speechSynthesis`; mute & voice preferences persist in `localStorage` (`btc5m_audio_prefs_v1`).
4. **5m Entry Audio & Voice Tiers (`AlertEvent`, deduplicated per `(epoch, alert_key)` with monotonic `alert_seq`)**:
   - `PRIORITY_4M30` / `TEST`: crisp 3-tone chime + Vietnamese TTS (`"Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào Tăng/Giảm..."`) + high-visibility `#entry-alert-banner` & toast. Click **Test kèo 4p30** in the topbar (calls `POST /api/alerts/test`) to verify end-to-end audio/TTS/WebSocket delivery with zero DB/bankroll side effects.
   - `POST_ROUND_5M00`: distinct 2-tone bell for M2 Holdout-verified `@5:00` setups (`B3_VWAP240_Z2.0_S2.0_REV`, `D4_LOGIT_CONF_56`).
   - `COUNTER_TREND_3M00`: distinct 3-tone arpeggio for `@3:00` `INTRA_B3_VWAP_WICK_tau180`.
   - `ABORT` (15s `HỦY KÈO`): sawtooth warning tone + abort banner if `live_ask > P_max`, signal withdraws, or `TradingAgents` vetoes within 15s.

## 7. Unified Forward-Test, Honest Primary Grading & AI Lock Intervention (`data/btc_sniper.db`)
- `@4:00–3:30` (`210–240s`), `@3:00` (`165–180s`), and `@1:00` (`45–60s`) prediction checkpoints + signal latching + post-fee manual trade grading (Modes `A`, `B`, `C`) are persisted in `data/btc_sniper.db` (`round_predictions`, `manual_trades`).
- **Honest Primary Grading**: `primary_source` / `primary_dir` / `primary_correct` anchor strictly to early locked predictions (`SIGNAL` -> `240` -> `180` -> `60`), never overwritten by late `@1:00` flips (e.g., `epoch 1796616000` stays `primary_correct == 0`).
- **Real AI Intervention (`AILockController` + `early_4m30.py` + `TradingAgentsGraph`)**: Evaluates frozen `early-4m30-l2-v1` + 16-node `TradingAgents` consensus (`CONFIRM` / `DELAY_VETO` / `COUNTER_TREND`, including Chainlink-vs-Binance `priceToBeat` divergence veto) + causal `patterns.py` to output `AI_4M30_CONFIRMED`, `AI_CONFIRMED`, `AI_VETO_CHOP`, or `AI_COUNTER_TREND`.
- REST & WS endpoints:
  - `GET /api/state`, `WS /ws/live` (`ui_version = "20261207f"`, includes `early_4m30`, `early_4m30_signal`, `alert_event`, `alert_events`, `recent_alerts`, `alert_seq`, `boot_id`, `pattern_scan`, `post_round_signal`, `trading_agents`, `holdout_guard`, `forward_summary`)
  - `POST /api/alerts/test` (optional `{"direction": "UP"|"DOWN"}`), `GET /api/alerts/recent?limit=20`
  - `GET /api/trading-agents/latest`, `POST /api/trading-agents/evaluate`
  - `GET /api/forward/summary?limit=320`, `POST /api/forward/trades`, `DELETE /api/forward/trades/{trade_id}`, `GET /api/forward/export.csv`
- Stop-criteria (`app/quant/risk.py`): triggers `STOP_MODE_A` / `STOP_MODE_B` / `STOP_MODE_C` when the upper 95% Wilson CI of live WR falls strictly below realized post-fee break-even WR (`ci[1] < be_wr`) or when cumulative realized PnL is negative (`pnl < 0`) after `n >= 30` (Mode A / Mode C) or `n >= 50` (Mode B).

## 8. `@5:00` Post-Round & `@3:00` Counter-Trend Sniper vs R4 Holdout Guardrails
Independent blind Holdout verification (`artifacts/independent_post_round_holdout.md`) audited 24 retail "98% sure-shot" candlestick rules and 12 generalized `@5:00` + intra-round rules across `8,589` Holdout A rounds, `162` Holdout B rounds, and `1,624` real Polymarket 5m CLOB markets:

- **Retail "98% Sure-Shot" Candlesticks (Family A — R4 Gated)**: Unfiltered Pin Bar, Engulfing, Morning/Evening Star, Three Inside, Three Soldiers/Crows, Marubozu, Inside Bar Breakout/Fakeout, and Double Top/Bottom deliver **38.46%–55.93% Holdout Spot WR** (generally EV-negative after Polymarket's `54.25%` `$0.52` taker + `$0.01` slippage break-even hurdle; e.g., `A1_INVHAM_HANGMAN_5m` hits `55.93%` / `+1.68¢` on Spot yet loses `-14.95¢` on real Polymarket CLOB `+3s`). They remain surfaced in `#pattern-scan-grid` as `🔒 R4 Chẩn đoán` (`r4_gated=True`) and **never** auto-trigger `@5:00` entries.
- **M2 Verified R4-Eligible Rules (`ENABLE_ONLY_ELIGIBLE`)**:
  1. `B3_VWAP240_Z2.0_S2.0_REV` (`@5:00` 4h VWAP/ATR stretch + reversal confirmation): Holdout A Spot WR **`57.51%`** (`N=233`, CI `[51.1%, 63.7%]`, `EV@$0.52 = +3.26¢`), Index WR **`59.23%`**, Real Poly CLOB `+3s` WR **`75.0%`** (`N=44`, `EV = +20.71¢`).
  2. `D4_LOGIT_CONF_56` (`@5:00` Train-fitted L2 logistic composite, `conf >= 56%`): Holdout A Spot WR **`57.85%`** (`N=1,528`, CI `[55.4%, 60.3%]`, `EV@$0.52 = +3.60¢`), Holdout B WR **`69.57%`** (`16/23`), Real Poly CLOB `+3s` WR **`55.6%`** (`N=266`, `EV = +2.19¢`). Sub-tier `D4_LOGIT_CONF_58` stays diagnostic-only (`r4_gated=True`).
  3. `INTRA_B3_VWAP_WICK_tau180` (`@3:00` intra-round `140–210s` VWAP stretch + rejection wick, capped at `ask <= $0.28`): Holdout A WR **`31.25%`** (`N=64`, MM proxy `EV = +13.41¢`), Real Poly CLOB `+3s` WR **`30.0%`** (`N=10`, avg ask `$0.087`, `EV = +19.89¢`; small-sample caveat documented in UI).
- **Legacy Modes (`Mode A`, `Mode B`, `Mode C`) Default Fail-Safe (`app/config.py`)**: `HoldoutGuardConfig.mode_a_enabled`, `mode_b_enabled`, and `mode_c_enabled` all default to `False` due to verified `Holdout EV <= 0` under `3s–8s` mobile latency, `>=1.5x` spread, adversarial MM skew, and `$29.33` average Spot-vs-Chainlink basis gap (`10.53%` flip rate). Operators may explicitly override via `POST /api/settings`, retaining an `AUDIT OVERRIDE` warning.

## 9. Key Artifacts & Files
- `data/btc_sniper.db` — Single unified SQLite DB (WAL mode)
- `data/splits/MANIFEST.json` — Exact UTC bounds, row counts, 0-gap checks & SHA256 checksums
- `artifacts/prob_model_weights.json` — Frozen Train/Val `bayes-multifeed-t5-v4` model weights
- `artifacts/post_round_patterns_freeze.json` & `artifacts/discovery_train_val_report.md` — Frozen `@5:00` & counter-trend Train/Val discovery artifacts
- `artifacts/independent_post_round_holdout.json` & `artifacts/independent_post_round_holdout.md` — Independent blind Holdout & real Poly CLOB audit (`@5:00` / `@3:00`)
- `artifacts/post_round_verification.md` — End-to-end M1–M5 verification report
- `artifacts/early_4m30_freeze.json` & `artifacts/optimize_4m30_train_val.md` — Frozen `@4p–3p30s` (`early-4m30-l2-v1`) Train/Val + DB discovery artifacts
- `artifacts/expert_verification_4m30_quant.md` & `artifacts/expert_verification_4m30_quant.json` — Expert 1 blind Holdout A/B, real Poly CLOB, and DB replay audit (`@4p–3p30s`)
- `artifacts/expert_verification_4m30_risk.md` — Expert 2 Microstructure, TradingAgents 16-node council, Chainlink basis protection & execution risk audit
- `artifacts/expert_verification_live_e2e.md` — Expert 3 E2E test suite, live `:8000` API & Desktop/Mobile headless Chromium verification report
- `artifacts/eval_ml_v4_holdout.md`, `eval_holdout_latency.md`, `eval_adversarial_mm.md`, `eval_statistical_ci.md`, `eval_regime_failsafe.md`, `eval_early_4m_3m30.md` — Legacy/R4 evaluation reports
