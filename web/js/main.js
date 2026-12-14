import { state, $, escapeHtml, loadAudioPrefs, saveAudioPrefs, loadActivePosition, showToast, fmtUsd, fmtCent, fmtPayout, fmtTimeFromEpoch, normalizePayload } from "./state.js";
import { ensureAudioContext, updateAudioUI, playAbortTone, playDangerAlarmBurst, stopPositionAlarmLoop, speakVietnamese, triggerAlert } from "./audio_alerts.js";
import { drawChart } from "./charts.js";
import { confirmActivePosition, clearActivePosition, getSuggestedPositionDirection, renderPositionGuard } from "./position_guard.js";
import { renderPreOpenBanner, renderUnifiedDecision, renderEarly4m30, renderPostRoundAndPatterns, setTaTab, renderTradingAgents, renderGeminiIntel } from "./signal_card.js";
import { updateTradePmaxHint, renderForwardSummary } from "./forward_log.js";
import { postJson, fetchForwardSummary, connectWs } from "./ws_client.js";

// ---------------- Main Payload Renderer ----------------
export function renderPayload(p) {
  if (p && p.ui_version) {
    if (state.uiVersion === null) {
      state.uiVersion = p.ui_version;
    } else if (state.uiVersion !== p.ui_version) {
      window.location.reload();
      return;
    }
  }
  state.payload = p;
  const norm = normalizePayload(p);
  const { modeA, modeB, modeC, st, mkt, rk, fh } = norm;

  // 1. Topbar Health
  const bPill = $("badge-binance");
  if (bPill) {
    const ageMs = fh.binance_age_ms ?? 999999;
    const ageText = ageMs < 60000 ? `${(ageMs / 1000).toFixed(1)}s` : "Off";
    if (!fh.binance_ok) {
      bPill.className = "pill err";
    } else if (fh.binance_degraded) {
      bPill.className = "pill warn";
    } else {
      bPill.className = "pill ok";
    }
    bPill.innerHTML = `<span class="dot"></span>Binance ${escapeHtml(ageText)}${fh.binance_degraded && fh.binance_ok ? " (Trễ)" : ""}`;
  }

  const pPill = $("badge-poly");
  const poly = p.polymarket || {};
  if (pPill) {
    const pStatus = poly.status || "UNAVAILABLE";
    pPill.className = pStatus === "ACTIVE" ? "pill ok" : (pStatus === "DEGRADED" ? "pill warn" : "pill err");
    pPill.innerHTML = `<span class="dot"></span>Poly: ${escapeHtml(pStatus)}`;
  }

  const venuePill = $("badge-venue");
  if (venuePill) {
    const venue = p.settlement_venue || "BINANCE_SPOT";
    const vShort = venue === "BINANCE_INDEX" ? "Index" : (venue === "POLYMARKET" ? "Poly" : "Spot");
    venuePill.className = venue === "POLYMARKET" ? "pill warn" : "pill ok";
    venuePill.innerHTML = `<span class="dot"></span>Settle: ${escapeHtml(vShort)}`;
  }

  const macroPill = $("badge-macro-guard");
  if (macroPill) {
    const mr = p.macro_regime || {};
    const mStatus = mr.status || mr.regime || "NORMAL";
    const isWarn = mStatus === "CASCADE" || mStatus === "EXTREME_RISK" || mStatus === "CAUTION";
    macroPill.className = isWarn ? "pill warn" : "pill ok";
    macroPill.innerHTML = `<span class="dot"></span>Macro: ${escapeHtml(mStatus)}`;
  }

  // Profile buttons
  $("btn-profile-strict")?.classList.toggle("active", p.profile === "ULTRA_STRICT");
  $("btn-profile-standard")?.classList.toggle("active", p.profile === "STANDARD");

  // LAN URLs
  const lanLink = $("lan-url-link");
  if (lanLink && p.primary_lan_url) {
    lanLink.textContent = p.primary_lan_url;
    lanLink.href = p.primary_lan_url;
  }
  const lanList = $("lan-url-list");
  if (lanList && Array.isArray(p.lan_urls)) {
    lanList.innerHTML = p.lan_urls.map((u) => `<span>• ${escapeHtml(u)}</span>`).join("");
  }

  // 2. Countdown & Cycle
  const tau = Math.max(0, Math.floor(st.tau_sec ?? p.tau_sec ?? 0));
  const mm = String(Math.floor(tau / 60)).padStart(2, "0");
  const ss = String(tau % 60).padStart(2, "0");
  $("countdown-timer").textContent = `${mm}:${ss}`;
  $("round-expiry").textContent = `Hết hạn: ${fmtTimeFromEpoch((p.epoch || 0) + 300)}`;
  const pct = Math.max(0, Math.min(100, ((300 - tau) / 300) * 100));
  $("round-progress").style.width = `${pct.toFixed(1)}%`;

  // BNB Prices (match exact Binance settlement venue: SPOT by default to avoid $0.05+ Index drift)
  const useIndex = (p.settlement_venue === "BINANCE_INDEX") && mkt.binance_index && mkt.binance_index > 0;
  const livePx = useIndex ? mkt.binance_index : (mkt.spot_price || mkt.binance_index || 0);
  $("val-spot-price").textContent = fmtUsd(livePx, 2);
  const basis = Number(mkt.basis_bps || 0);
  $("val-fut-mark").textContent = `${fmtUsd(mkt.futures_mark, 2)} (${basis >= 0 ? "+" : ""}${basis.toFixed(1)}bps)`;
  $("val-micro-summary").textContent = `Lead: ${(Number(mkt.lead_lag_10s || 0) * 10000).toFixed(1)}bps • CVD60: ${Number(mkt.cvd_60s || 0).toFixed(2)}`;

  const deltaEl = $("val-delta-strike");
  const activeStrike = st.active_strike ?? p.active_strike;
  if (activeStrike && livePx > 0) {
    const diff = livePx - activeStrike;
    deltaEl.className = `delta-badge ${diff >= 0 ? "up" : "down"}`;
    deltaEl.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(2)} USD vs Strike`;
  } else {
    deltaEl.className = "delta-badge neutral";
    deltaEl.textContent = "Chênh Strike: --";
  }

  // Strike Panel
  $("val-active-strike").textContent = fmtUsd(activeStrike, 2);
  const srcChip = $("val-strike-source");
  const srcMap = {
    MANUAL: "SỬA TAY",
    BINANCE_OPEN: "TỰ ĐỘNG BINANCE",
    POLYMARKET: "POLYMARKET",
    LIVE_SPOT: "LIVE SPOT",
    NONE: "CHỜ GIÁ",
  };
  const srcKey = st.strike_source || "NONE";
  srcChip.textContent = srcMap[srcKey] || srcKey;
  srcChip.className = srcKey === "MANUAL" ? "source-chip manual" : "source-chip";

  $("val-binance-strike").textContent = fmtUsd(st.binance_open_strike, 2);
  $("val-poly-strike").textContent = fmtUsd(st.polymarket_strike, 2);
  const gapEl = $("val-strike-gap");
  const polyBtn = $("btn-use-poly-strike");
  if (st.strike_gap_usd !== null && st.strike_gap_usd !== undefined) {
    const absGap = Math.abs(st.strike_gap_usd);
    gapEl.textContent = `${st.strike_gap_usd >= 0 ? "+" : ""}${Number(st.strike_gap_usd).toFixed(2)} USD${absGap >= 0.05 ? " ⚠️" : ""}`;
    gapEl.className = absGap >= 0.15 ? "gap-danger" : (absGap >= 0.05 ? "gap-warn" : "");
    if (polyBtn) polyBtn.classList.toggle("btn-highlight-poly", absGap >= 0.05);
  } else {
    gapEl.textContent = "--";
    gapEl.className = "";
    if (polyBtn) polyBtn.classList.remove("btn-highlight-poly");
  }

  if (!state.strikeFocused && activeStrike) {
    $("input-manual-strike").placeholder = Number(activeStrike).toFixed(2);
  }

  // Chart
  const fv = p.features || {};
  $("chart-meta").textContent = `Z: ${Number(fv.z_dist || 0) >= 0 ? "+" : ""}${Number(fv.z_dist || 0).toFixed(2)}σ • σ1m: ${(Number(fv.sigma_1m || 0) * 100).toFixed(3)}% • MTF: ${Number(fv.mtf_score || 0) >= 0 ? "+" : ""}${fv.mtf_score ?? 0}`;
  drawChart(p);

  // Pre-Open @5:00 countdown + Unified Decision Banner + R4 Guardrail
  renderPreOpenBanner(p);
  renderUnifiedDecision(p, norm);

  // Priority: @4p-3p30s Early 5m Card
  renderEarly4m30(p);

  // A. @5:00 Post-Round Signal & Counter-Trend Candlestick Card
  renderPostRoundAndPatterns(p);

  // B. Hội Đồng Đa Tác Tử TradingAgents (TauricResearch)
  renderTradingAgents(p);
  renderGeminiIntel(p);

  // Polymarket summary
  $("val-polymarket-meta").textContent = `Poly ${poly.slug || "--"} • Up: ${fmtCent(poly.up_best_ask)} | Down: ${fmtCent(poly.down_best_ask)}`;

  // Risk controls
  if (!state.bankrollFocused && rk.bankroll_usdt !== undefined) {
    $("input-bankroll").value = Number(rk.bankroll_usdt).toFixed(2);
  }
  if (!state.slippageFocused && p.slippage_buffer !== undefined) {
    $("input-slippage").value = (Number(p.slippage_buffer) * 100).toFixed(1);
  }
  $("val-consec-losses").textContent = `${rk.consecutive_losses ?? 0} / 3`;
  $("val-daily-dd").textContent = `${Number(rk.daily_drawdown_pct || 0).toFixed(1)}% / 10.0%`;
  $("val-round-signals").textContent = `${rk.signals_this_round ?? 0} / 1`;

  const riskBadge = $("risk-status-badge");
  const resetKillBtn = $("btn-reset-kill");
  const killNote = $("val-kill-note");
  if (rk.kill_switch_active) {
    riskBadge.className = "risk-badge locked";
    riskBadge.textContent = "ĐANG KHÓA (KILL-SWITCH)";
    resetKillBtn.classList.remove("hidden");
    killNote.textContent = rk.kill_switch_reason || "Vượt ngưỡng bảo vệ vốn";
  } else if (rk.regime_throttled || rk.half_size_recovery) {
    riskBadge.className = "risk-badge ok";
    riskBadge.textContent = "THẬN TRỌNG (0.5x)";
    resetKillBtn.classList.add("hidden");
    killNote.textContent = rk.half_size_recovery ? "Giảm 50% size phục hồi" : "Giảm 50% size do chop/thua";
  } else {
    riskBadge.className = "risk-badge ok";
    riskBadge.textContent = "AN TOÀN";
    resetKillBtn.classList.add("hidden");
    killNote.textContent = `HWM DD: ${Number(rk.peak_drawdown_pct || 0).toFixed(1)}% / 15.0%`;
  }

  // Embedded unified forward_summary (if present)
  if (p.forward_summary) {
    renderForwardSummary(p.forward_summary);
  } else {
    updateTradePmaxHint();
  }

  // Active position danger / exit alarm check ("Xác nhận đã vào kèo")
  renderPositionGuard(p);

  // 15s HỦY KÈO Abort Alert Check
  const abortEl = $("abort-banner");
  if (state.activeRoundAlert && state.activeRoundAlert.epoch !== p.epoch) {
    state.activeRoundAlert = null;
    if (abortEl) abortEl.classList.add("hidden");
  }

  if (
    state.activeRoundAlert &&
    !state.activeRoundAlert.aborted &&
    state.activeRoundAlert.epoch === p.epoch &&
    Date.now() - state.activeRoundAlert.alertedAtMs <= 15000
  ) {
    const ms = state.activeRoundAlert.mode === "MODE_B_REVERSAL"
      ? modeB
      : (state.activeRoundAlert.mode === "MODE_C_EARLY" ? modeC : modeA);
    const askCrossed =
      ms &&
      ms.target_share_ask !== null &&
      ms.target_share_ask !== undefined &&
      state.activeRoundAlert.maxSharePrice !== null &&
      ms.target_share_ask > state.activeRoundAlert.maxSharePrice;
    const flippedWait = ms && !ms.triggered;
    if (askCrossed || flippedWait) {
      state.activeRoundAlert.aborted = true;
      if (abortEl) abortEl.classList.remove("hidden");
      playAbortTone();
      speakVietnamese("Hủy kèo! Quá giá tối đa.");
      showToast("⚠️ HỦY KÈO / QUÁ GIÁ P_MAX — Không vào lệnh!", true);
    }
  }

  const incomingAlerts = Array.isArray(p.alert_events) && p.alert_events.length
    ? p.alert_events
    : (p.alert_event ? [p.alert_event] : []);
  for (const ev of incomingAlerts) {
    triggerAlert(ev);
  }
}

// ---------------- Event Bindings ----------------
export function bindEvents() {
  const unlockOnce = () => {
    ensureAudioContext();
    if (state.audioUnlocked) {
      document.removeEventListener("pointerdown", unlockOnce);
      document.removeEventListener("keydown", unlockOnce);
    }
  };
  document.addEventListener("pointerdown", unlockOnce, { passive: true });
  document.addEventListener("keydown", unlockOnce);

  if ("speechSynthesis" in window && typeof window.speechSynthesis.addEventListener === "function") {
    window.speechSynthesis.addEventListener("voiceschanged", () => {
      try {
        window.speechSynthesis.getVoices();
      } catch (_err) {
        // Ignore
      }
    });
  }

  $("btn-audio-unlock")?.addEventListener("click", () => {
    ensureAudioContext();
    state.muted = false;
    state.soundEnabled = true;
    state.voiceEnabled = true;
    saveAudioPrefs();
    updateAudioUI();
    showToast("Đã bật Âm báo kèo 5p & Giọng nói tiếng Việt!", "entry");
  });

  $("btn-audio-test")?.addEventListener("click", async () => {
    ensureAudioContext();
    state.muted = false;
    state.soundEnabled = true;
    state.voiceEnabled = true;
    saveAudioPrefs();
    updateAudioUI();

    try {
      const resp = await fetch("/api/alerts/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const ev = await resp.json();
      triggerAlert(ev);
    } catch (_err) {
      triggerAlert({
        boot_id: "local",
        epoch: state.payload?.epoch || 0,
        ts_ms: Date.now(),
        alert_key: `TEST_LOCAL:${Date.now()}`,
        alert_tier: "TEST",
        window_label: "@4p–3p30s",
        mode: "TEST_4M30",
        action: "BUY_UP",
        direction: "UP",
        model_prob: state.payload?.early_4m30?.confidence_4m30 ?? 0.72,
        max_share_price: state.payload?.early_4m30?.p_max_4m30 ?? 0.68,
        sound: "priority_4m30",
        title_vi: "🧪 TEST KÈO SỚM 4P–3P30S: VÀO TĂNG",
        voice_vi: "Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào Tăng.",
        summary_vi: "Test âm báo kèo 5p mốc 4p–3p30s",
        is_test: true,
      });
    }
  });

  $("btn-audio-mute")?.addEventListener("click", () => {
    state.muted = !state.muted;
    saveAudioPrefs();
    if (state.muted && "speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_err) {
        // Ignore
      }
    }
    updateAudioUI();
    showToast(state.muted ? "Đã tắt âm báo kèo 5p" : "Đã bật âm báo kèo 5p");
  });

  $("btn-dismiss-entry-alert")?.addEventListener("click", () => {
    $("entry-alert-banner")?.classList.add("hidden");
    if (state.entryBannerTimer) {
      clearTimeout(state.entryBannerTimer);
      state.entryBannerTimer = null;
    }
  });

  // Active position confirmation & rapid alarm controls
  $("btn-pos-confirm-auto")?.addEventListener("click", () => {
    confirmActivePosition(getSuggestedPositionDirection(state.payload));
  });
  $("btn-pos-enter-up")?.addEventListener("click", () => {
    confirmActivePosition("UP");
  });
  $("btn-pos-enter-down")?.addEventListener("click", () => {
    confirmActivePosition("DOWN");
  });
  $("btn-pos-exit")?.addEventListener("click", () => {
    clearActivePosition(false);
  });
  $("btn-pos-snooze")?.addEventListener("click", () => {
    state.posSnoozeUntilMs = Date.now() + 20000;
    stopPositionAlarmLoop();
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_err) {
        // Ignore
      }
    }
    renderPositionGuard(state.payload);
    showToast("Đã tạm tắt còi báo động 20 giây.");
  });
  $("btn-pos-test-alarm")?.addEventListener("click", () => {
    ensureAudioContext();
    playDangerAlarmBurst(true);
    setTimeout(() => playDangerAlarmBurst(true), 1100);
    speakVietnamese("Nguy hiểm! Bán thoát ngay!");
    const bar = $("position-guard-bar");
    const badge = $("pos-guard-badge");
    const statusEl = $("pos-guard-status");
    const reasonEl = $("pos-guard-reason");
    if (bar && !state.activePosition) {
      state.posTestAlarmActive = true;
      bar.className = "pos-guard-bar state-danger";
      if (badge) badge.textContent = "🚨 TEST CÒI NGUY HIỂM";
      if (statusEl) statusEl.textContent = "Đang thử âm thanh cảnh báo dồn dập (hú liên tục khi nguy hiểm)!";
      if (reasonEl) {
        reasonEl.textContent = "Thực tế chỉ hú còi khi bạn đã bấm 'Xác nhận đã vào kèo'.";
        reasonEl.classList.remove("hidden");
      }
      setTimeout(() => {
        state.posTestAlarmActive = false;
        renderPositionGuard(state.payload);
      }, 2300);
    }
    showToast("🚨 Đã phát còi báo động dồn dập (test)!", "abort");
  });

  // QR drawer + Copy LAN URL
  $("btn-toggle-qr")?.addEventListener("click", () => {
    const drawer = $("qr-drawer");
    const btn = $("btn-toggle-qr");
    drawer.classList.toggle("hidden");
    const isOpen = !drawer.classList.contains("hidden");
    btn.textContent = isOpen ? "Ẩn QR" : "QR Wi-Fi";
    btn.setAttribute("aria-expanded", String(isOpen));
  });

  // Full-day expandable rounds drawer
  $("btn-toggle-today-rounds")?.addEventListener("click", () => {
    state.todayDrawerOpen = !state.todayDrawerOpen;
    if (state.forwardSummary) renderForwardSummary(state.forwardSummary);
  });
  $("btn-scope-today")?.addEventListener("click", () => {
    state.roundsDrawerScope = "today";
    if (state.forwardSummary) renderForwardSummary(state.forwardSummary);
  });
  $("btn-scope-all")?.addEventListener("click", () => {
    state.roundsDrawerScope = "all";
    if (state.forwardSummary) renderForwardSummary(state.forwardSummary);
  });

  // TradingAgents Council Tabs & Force Re-evaluate
  document.querySelectorAll("[data-ta-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.getAttribute("data-ta-tab");
      if (tab) setTaTab(tab);
    });
  });

  $("btn-ta-evaluate")?.addEventListener("click", async () => {
    if (state.taEvaluating) return;
    const btn = $("btn-ta-evaluate");
    const statusEl = $("ta-eval-status");
    state.taEvaluating = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "⏳ Đang phân tích...";
    }
    if (statusEl) {
      statusEl.textContent = "Đang gọi TradingAgentsGraph...";
      statusEl.classList.remove("hidden");
    }
    try {
      const resp = await fetch("/api/trading-agents/evaluate", { method: "POST" });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || "Không thể phân tích lại TradingAgents");
      }
      const taEval = await resp.json();
      if (state.payload) {
        state.payload.trading_agents = taEval;
        renderTradingAgents(state.payload);
      }
      const stResp = await fetch("/api/state", { cache: "no-store" });
      if (stResp.ok) {
        renderPayload(await stResp.json());
      }
      if (statusEl) {
        statusEl.textContent = `Đã cập nhật (${taEval.rating || "Hold"} / ${taEval.intervention_action || "NEUTRAL"})`;
      }
      showToast(`Hội đồng TradingAgents: ${taEval.rating || "Hold"} (${taEval.intervention_action || "NEUTRAL"})`);
    } catch (err) {
      const msg = err?.message || "Lỗi phân tích TradingAgents";
      if (statusEl) {
        statusEl.textContent = `Lỗi: ${msg}`;
        statusEl.classList.remove("hidden");
      }
      showToast(`Lỗi TradingAgents: ${msg}`, true);
    } finally {
      state.taEvaluating = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "🔄 Phân tích lại AI";
      }
    }
  });

  // Gemini API Key & External Intel handlers
  $("select-gemini-model")?.addEventListener("focus", () => { state.geminiModelFocused = true; });
  $("select-gemini-model")?.addEventListener("blur", () => { state.geminiModelFocused = false; });

  $("btn-gemini-open")?.addEventListener("click", () => {
    const panel = $("trading-agents-panel");
    if (panel) panel.open = true;
    const box = $("gemini-intel-box");
    if (box) box.scrollIntoView({ behavior: "smooth", block: "center" });
    $("input-gemini-key")?.focus();
  });

  $("btn-gemini-vis")?.addEventListener("click", () => {
    const inp = $("input-gemini-key");
    const btn = $("btn-gemini-vis");
    if (!inp) return;
    const show = inp.type === "password";
    inp.type = show ? "text" : "password";
    if (btn) btn.textContent = show ? "🙈" : "👁";
  });

  $("btn-gemini-save")?.addEventListener("click", async () => {
    if (state.geminiBusy) return;
    const inp = $("input-gemini-key");
    const rawKey = (inp?.value || "").trim();
    const model = $("select-gemini-model")?.value || "gemini-3.5-flash-lite";
    const useTa = Boolean($("chk-gemini-ta-llm")?.checked);
    const alreadyConfigured = Boolean(state.payload?.external_intel?.configured);
    if (!rawKey && !alreadyConfigured) {
      showToast("Vui lòng dán Gemini API Key (AIza...) trước khi lưu.", true);
      inp?.focus();
      return;
    }
    state.geminiBusy = true;
    const saveBtn = $("btn-gemini-save");
    if (saveBtn) {
      saveBtn.disabled = true;
      saveBtn.textContent = "⏳ Đang quét tin...";
    }
    try {
      const body = {
        model,
        use_for_trading_agents: useTa,
        clear: false,
        fetch_now: true,
      };
      if (rawKey) body.api_key = rawKey;
      const ext = await postJson("/api/gemini-intel/config", body);
      if (inp && rawKey) inp.value = "";
      if (state.payload) {
        state.payload.external_intel = ext;
        renderGeminiIntel(state.payload);
      }
      if (ext.status === "ERROR") {
        showToast(`Đã lưu key nhưng quét tin lỗi: ${ext.error_detail || "Kiểm tra lại API Key"}`, true);
      } else {
        showToast(`Gemini sẵn sàng (${ext.sentiment || "NEUTRAL"} • Vĩ mô ${ext.macro_risk || "LOW"})`);
      }
    } catch (err) {
      showToast(`Lỗi lưu Gemini API Key: ${err?.message || err}`, true);
    } finally {
      state.geminiBusy = false;
      if (saveBtn) {
        saveBtn.disabled = false;
        saveBtn.textContent = "💾 Lưu & Quét tin";
      }
    }
  });

  $("btn-gemini-refresh")?.addEventListener("click", async () => {
    if (state.geminiBusy) return;
    state.geminiBusy = true;
    const refBtn = $("btn-gemini-refresh");
    if (refBtn) {
      refBtn.disabled = true;
      refBtn.textContent = "⏳ Đang quét...";
    }
    try {
      const ext = await postJson("/api/gemini-intel/refresh", {});
      if (state.payload) {
        state.payload.external_intel = ext;
        renderGeminiIntel(state.payload);
      }
      if (ext.status === "ERROR") {
        showToast(`Lỗi quét tin Gemini: ${ext.error_detail || "Error"}`, true);
      } else {
        showToast(`Đã cập nhật tin ngoài (${ext.sentiment || "NEUTRAL"} • Vĩ mô ${ext.macro_risk || "LOW"})`);
      }
    } catch (err) {
      showToast(err?.message || "Chưa có Gemini API Key", true);
    } finally {
      state.geminiBusy = false;
      if (refBtn) {
        refBtn.disabled = false;
        refBtn.textContent = "🔄 Quét tin";
      }
    }
  });

  $("btn-gemini-clear")?.addEventListener("click", async () => {
    if (state.geminiBusy) return;
    state.geminiBusy = true;
    try {
      const ext = await postJson("/api/gemini-intel/config", { clear: true, fetch_now: false });
      if ($("input-gemini-key")) $("input-gemini-key").value = "";
      if (state.payload) {
        state.payload.external_intel = ext;
        renderGeminiIntel(state.payload);
      }
      showToast("Đã xóa Gemini API Key.");
    } catch (err) {
      showToast(`Lỗi xóa key: ${err?.message || err}`, true);
    } finally {
      state.geminiBusy = false;
    }
  });

  $("btn-copy-lan")?.addEventListener("click", async () => {
    const url = $("lan-url-link")?.textContent || "";
    try {
      await navigator.clipboard.writeText(url);
      showToast(`Đã copy link Wi-Fi: ${url}`);
    } catch (_err) {
      showToast(url);
    }
  });

  // Strictness profile toggle
  $("btn-profile-strict")?.addEventListener("click", () => {
    postJson("/api/settings", { profile: "ULTRA_STRICT" })
      .then(() => showToast("Đã chuyển: Siêu khắt khe A+"))
      .catch((e) => showToast(e.message));
  });

  $("btn-profile-standard")?.addEventListener("click", () => {
    postJson("/api/settings", { profile: "STANDARD" })
      .then(() => showToast("Đã chuyển: Chuẩn (STANDARD)"))
      .catch((e) => showToast(e.message));
  });

  // 1-Tap Strike nudge buttons
  const stepButtons = Array.from(document.querySelectorAll(".btn-step"));
  stepButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.strikeNudgeInFlight) return;
      const step = Number(btn.getAttribute("data-step") || 0);
      if (!step) return;
      state.strikeNudgeInFlight = true;
      stepButtons.forEach((b) => { b.disabled = true; });
      postJson("/api/strike/nudge", {
        delta: step,
        delta_usd: step,
        epoch: state.payload?.epoch || null,
      })
        .then((updated) => {
          const nextPx = updated?.strike_state?.active_strike ?? updated?.active_strike;
          showToast(`Đã chỉnh Strike (${step >= 0 ? "+" : ""}${step}) -> ${fmtUsd(nextPx)}`);
        })
        .catch((e) => showToast(e.message))
        .finally(() => {
          state.strikeNudgeInFlight = false;
          stepButtons.forEach((b) => { b.disabled = false; });
        });
    });
  });

  // Manual Strike apply / sync / clear
  $("input-manual-strike")?.addEventListener("focus", () => { state.strikeFocused = true; });
  $("input-manual-strike")?.addEventListener("blur", () => { state.strikeFocused = false; });

  $("btn-apply-strike")?.addEventListener("click", () => {
    const raw = Number($("input-manual-strike").value);
    if (!raw || raw <= 0) {
      showToast("Vui lòng nhập mức giá Strike hợp lệ > 0");
      return;
    }
    postJson("/api/strike/override", { price: raw, epoch: state.payload?.epoch || null })
      .then(() => {
        $("input-manual-strike").value = "";
        showToast(`Đã áp dụng Strike thủ công: ${fmtUsd(raw)}`);
      })
      .catch((e) => showToast(e.message));
  });

  $("btn-use-poly-strike")?.addEventListener("click", () => {
    const polyPx = state.payload?.strike_state?.polymarket_strike ?? state.payload?.polymarket_strike;
    if (!polyPx || polyPx <= 0) {
      showToast("Polymarket chưa trả về giá Strike cho phiên này");
      return;
    }
    postJson("/api/strike/override", { price: polyPx, epoch: state.payload.epoch })
      .then(() => showToast(`Đã đồng bộ Strike Polymarket: ${fmtUsd(polyPx)}`))
      .catch((e) => showToast(e.message));
  });

  $("btn-clear-strike")?.addEventListener("click", () => {
    postJson("/api/strike/override", { clear: true, epoch: state.payload?.epoch || null })
      .then(() => showToast("Đã khôi phục Strike tự động"))
      .catch((e) => showToast(e.message));
  });

  // Chart timeframe toggle
  $("btn-tf-1m")?.addEventListener("click", () => {
    state.chartTf = "1m";
    $("btn-tf-1m").classList.add("active");
    $("btn-tf-5m").classList.remove("active");
    if (state.payload) drawChart(state.payload);
  });

  $("btn-tf-5m")?.addEventListener("click", () => {
    state.chartTf = "5m";
    $("btn-tf-5m").classList.add("active");
    $("btn-tf-1m").classList.remove("active");
    if (state.payload) drawChart(state.payload);
  });

  // Bankroll & Slippage settings
  $("input-bankroll")?.addEventListener("focus", () => { state.bankrollFocused = true; });
  $("input-bankroll")?.addEventListener("blur", () => { state.bankrollFocused = false; });
  $("input-slippage")?.addEventListener("focus", () => { state.slippageFocused = true; });
  $("input-slippage")?.addEventListener("blur", () => { state.slippageFocused = false; });

  $("btn-save-settings")?.addEventListener("click", () => {
    const bankroll = Number($("input-bankroll").value);
    const slipCents = Number($("input-slippage").value);
    if (!bankroll || bankroll <= 0) {
      showToast("Vốn Bankroll phải > 0");
      return;
    }
    const slipBuffer = Math.max(0, Math.min(0.2, (slipCents || 0) / 100));
    postJson("/api/settings", { bankroll_usdt: bankroll, slippage_buffer: slipBuffer })
      .then(() => showToast(`Đã cập nhật vốn $${bankroll.toFixed(2)} & slippage ${slipCents}¢`))
      .catch((e) => showToast(e.message));
  });

  $("btn-reset-kill")?.addEventListener("click", () => {
    postJson("/api/settings", { reset_kill_switch: true })
      .then(() => showToast("Đã mở khóa Kill-Switch"))
      .catch((e) => showToast(e.message));
  });

  // Forward-test quick form
  $("in-trade-mode")?.addEventListener("change", () => {
    state.userEditedMode = true;
    updateTradePmaxHint();
  });
  $("in-trade-dir")?.addEventListener("change", () => {
    state.userEditedDir = true;
  });
  $("in-trade-price")?.addEventListener("input", updateTradePmaxHint);
  $("in-trade-price-mode")?.addEventListener("change", () => {
    const inputMode = $("in-trade-price-mode")?.value || "payout";
    state.tradeInputMode = inputMode;
    const lbl = $("lbl-trade-price");
    const priceIn = $("in-trade-price");
    if (lbl) {
      lbl.textContent = inputMode === "payout" ? "Tỷ lệ ăn (1 ăn X.XX)" : "Giá share ($0.01–$0.99)";
    }
    if (priceIn) {
      const curVal = Number(priceIn.value);
      if (inputMode === "payout") {
        priceIn.step = "0.01";
        priceIn.min = "0.01";
        priceIn.max = "99";
        priceIn.placeholder = "0.92";
        if (!Number.isNaN(curVal) && curVal > 0 && curVal < 1.0) {
          priceIn.value = ((1.0 / curVal) - 1.0).toFixed(2);
        }
      } else {
        priceIn.step = "0.01";
        priceIn.min = "0.01";
        priceIn.max = "0.99";
        priceIn.placeholder = "0.52";
        if (!Number.isNaN(curVal) && curVal > 0) {
          priceIn.value = Math.min(0.99, Math.max(0.01, 1.0 / (1.0 + curVal))).toFixed(3);
        }
      }
    }
    updateTradePmaxHint();
  });

  $("forward-trade-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const rawVal = Number($("in-trade-price").value);
    const inputMode = $("in-trade-price-mode")?.value || state.tradeInputMode || "payout";
    const stake = Number($("in-trade-stake").value);
    let price = rawVal;
    let payoutRatio = null;
    if (inputMode === "payout") {
      if (Number.isNaN(rawVal) || rawVal <= 0 || rawVal > 99) {
        showToast("Tỷ lệ ăn phải > 0 (ví dụ 0.92 cho 1 ăn 0.92)", true);
        return;
      }
      payoutRatio = rawVal;
      price = 1.0 / (1.0 + rawVal);
    }
    if (Number.isNaN(price) || price < 0.01 || price > 0.99) {
      showToast("Giá share quy đổi phải nằm trong khoảng $0.01 – $0.99", true);
      return;
    }
    if (Number.isNaN(stake) || stake < 1.0) {
      showToast("Số USDT tối thiểu trên Binance là $1.00", true);
      return;
    }

    const liveEpoch = state.forwardSummary?.live?.epoch ?? state.payload?.epoch ?? null;
    const lastEpoch = state.forwardSummary?.last_round?.epoch ?? (liveEpoch ? liveEpoch - 300 : null);
    const epochChoice = $("in-trade-epoch").value;
    const epoch = epochChoice === "prev" ? lastEpoch : liveEpoch;

    const body = {
      mode: $("in-trade-mode").value,
      direction: $("in-trade-dir").value,
      entry_implied_prob: Number(price.toFixed(4)),
      binance_entry_price: Number(price.toFixed(4)),
      payout_ratio: payoutRatio !== null ? Number(payoutRatio.toFixed(4)) : null,
      stake_usdt: stake,
      epoch,
      note: ($("in-trade-note").value || "").trim() || null,
    };

    try {
      const resp = await fetch("/api/forward/trades", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        showToast(`Lỗi ghi lệnh: ${err.detail || "Không hợp lệ"}`, true);
        return;
      }
      $("in-trade-note").value = "";
      showToast("Đã ghi lệnh forward-test!");
      await fetchForwardSummary();
    } catch (err) {
      showToast(`Lỗi kết nối: ${err.message}`, true);
    }
  });

  $("trades-tbody")?.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-del-id]");
    if (!btn) return;
    const id = btn.getAttribute("data-del-id");
    if (!window.confirm(`Xóa lệnh #${id} khỏi nhật ký?`)) return;
    try {
      const resp = await fetch(`/api/forward/trades/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (resp.ok) {
        showToast(`Đã xóa lệnh #${id}`);
        await fetchForwardSummary();
      }
    } catch (_err) {
      // Ignore transient blip
    }
  });

  window.addEventListener("resize", () => {
    if (state.payload) drawChart(state.payload);
  });
}

// ---------------- Boot ----------------
document.addEventListener("DOMContentLoaded", async () => {
  loadAudioPrefs();
  loadActivePosition();
  bindEvents();
  updateAudioUI();
  renderPositionGuard(null);
  try {
    const resp = await fetch("/api/state");
    if (resp.ok) {
      renderPayload(await resp.json());
    }
  } catch (_err) {
    // WS will sync once connected
  }
  fetchForwardSummary();
  connectWs();
});
