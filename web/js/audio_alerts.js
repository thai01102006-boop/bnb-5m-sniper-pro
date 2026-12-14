import { state, $, fmtCent, fmtPayout, showToast, saveAudioPrefs } from "./state.js";

export function showEntryAlertBanner(ev) {
  const banner = $("entry-alert-banner");
  const tierEl = $("entry-alert-tier");
  const titleEl = $("entry-alert-title");
  const metaEl = $("entry-alert-meta");
  if (!banner || !tierEl || !titleEl || !metaEl || !ev) return;

  const tier = ev.alert_tier || "MODE_SIGNAL";
  const dir = ev.direction || "NONE";
  banner.className = "entry-alert-banner";
  if (tier === "ABORT") {
    banner.classList.add("tier-abort");
  } else if (tier === "PRIORITY_4M30" || tier === "PRE_OPEN_5M00" || tier === "TEST") {
    banner.classList.add("tier-priority");
  } else if (dir === "UP") {
    banner.classList.add("tier-up");
  } else if (dir === "DOWN") {
    banner.classList.add("tier-down");
  }

  const tierLabelMap = {
    PRIORITY_4M30: "🎯 KÈO 4P–3P30S",
    PRE_OPEN_5M00: "⏳ SẮP MỞ @5:00",
    POST_ROUND_5M00: "⏱️ KÈO @5:00",
    COUNTER_TREND_3M00: "🔄 KÈO @3:00",
    MODE_SIGNAL: "⚡ TÍN HIỆU 5P",
    ABORT: "⛔ HỦY KÈO",
    TEST: "🧪 TEST KÈO 4P30",
  };
  tierEl.textContent = tierLabelMap[tier] || "🔔 ÂM BÁO 5P";
  titleEl.textContent = ev.title_vi || ev.summary_vi || "Tín hiệu vào kèo 5 phút";

  const parts = [];
  if (ev.window_label) parts.push(ev.window_label);
  if (ev.model_prob !== null && ev.model_prob !== undefined) {
    parts.push(`P(Win) ${(Number(ev.model_prob) * 100).toFixed(1)}%`);
  }
  if (ev.max_share_price !== null && ev.max_share_price !== undefined) {
    parts.push(`P_max ${fmtCent(ev.max_share_price)} (${fmtPayout(ev.max_share_price)})`);
  }
  if (ev.target_share_ask !== null && ev.target_share_ask !== undefined) {
    parts.push(`Ask ${fmtCent(ev.target_share_ask)}`);
  }
  if (ev.true_edge !== null && ev.true_edge !== undefined) {
    const ePct = (Number(ev.true_edge) * 100).toFixed(1);
    parts.push(`Edge ${Number(ev.true_edge) >= 0 ? "+" : ""}${ePct}%`);
  }
  if (ev.is_test) parts.push("Chế độ thử nghiệm");
  metaEl.textContent = parts.join(" • ");

  banner.classList.remove("hidden");
  if (state.entryBannerTimer) {
    clearTimeout(state.entryBannerTimer);
  }
  state.entryBannerTimer = setTimeout(() => {
    banner.classList.add("hidden");
  }, 16000);
}

// ---------------- Web Audio + Vietnamese TTS ----------------
export function ensureAudioContext() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  if (!state.audioCtx) {
    state.audioCtx = new AudioCtx();
  }
  if (state.audioCtx.state === "suspended") {
    state.audioCtx.resume().catch(() => {});
  }
  if ("speechSynthesis" in window) {
    try {
      window.speechSynthesis.getVoices();
    } catch (_err) {
      // Ignore TTS warmup errors
    }
  }
  state.audioUnlocked = true;
  updateAudioUI();
  return state.audioCtx;
}

export function updateAudioUI() {
  const unlockBtn = $("btn-audio-unlock");
  const muteBtn = $("btn-audio-mute");

  if (muteBtn) {
    muteBtn.textContent = state.muted ? "🔇 Đã tắt" : "🔊 Đang bật";
    muteBtn.setAttribute("aria-pressed", String(state.muted));
  }

  if (unlockBtn) {
    if (state.muted) {
      unlockBtn.className = "btn btn-xs btn-secondary";
      unlockBtn.textContent = "🔕 Âm báo 5p: Tắt";
    } else if (state.audioUnlocked) {
      unlockBtn.className = "btn btn-xs btn-unlocked";
      unlockBtn.textContent = "🔔 Âm báo 5p: BẬT";
    } else {
      unlockBtn.className = "btn btn-xs btn-amber";
      unlockBtn.textContent = "🔔 Âm báo kèo 5p";
    }
  }

  updateEarlyAudioChip();
}

export function updateEarlyAudioChip() {
  const audioChip = $("early-4m30-audio-chip");
  if (!audioChip) return;
  audioChip.className = "fx-chip";
  if (state.muted) {
    audioChip.textContent = "🔕 Âm báo 5p: Đang tắt";
    return;
  }
  const recentRing = state.lastAlertInfo && (Date.now() - state.lastAlertInfo.tsMs < 20000);
  if (recentRing && (state.lastAlertInfo.tier === "PRIORITY_4M30" || state.lastAlertInfo.tier === "TEST")) {
    audioChip.classList.add("fx-chip-up");
    audioChip.textContent = state.lastAlertInfo.isTest ? "🔊 Test kèo 4p30 vừa phát!" : "🔊 ĐANG BÁO KÈO 4P30!";
    return;
  }
  const sig = state.payload?.early_4m30_signal;
  if (sig && sig.auto_signal_eligible && !sig.r4_gated && sig.action !== "WAIT") {
    audioChip.classList.add("fx-chip-up");
    audioChip.textContent = "🔔 Đã kích hoạt âm báo kèo 5p";
    return;
  }
  if (!state.audioUnlocked) {
    audioChip.classList.add("fx-chip-warn");
    audioChip.textContent = "🔔 Chạm trang để bật âm báo 5p";
    return;
  }
  audioChip.classList.add("fx-chip-ok");
  audioChip.textContent = "🔔 Âm báo 5p: Sẵn sàng";
}

export function playTone(ctx, freq, startOffset, duration, type = "sine", gainPeak = 0.22) {
  const now = ctx.currentTime + startOffset;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(gainPeak, now + 0.015);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + duration + 0.02);
}

export function playChime(modeOrTier, direction, soundKey = "") {
  if (state.muted || !state.soundEnabled) return;
  const ctx = ensureAudioContext();
  if (!ctx) return;

  if (modeOrTier === "ABORT" || soundKey === "abort") {
    playAbortTone();
    return;
  }

  if (
    modeOrTier === "PRIORITY_4M30" ||
    modeOrTier === "TEST" ||
    modeOrTier === "MODE_C_EARLY" ||
    modeOrTier === "EARLY_4M30_SNIPER" ||
    modeOrTier === "EARLY_4M30_LOCK" ||
    soundKey === "priority_4m30"
  ) {
    // Crisp 3-tone priority @4p-3p30s sniper chime
    if (direction === "DOWN") {
      playTone(ctx, 1174.66, 0.0, 0.11, "triangle", 0.24);
      playTone(ctx, 880.0, 0.10, 0.12, "triangle", 0.24);
      playTone(ctx, 659.25, 0.21, 0.26, "sine", 0.26);
    } else {
      playTone(ctx, 880.0, 0.0, 0.11, "triangle", 0.24);
      playTone(ctx, 1174.66, 0.10, 0.12, "triangle", 0.24);
      playTone(ctx, 1567.98, 0.21, 0.26, "sine", 0.26);
    }
    return;
  }

  if (modeOrTier === "PRE_OPEN_5M00" || soundKey === "pre_open_5m00") {
    // Urgent rising 3-note countdown chime ahead of @5:00 rollover
    playTone(ctx, 659.25, 0.0, 0.09, "triangle", 0.24);
    playTone(ctx, 987.77, 0.10, 0.10, "triangle", 0.25);
    playTone(ctx, 1318.5, 0.21, 0.20, "sine", 0.26);
    return;
  }

  if (modeOrTier === "POST_ROUND_5M00" || soundKey === "post_round_5m00") {
    // Distinct 2-tone @5:00 round-open bell chime
    if (direction === "DOWN") {
      playTone(ctx, 987.77, 0.0, 0.13, "sine", 0.22);
      playTone(ctx, 698.46, 0.14, 0.24, "sine", 0.24);
    } else {
      playTone(ctx, 783.99, 0.0, 0.13, "sine", 0.22);
      playTone(ctx, 1046.5, 0.14, 0.24, "sine", 0.24);
    }
    return;
  }

  if (
    modeOrTier === "COUNTER_TREND_3M00" ||
    modeOrTier === "MODE_B_REVERSAL" ||
    soundKey === "counter_trend_3m00"
  ) {
    // Distinct @3:00 / Mode B counter-trend arpeggio
    playTone(ctx, 659.25, 0.0, 0.12, "triangle", 0.24);
    playTone(ctx, 880.0, 0.11, 0.12, "triangle", 0.24);
    playTone(ctx, 1318.5, 0.22, 0.26, "sine", 0.26);
    return;
  }

  if (direction === "DOWN") {
    playTone(ctx, 987.77, 0.0, 0.14, "sine", 0.22);
    playTone(ctx, 740.0, 0.15, 0.24, "sine", 0.24);
  } else {
    playTone(ctx, 880.0, 0.0, 0.14, "sine", 0.22);
    playTone(ctx, 1318.5, 0.15, 0.24, "sine", 0.24);
  }
}

export function playAbortTone() {
  if (state.muted || !state.soundEnabled) return;
  const ctx = ensureAudioContext();
  if (!ctx) return;
  playTone(ctx, 520.0, 0.0, 0.14, "sawtooth", 0.2);
  playTone(ctx, 340.0, 0.15, 0.22, "sawtooth", 0.22);
  playTone(ctx, 293.66, 0.39, 0.22, "sawtooth", 0.2);
}

export function playDangerAlarmBurst(force = false) {
  if (!force && (state.muted || !state.soundEnabled)) return;
  const ctx = ensureAudioContext();
  if (!ctx) return;
  const pulses = [0.0, 0.14, 0.28, 0.42, 0.56, 0.70];
  pulses.forEach((offset, idx) => {
    const freq = idx % 2 === 0 ? 1380.0 : 920.0;
    playTone(ctx, freq, offset, 0.10, "sawtooth", 0.26);
    playTone(ctx, freq * 0.5, offset, 0.10, "square", 0.12);
  });
}

export function playCautionBeep() {
  if (state.muted || !state.soundEnabled) return;
  const ctx = ensureAudioContext();
  if (!ctx) return;
  playTone(ctx, 880.0, 0.0, 0.11, "triangle", 0.20);
  playTone(ctx, 988.0, 0.13, 0.13, "triangle", 0.20);
}

export function stopPositionAlarmLoop() {
  if (state.posAlarmTimer) {
    clearInterval(state.posAlarmTimer);
    state.posAlarmTimer = null;
  }
}

export function syncPositionAlarmLoop(level, reasonText = "") {
  const now = Date.now();
  if (level !== "danger") {
    stopPositionAlarmLoop();
    if (level === "caution" && now >= state.posSnoozeUntilMs) {
      if (now - state.lastCautionBeepMs >= 7500) {
        state.lastCautionBeepMs = now;
        playCautionBeep();
      }
    }
    return;
  }

  if (now < state.posSnoozeUntilMs) {
    stopPositionAlarmLoop();
    return;
  }

  if (now - state.lastDangerBurstMs >= 1800) {
    state.lastDangerBurstMs = now;
    playDangerAlarmBurst(false);
  }
  if (now - state.lastDangerVoiceMs >= 9000) {
    state.lastDangerVoiceMs = now;
    const speech = reasonText && reasonText.includes("CẮT LỖ")
      ? "Nguy hiểm! Đảo chiều, bán cắt lỗ ngay!"
      : "Nguy hiểm! Bán thoát ngay!";
    speakVietnamese(speech);
  }

  if (!state.posAlarmTimer) {
    state.posAlarmTimer = setInterval(() => {
      const curPos = state.activePosition;
      if (!curPos || curPos.lastLevel !== "danger") {
        stopPositionAlarmLoop();
        return;
      }
      const t = Date.now();
      if (t < state.posSnoozeUntilMs) {
        stopPositionAlarmLoop();
        return;
      }
      state.lastDangerBurstMs = t;
      playDangerAlarmBurst(false);
    }, 2200);
  }
}

export function speakVietnamese(text) {
  if (state.muted || !state.voiceEnabled || !("speechSynthesis" in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const voices = window.speechSynthesis.getVoices() || [];
    const viVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("vi"));
    if (viVoice) {
      utter.voice = viVoice;
    }
    utter.lang = "vi-VN";
    utter.rate = 1.06;
    utter.pitch = 1.02;
    window.speechSynthesis.speak(utter);
  } catch (_err) {
    // Ignore browser speech errors gracefully
  }
}

export function buildAlertSpeech(ev) {
  if (ev.voice_vi && String(ev.voice_vi).trim()) {
    return String(ev.voice_vi).trim();
  }
  const tier = ev.alert_tier || "";
  if (tier === "ABORT") {
    return "Hủy kèo! Quá giá tối đa hoặc rút tín hiệu.";
  }
  const dirWord = ev.direction === "UP" ? "Tăng" : (ev.direction === "DOWN" ? "Giảm" : "Đứng ngoài");
  const payoutSay = ev.min_net_payout_ratio
    ? `, chỉ vào nếu 1 đô ăn từ ${Number(ev.min_net_payout_ratio).toFixed(2)} đô`
    : (ev.max_share_price ? `, giá tối đa ${Math.round(Number(ev.max_share_price) * 100)} xu` : "");
  if (tier === "PRE_OPEN_5M00") {
    return `Chuẩn bị ${dirWord} phiên mới${payoutSay}.`;
  }
  if (tier === "PRIORITY_4M30" || tier === "TEST" || ev.mode === "MODE_C_EARLY") {
    return `Có kèo 5 phút mốc 4 phút 3 phút rưỡi: Vào ${dirWord}${payoutSay}.`;
  }
  if (tier === "POST_ROUND_5M00") {
    return `Có kèo 5 phút đầu phiên: Vào ${dirWord}${payoutSay}.`;
  }
  if (tier === "COUNTER_TREND_3M00" || ev.mode === "MODE_B_REVERSAL") {
    return `Có kèo 5 phút mốc 3 phút ngược xu thế: Vào ${dirWord}${payoutSay}.`;
  }
  return `Có kèo 5 phút: Vào ${dirWord}${payoutSay}.`;
}

export function triggerAlert(ev) {
  if (!ev) return;
  // Strict deduplication per (epoch, alert_key) so 1Hz ticks never spam audio
  const key = ev.alert_key
    ? `${ev.epoch ?? 0}:${ev.alert_key}`
    : `${ev.boot_id || ""}:${ev.epoch}:${ev.mode}:${ev.action}:${ev.ts_ms}`;
  if (state.seenAlertKeys.has(key)) return;
  state.seenAlertKeys.add(key);
  if (state.seenAlertKeys.size > 300) {
    const oldest = state.seenAlertKeys.values().next().value;
    if (oldest !== undefined) state.seenAlertKeys.delete(oldest);
  }

  const tier = ev.alert_tier || ev.mode || "MODE_SIGNAL";
  state.lastAlertInfo = {
    tier,
    title: ev.title_vi || ev.summary_vi || "",
    direction: ev.direction || "NONE",
    tsMs: Date.now(),
    isTest: Boolean(ev.is_test),
  };

  if (tier === "ABORT") {
    playAbortTone();
    speakVietnamese(buildAlertSpeech(ev));
    showEntryAlertBanner(ev);
    showToast(ev.title_vi || ev.summary_vi || "⚠️ HỦY KÈO — Không vào lệnh!", "abort");
    updateEarlyAudioChip();
    return;
  }

  if (!ev.is_test && (ev.mode === "MODE_A_SNIPER" || ev.mode === "MODE_B_REVERSAL" || ev.mode === "MODE_C_EARLY")) {
    state.activeRoundAlert = {
      epoch: ev.epoch,
      mode: ev.mode,
      action: ev.action,
      maxSharePrice: ev.max_share_price ?? null,
      alertedAtMs: Date.now(),
      aborted: false,
    };
    const abortEl = $("abort-banner");
    if (abortEl) abortEl.classList.add("hidden");
  }

  playChime(tier, ev.direction, ev.sound || "");
  speakVietnamese(buildAlertSpeech(ev));
  showEntryAlertBanner(ev);

  const toastVariant = (tier === "PRIORITY_4M30" || tier === "TEST") ? "priority" : "entry";
  const dirWord = ev.direction === "UP" ? "TĂNG" : (ev.direction === "DOWN" ? "GIẢM" : "WAIT");
  const pmaxText = ev.max_share_price ? ` (P_max ${fmtCent(ev.max_share_price)})` : "";
  showToast(ev.title_vi || ev.summary_vi || `${dirWord}!${pmaxText}`, toastVariant);
  updateEarlyAudioChip();
}
