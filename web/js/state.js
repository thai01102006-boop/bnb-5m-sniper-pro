export const AUDIO_PREFS_KEY = "bnb5m_audio_prefs_v1";
export const ACTIVE_POS_KEY = "bnb5m_active_position_v1";

export const state = {
  payload: null,
  forwardSummary: null,
  chartTf: "1m",
  ws: null,
  wsConnected: false,
  audioCtx: null,
  audioUnlocked: false,
  muted: false,
  soundEnabled: true,
  voiceEnabled: true,
  seenAlertKeys: new Set(),
  activeRoundAlert: null,
  lastAlertInfo: null,
  entryBannerTimer: null,
  lastSettledEpoch: null,
  flashUntilMs: 0,
  lastPrefillEpoch: null,
  userEditedMode: false,
  userEditedDir: false,
  strikeNudgeInFlight: false,
  bankrollFocused: false,
  slippageFocused: false,
  strikeFocused: false,
  fetchingForward: false,
  uiVersion: null,
  todayDrawerOpen: false,
  roundsDrawerScope: "today",
  taTab: "overview",
  taEvaluating: false,
  geminiBusy: false,
  geminiModelFocused: false,
  activePosition: null,
  posAlarmTimer: null,
  posSnoozeUntilMs: 0,
  lastCautionBeepMs: 0,
  lastDangerVoiceMs: 0,
  lastDangerBurstMs: 0,
  posTestAlarmActive: false,
  tradeInputMode: "price",
};

export function loadAudioPrefs() {
  try {
    const raw = window.localStorage.getItem(AUDIO_PREFS_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object") {
      if (typeof parsed.muted === "boolean") state.muted = parsed.muted;
      if (typeof parsed.soundEnabled === "boolean") state.soundEnabled = parsed.soundEnabled;
      if (typeof parsed.voiceEnabled === "boolean") state.voiceEnabled = parsed.voiceEnabled;
    }
  } catch (_err) {
    // Ignore storage access errors (private mode / blocked storage)
  }
}

export function saveAudioPrefs() {
  try {
    window.localStorage.setItem(
      AUDIO_PREFS_KEY,
      JSON.stringify({
        muted: Boolean(state.muted),
        soundEnabled: Boolean(state.soundEnabled),
        voiceEnabled: Boolean(state.voiceEnabled),
      })
    );
  } catch (_err) {
    // Ignore storage write errors
  }
}

export function loadActivePosition() {
  try {
    const raw = window.localStorage.getItem(ACTIVE_POS_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && (parsed.direction === "UP" || parsed.direction === "DOWN")) {
      state.activePosition = parsed;
    }
  } catch (_err) {
    // Ignore storage access errors
  }
}

export function saveActivePosition() {
  try {
    if (!state.activePosition) {
      window.localStorage.removeItem(ACTIVE_POS_KEY);
    } else {
      window.localStorage.setItem(ACTIVE_POS_KEY, JSON.stringify(state.activePosition));
    }
  } catch (_err) {
    // Ignore storage write errors
  }
}

const $ = (id) => document.getElementById(id);

export function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function fmtUsd(val, decimals = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
  return "$" + Number(val).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function fmtCent(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
  return "$" + Number(val).toFixed(2);
}

export function fmtPayout(impliedProb) {
  const p = Number(impliedProb);
  if (impliedProb === null || impliedProb === undefined || Number.isNaN(p) || p <= 0.01 || p >= 0.99) {
    return "--";
  }
  return `1 ăn ${((1 / p) - 1).toFixed(2)}`;
}

export function fmtTimeFromEpoch(epochSec) {
  if (!epochSec) return "--:--:--";
  const d = new Date(Number(epochSec) * 1000);
  return d.toLocaleTimeString("vi-VN", { hour12: false });
}

export function fmtTimeRange(epoch) {
  if (!epoch) return "--:--–--:--";
  const start = new Date(Number(epoch) * 1000);
  const end = new Date((Number(epoch) + 300) * 1000);
  const f = (d) =>
    `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  return `${f(start)}–${f(end)}`;
}

export function fmtDirProb(dir, pUp, correctFlag = null) {
  if (!dir) return "—";
  const label = dir === "UP" ? "TĂNG" : "GIẢM";
  const mark = correctFlag === 1 ? " ✅" : (correctFlag === 0 ? " ❌" : "");
  if (pUp === null || pUp === undefined) return `${label}${mark}`;
  const pDir = dir === "UP" ? Number(pUp) : 1 - Number(pUp);
  return `${label} (${(pDir * 100).toFixed(1)}%)${mark}`;
}

export function primaryResultOf(r) {
  if (!r) return { correct: null, sourceLabel: "", dir: null, skipped: false };
  if (r.primary_quality_tag === "ABSTAIN_SKIP" || r.primary_quality_tag === "OVERPRICED_SKIP") {
    return {
      correct: null,
      sourceLabel: r.primary_quality_tag === "OVERPRICED_SKIP" ? "ĐẮT" : "BỎ",
      dir: null,
      skipped: true,
    };
  }
  const srcMap = { SIGNAL: "Kèo", "240": "@4p30", "180": "@3:00", "60": "@1:00" };
  if (r.primary_source) {
    return {
      correct: r.primary_correct !== undefined ? r.primary_correct : null,
      sourceLabel: srcMap[r.primary_source] || r.primary_source,
      dir: r.primary_dir || null,
      skipped: false,
    };
  }
  if (r.had_signal && r.signal_dir) {
    return { correct: r.signal_correct ?? null, sourceLabel: "Kèo", dir: r.signal_dir, skipped: false };
  }
  if (r.pred_dir_240 && r.lock_mode_240 !== "ABSTAIN_SKIP" && r.lock_mode_240 !== "OVERPRICED_SKIP") {
    return { correct: r.correct_240 ?? null, sourceLabel: "@4p30", dir: r.pred_dir_240, skipped: false };
  }
  if (r.pred_dir_180 && r.lock_mode_180 !== "ABSTAIN_SKIP" && r.lock_mode_180 !== "OVERPRICED_SKIP") {
    return { correct: r.correct_180 ?? null, sourceLabel: "@3:00", dir: r.pred_dir_180, skipped: false };
  }
  if (r.pred_dir_60) {
    return { correct: r.correct_60 ?? null, sourceLabel: "@1:00", dir: r.pred_dir_60, skipped: false };
  }
  return { correct: null, sourceLabel: "", dir: null, skipped: false };
}

export function isSameLocalDay(epochSec, refDate) {
  if (!epochSec) return false;
  const d = new Date(Number(epochSec) * 1000);
  return (
    d.getFullYear() === refDate.getFullYear() &&
    d.getMonth() === refDate.getMonth() &&
    d.getDate() === refDate.getDate()
  );
}

export function fmtTodayCell(dir, pUp, correctFlag) {
  if (!dir) return '<span class="muted-xs">—</span>';
  const shortDir = dir === "UP" ? "TĂNG" : "GIẢM";
  const pDir = pUp !== null && pUp !== undefined
    ? ` ${((dir === "UP" ? Number(pUp) : 1 - Number(pUp)) * 100).toFixed(0)}%`
    : "";
  const icon = correctFlag === 1 ? "✅" : (correctFlag === 0 ? "❌" : "");
  const cls = correctFlag === 1 ? "pnl-pos" : (correctFlag === 0 ? "pnl-neg" : "");
  return `<span class="${cls}">${shortDir}${pDir} ${icon}</span>`;
}

export function fmtAccCell(sub) {
  if (!sub || !sub.n) return { main: "0/0 (0.0%)", ci: "CI 95%: --" };
  const pct = (sub.acc * 100).toFixed(1);
  const lo = (sub.ci_lo * 100).toFixed(0);
  const hi = (sub.ci_hi * 100).toFixed(0);
  return {
    main: `${sub.correct}/${sub.n} (${pct}%)`,
    ci: `CI 95%: ${lo}%–${hi}%`,
  };
}

export function showToast(msg, variant = false) {
  const container = $("toast-container");
  if (!container) return;
  const el = document.createElement("div");
  let cls = "toast";
  let ttl = 3600;
  if (variant === true || variant === "abort") {
    cls = "toast toast-abort";
    ttl = 5600;
  } else if (variant === "priority") {
    cls = "toast toast-priority";
    ttl = 6200;
  } else if (variant === "entry") {
    cls = "toast toast-entry";
    ttl = 5200;
  }
  el.className = cls;
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => el.remove(), ttl);
}

// ---------------- Payload Normalization ----------------
export function normalizePayload(p) {
  const modeA = p.mode_a_status || p.mode_a || {};
  const modeB = p.mode_b_status || p.mode_b || {};
  const modeC = p.mode_c_status || p.mode_c || {};
  const st = p.strike_state || {
    epoch: p.epoch,
    round_start_ms: p.round_start_ms,
    round_end_ms: p.round_end_ms,
    tau_sec: p.tau_sec,
    active_strike: p.active_strike,
    strike_source: p.strike_source,
    polymarket_strike: p.polymarket_strike,
    binance_open_strike: p.binance_open_strike,
    manual_strike: p.manual_strike,
    strike_gap_usd: p.gap_to_strike_usd,
  };
  const mkt = p.market || {
    spot_price: p.spot_price ?? 0,
    futures_mark: p.futures_mark ?? 0,
    binance_index: p.binance_index ?? p.spot_price ?? 0,
    basis_bps: p.basis_bps ?? 0,
    lead_lag_10s: p.lead_lag_10s ?? 0,
    cvd_60s: p.cvd_60s ?? 0,
  };
  const probs = p.probs || p.probability || {};
  const ord = p.sized_order || {};
  const rk = p.risk_state || p.risk || {};
  const fh = p.feed_health || {};
  const dec = p.decision || {};
  return { modeA, modeB, modeC, st, mkt, probs, ord, rk, fh, dec };
}
