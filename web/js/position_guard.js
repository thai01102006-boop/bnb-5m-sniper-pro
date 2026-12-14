import { state, $, fmtCent, showToast, saveActivePosition } from "./state.js";
import { ensureAudioContext, playTone, stopPositionAlarmLoop, syncPositionAlarmLoop } from "./audio_alerts.js";

export function getSuggestedPositionDirection(payload) {
  if (!payload) return "UP";
  const e4Dir = payload.early_4m30_signal?.direction;
  if (e4Dir === "UP" || e4Dir === "DOWN") return e4Dir;
  const decDir = payload.decision?.direction;
  if (decDir === "UP" || decDir === "DOWN") return decDir;
  const taDir = payload.trading_agents?.direction;
  if (taDir === "UP" || taDir === "DOWN") return taDir;
  const spot = payload.market?.spot_price ?? payload.features?.spot_price;
  const strike = payload.strike_state?.active_strike ?? payload.features?.active_strike;
  if (spot != null && strike != null) {
    return Number(spot) >= Number(strike) ? "UP" : "DOWN";
  }
  return "UP";
}

export function evaluateActivePositionRisk(payload, pos) {
  if (!pos || (pos.direction !== "UP" && pos.direction !== "DOWN")) {
    return {
      level: "idle",
      reason: "",
      favorUsd: null,
      curBid: null,
      curAsk: null,
      pnlPct: null,
      tauSec: null,
      futAgainstUsd: null,
    };
  }

  const mkt = payload?.market || {};
  const fv = payload?.features || {};
  const st = payload?.strike_state || {};
  const poly = payload?.polymarket || {};
  const probs = payload?.probs || {};
  const e4 = payload?.early_4m30_signal || {};

  const spot = mkt.spot_price ?? fv.spot_price ?? null;
  const strike = st.active_strike ?? fv.active_strike ?? pos.strikeAtEntry ?? null;
  const tauSec = fv.tau_sec ?? null;
  const favorUsd = (spot != null && strike != null)
    ? (pos.direction === "UP" ? Number(spot) - Number(strike) : Number(strike) - Number(spot))
    : null;

  const rawAsk = pos.direction === "UP" ? poly.up_best_ask : poly.down_best_ask;
  const rawBid = pos.direction === "UP" ? poly.up_best_bid : poly.down_best_bid;
  const curAsk = rawAsk != null ? Number(rawAsk) : null;
  const curBid = rawBid != null
    ? Number(rawBid)
    : (curAsk != null ? Math.max(0.01, curAsk - 0.02) : null);

  const entryPrice = pos.entryPrice != null ? Number(pos.entryPrice) : null;
  const pnlPct = (entryPrice && entryPrice > 0 && curBid != null)
    ? ((curBid - entryPrice) / entryPrice) * 100
    : null;

  const pUp = probs.p_up ?? e4.p_up_4m30 ?? null;
  const favorProb = pUp != null
    ? (pos.direction === "UP" ? Number(pUp) : 1 - Number(pUp))
    : null;

  const futMark = mkt.futures_mark != null ? Number(mkt.futures_mark) : null;
  let futAgainstUsd = null;
  if (spot != null && Number(spot) > 0 && futMark != null && futMark > 0) {
    const sNum = Number(spot);
    if (Math.abs(futMark - sNum) / sNum <= 0.02) {
      futAgainstUsd = pos.direction === "UP" ? (sNum - futMark) : (futMark - sNum);
    }
  }

  let level = "safe";
  let reason = "";

  const bidStr = curBid != null ? `$${curBid.toFixed(2)}` : "--";
  const pnlStr = pnlPct != null ? `, ${pnlPct >= 0 ? "+" : ""}${pnlPct.toFixed(0)}%` : "";

  // DANGER rules -> rapid siren alarm (BNB $0.01 scale)
  if (favorUsd !== null && favorUsd <= -0.05) {
    level = "danger";
    reason = `Đảo chiều ngược qua Strike (${favorUsd >= 0 ? "+" : ""}$${favorUsd.toFixed(2)}) — BÁN CẮT LỖ NGAY!`;
  } else if (tauSec !== null && tauSec <= 55 && ((favorUsd !== null && favorUsd <= 0.35) || (curBid !== null && curBid < 0.78))) {
    level = "danger";
    reason = `Còn ${Math.ceil(tauSec)}s mà sát Strike (+$${favorUsd != null ? favorUsd.toFixed(2) : "--"}) / Bid thấp (${bidStr}) — BÁN THOÁT NGAY tránh cú giật 10s cuối!`;
  } else if ((curBid !== null && curBid <= 0.45) || (pnlPct !== null && pnlPct <= -15) || (favorProb !== null && favorProb < 0.44)) {
    level = "danger";
    reason = `Kèo xấu mạnh (Bid ${bidStr}${pnlStr}) — BÁN CỨU VỐN NGAY!`;
  } else if (pos.peakFavorUsd != null && pos.peakFavorUsd >= 0.65 && favorUsd !== null && favorUsd <= Math.min(0.35, pos.peakFavorUsd * 0.35)) {
    level = "danger";
    reason = `Quay xe mất đệm từ +$${pos.peakFavorUsd.toFixed(2)} về ${favorUsd >= 0 ? "+" : ""}$${favorUsd.toFixed(2)} — CHỐT NGAY!`;
  } else if (
    (tauSec !== null && tauSec <= 80 && ((favorUsd !== null && favorUsd <= 0.50) || (curBid !== null && curBid < 0.82))) ||
    (favorUsd !== null && favorUsd <= 0.22 && (tauSec === null || tauSec <= 180)) ||
    (futAgainstUsd !== null && futAgainstUsd >= 0.14 && (favorUsd === null || favorUsd <= 0.45))
  ) {
    level = "caution";
    if (futAgainstUsd !== null && futAgainstUsd >= 0.14) {
      reason = `Futures lệch ngược -$${futAgainstUsd.toFixed(2)} — Theo dõi sát để thoát kịp nếu tụt thêm.`;
    } else if (tauSec !== null && tauSec <= 80) {
      reason = `Sắp vào phút cuối (còn ${Math.ceil(tauSec)}s), đệm mỏng — Chuẩn bị bán nếu không bứt thêm.`;
    } else {
      reason = `Đệm Strike còn mỏng (+$${favorUsd != null ? favorUsd.toFixed(2) : "--"}) — Sẵn sàng chốt nếu quay đầu.`;
    }
  }

  return { level, reason, favorUsd, curBid, curAsk, pnlPct, tauSec, futAgainstUsd };
}

export function confirmActivePosition(direction) {
  if (direction !== "UP" && direction !== "DOWN") return;
  ensureAudioContext();
  const p = state.payload;
  const fv = p?.features || {};
  const mkt = p?.market || {};
  const st = p?.strike_state || {};
  const poly = p?.polymarket || {};

  const spot = mkt.spot_price ?? fv.spot_price ?? null;
  const strike = st.active_strike ?? fv.active_strike ?? null;
  const favorUsd = (spot != null && strike != null)
    ? (direction === "UP" ? Number(spot) - Number(strike) : Number(strike) - Number(spot))
    : null;
  const rawAsk = direction === "UP" ? poly.up_best_ask : poly.down_best_ask;
  const rawBid = direction === "UP" ? poly.up_best_bid : poly.down_best_bid;
  const entryPrice = rawAsk != null ? Number(rawAsk) : (rawBid != null ? Number(rawBid) : 0.5);

  state.activePosition = {
    epoch: p?.epoch || 0,
    direction,
    entryPrice,
    strikeAtEntry: strike != null ? Number(strike) : null,
    confirmedAtMs: Date.now(),
    peakFavorUsd: favorUsd != null ? Math.max(0, favorUsd) : 0,
    lastLevel: "safe",
  };
  state.posSnoozeUntilMs = 0;
  state.posTestAlarmActive = false;
  saveActivePosition();

  // Quick confirmation chime if unmuted
  if (!state.muted && state.soundEnabled && state.audioCtx) {
    playTone(state.audioCtx, direction === "UP" ? 988.0 : 784.0, 0.0, 0.11, "triangle", 0.18);
  }

  renderPositionGuard(p);
  if (state.muted) {
    showToast(`Đã xác nhận vào ${direction} — ⚠️ Âm thanh đang TẮT, hãy bật loa để nghe còi!`, true);
  } else {
    showToast(`🛡️ Đã khóa canh lệnh ${direction} @ ${fmtCent(entryPrice)} (sẽ hú còi dồn dập nếu nguy hiểm)`, "entry");
  }
}

export function clearActivePosition(silent = false) {
  stopPositionAlarmLoop();
  state.activePosition = null;
  state.posSnoozeUntilMs = 0;
  state.posTestAlarmActive = false;
  saveActivePosition();
  renderPositionGuard(state.payload);
  if (!silent) {
    showToast("Đã tắt canh kèo hiện tại.");
  }
}

export function renderPositionGuard(payload) {
  const bar = $("position-guard-bar");
  const badge = $("pos-guard-badge");
  const statusEl = $("pos-guard-status");
  const metricsEl = $("pos-guard-metrics");
  const reasonEl = $("pos-guard-reason");
  const idleControls = $("pos-guard-idle-controls");
  const activeControls = $("pos-guard-active-controls");
  const confirmAutoBtn = $("btn-pos-confirm-auto");
  const snoozeBtn = $("btn-pos-snooze");
  if (!bar || !badge || !statusEl || !metricsEl || !reasonEl) return;

  const p = payload || state.payload;
  const curEpoch = p?.epoch ?? null;
  const curTau = p?.features?.tau_sec ?? null;

  if (state.activePosition) {
    const roundChanged = curEpoch && state.activePosition.epoch && state.activePosition.epoch !== curEpoch;
    const roundEnded = curTau !== null && curTau <= 0.5;
    if (roundChanged || roundEnded) {
      stopPositionAlarmLoop();
      state.activePosition = null;
      state.posSnoozeUntilMs = 0;
      saveActivePosition();
    }
  }

  const pos = state.activePosition;
  if (!pos) {
    stopPositionAlarmLoop();
    const suggested = getSuggestedPositionDirection(p);
    if (confirmAutoBtn) {
      confirmAutoBtn.textContent = `✅ Xác nhận đã vào ${suggested}`;
    }
    if (idleControls) idleControls.classList.remove("hidden");
    if (activeControls) activeControls.classList.add("hidden");
    if (!state.posTestAlarmActive) {
      bar.className = "pos-guard-bar state-idle";
      badge.textContent = "🛡️ CHƯA VÀO KÈO";
      statusEl.textContent = "Chỉ báo động dồn dập khi bạn bấm xác nhận đã vào kèo";
      metricsEl.textContent = `Hướng gợi ý hiện tại: ${suggested} • Bấm sau khi đã khớp lệnh trên Binance`;
      reasonEl.classList.add("hidden");
      reasonEl.textContent = "";
    }
    return;
  }

  if (idleControls) idleControls.classList.add("hidden");
  if (activeControls) activeControls.classList.remove("hidden");

  const ev = evaluateActivePositionRisk(p, pos);
  if (ev.favorUsd !== null && (pos.peakFavorUsd == null || ev.favorUsd > pos.peakFavorUsd)) {
    pos.peakFavorUsd = ev.favorUsd;
    saveActivePosition();
  }
  pos.lastLevel = ev.level;

  bar.className = `pos-guard-bar state-${ev.level}`;
  const dirLabel = pos.direction === "UP" ? "UP (TĂNG)" : "DOWN (GIẢM)";

  if (ev.level === "danger") {
    badge.textContent = `🚨 NGUY HIỂM • ${pos.direction}`;
    statusEl.textContent = `Đang giữ ${dirLabel} — CẦN BÁN THOÁT NGAY!`;
  } else if (ev.level === "caution") {
    badge.textContent = `⚠️ CẢNH GIÁC • ${pos.direction}`;
    statusEl.textContent = `Đang giữ ${dirLabel} — Đệm mỏng / sắp hết giờ`;
  } else {
    badge.textContent = `✅ ĐANG CANH • ${pos.direction}`;
    statusEl.textContent = `Đang giữ ${dirLabel} — Trạng thái ổn định`;
  }

  const parts = [`Vào @ ${fmtCent(pos.entryPrice)}`];
  if (ev.curBid !== null) parts.push(`Bid hiện tại ${fmtCent(ev.curBid)}`);
  if (ev.pnlPct !== null) parts.push(`Tạm tính ${ev.pnlPct >= 0 ? "+" : ""}${ev.pnlPct.toFixed(1)}%`);
  if (ev.favorUsd !== null) parts.push(`Đệm Strike ${ev.favorUsd >= 0 ? "+" : ""}$${ev.favorUsd.toFixed(2)}`);
  if (ev.tauSec !== null) parts.push(`Còn ${Math.max(0, Math.ceil(ev.tauSec))}s`);
  metricsEl.textContent = parts.join(" • ");

  if (ev.reason) {
    reasonEl.textContent = ev.reason;
    reasonEl.classList.remove("hidden");
  } else {
    reasonEl.textContent = "";
    reasonEl.classList.add("hidden");
  }

  if (snoozeBtn) {
    const remainSnooze = Math.ceil((state.posSnoozeUntilMs - Date.now()) / 1000);
    snoozeBtn.textContent = remainSnooze > 0 ? `🔇 Đang im (${remainSnooze}s)` : "🔇 Im còi 20s";
  }

  syncPositionAlarmLoop(ev.level, ev.reason);
}

if (typeof window !== "undefined") {
  window.__btcSniperPositionGuard = { evaluateActivePositionRisk };
}
