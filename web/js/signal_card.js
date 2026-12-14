import { $, escapeHtml, fmtCent, fmtPayout } from "./state.js";
import { updateEarlyAudioChip } from "./audio_alerts.js";

export function renderPreOpenBanner(p) {
  const banner = $("pre-open-banner");
  const badge = $("pre-open-badge");
  const titleEl = $("pre-open-title");
  const metaEl = $("pre-open-meta");
  if (!banner || !badge || !titleEl || !metaEl) return;

  const pre = p?.pre_open_signal || null;
  if (!pre || !pre.active || (pre.direction !== "UP" && pre.direction !== "DOWN")) {
    banner.classList.add("hidden");
    banner.classList.remove("ready-click", "dir-up", "dir-down");
    return;
  }

  const dirTxt = pre.direction === "UP" ? "TĂNG (UP)" : "GIẢM (DOWN)";
  const sec = Math.max(0, Math.ceil(Number(pre.countdown_sec || 0)));
  banner.classList.remove("hidden");
  banner.classList.toggle("ready-click", Boolean(pre.ready_to_click));
  banner.classList.toggle("dir-up", pre.direction === "UP");
  banner.classList.toggle("dir-down", pre.direction === "DOWN");

  badge.textContent = pre.ready_to_click ? `🚨 BẤM NGAY (${sec}s)` : `⏳ SẮP MỞ (${sec}s)`;
  titleEl.textContent = `CHUẨN BỊ VÀO ${dirTxt} @5:00 [${pre.rule_id || "BINANCE"}]`;
  const payoutTxt = pre.min_net_payout_ratio
    ? `1 ăn >= ${Number(pre.min_net_payout_ratio).toFixed(2)}`
    : fmtPayout(pre.p_max);
  metaEl.textContent = `Tỷ lệ ăn tối thiểu: ${payoutTxt} • P_max ${fmtCent(pre.p_max)} • XS ${(Number(pre.confidence || 0) * 100).toFixed(1)}%`;
}

// ---------------- Unified Decision & R4 Holdout Renderer ----------------
export function renderGateList(ulEl, checks) {
  if (!ulEl) return;
  if (!checks || !checks.length) {
    ulEl.innerHTML = '<li class="gate-item fail"><span>Đang chờ dữ liệu...</span></li>';
    return;
  }
  ulEl.innerHTML = checks.map((c) => {
    const cls = c.passed ? "pass" : "fail";
    const icon = c.passed ? "✅" : "❌";
    return `
      <li class="gate-item ${cls}">
        <span>${icon} ${escapeHtml(c.reason_vi)}</span>
        <span class="gate-val">${escapeHtml(c.actual)}</span>
      </li>
    `;
  }).join("");
}

export function renderHoldoutGuard(p, modeA, modeB, modeC, dec) {
  const banner = $("holdout-guard-banner");
  const listEl = $("holdout-guard-list");
  const titleEl = $("holdout-guard-title");
  if (!banner || !listEl) return;

  const hg = p.holdout_guard || {};
  const aDisabled = hg.mode_a_enabled === false || Boolean(modeA.disabled_by_holdout);
  const bDisabled = hg.mode_b_enabled === false || Boolean(modeB.disabled_by_holdout);
  const cDisabled = hg.mode_c_enabled === false || Boolean(modeC.disabled_by_holdout);

  const warnings = [];
  if (Array.isArray(hg.warnings)) warnings.push(...hg.warnings);
  if (Array.isArray(dec.holdout_warnings)) {
    for (const w of dec.holdout_warnings) {
      if (!warnings.includes(w)) warnings.push(w);
    }
  }

  if (aDisabled && !warnings.some((w) => /mode\s*a/i.test(w))) {
    warnings.push("MODE A đang TẮT mặc định theo kiểm định Holdout (Holdout EV <= 0 sau spread, phí & độ trễ).");
  }
  if (bDisabled && !warnings.some((w) => /mode\s*b/i.test(w))) {
    warnings.push("MODE B đang TẮT mặc định theo kiểm định Holdout (Holdout EV <= 0 sau spread, phí & độ trễ).");
  }
  if (cDisabled && !warnings.some((w) => /mode\s*c/i.test(w))) {
    warnings.push("MODE C (4p–3p30) đang TẮT mặc định theo kiểm định Holdout (Holdout EV <= 0 trên CLOB thực @3:45).");
  }

  if (!warnings.length && !aDisabled && !bDisabled && !cDisabled) {
    banner.classList.add("hidden");
    return;
  }

  titleEl.textContent = (aDisabled || bDisabled || cDisabled)
    ? "Chế độ bị vô hiệu hóa / siết chặt do Holdout EV <= 0"
    : "Cảnh báo siết chặt ngưỡng từ Out-of-Time Holdout";

  listEl.innerHTML = warnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join("");
  banner.classList.remove("hidden");
}

export function renderUnifiedDecision(p, norm) {
  const { modeA, modeB, modeC, ord, dec } = norm;
  const hg = p.holdout_guard || {};
  const aDisabled = hg.mode_a_enabled === false || Boolean(modeA.disabled_by_holdout);
  const bDisabled = hg.mode_b_enabled === false || Boolean(modeB.disabled_by_holdout);
  const cDisabled = hg.mode_c_enabled === false || Boolean(modeC.disabled_by_holdout);

  renderHoldoutGuard(p, modeA, modeB, modeC, dec);

  // Mini mode tags
  const tagC = $("tag-mode-c-status");
  const tagA = $("tag-mode-a-status");
  const tagB = $("tag-mode-b-status");
  if (tagC) {
    tagC.textContent = cDisabled
      ? "MODE C: TẮT (R4)"
      : `MODE C (4p–3p30): ${modeC.passed_count ?? 0}/${modeC.total_count ?? 10}`;
    tagC.classList.toggle("disabled", cDisabled);
  }
  if (tagA) {
    tagA.textContent = aDisabled
      ? "MODE A: TẮT (R4)"
      : `MODE A: ${modeA.passed_count ?? 0}/${modeA.total_count ?? 8}`;
    tagA.classList.toggle("disabled", aDisabled);
  }
  if (tagB) {
    tagB.textContent = bDisabled
      ? "MODE B: TẮT (R4)"
      : `MODE B: ${modeB.passed_count ?? 0}/${modeB.total_count ?? 7}`;
    tagB.classList.toggle("disabled", bDisabled);
  }

  const banner = $("decision-banner");
  const badge = $("decision-mode-badge");
  const actionEl = $("decision-action");
  const summaryEl = $("decision-summary");

  // Pick active triggered mode (Decision / Mode A / Mode C / Mode B)
  let activeMs = null;
  let activeModeLabel = "NO TRADE";
  if (dec.action === "BUY_UP" || dec.action === "BUY_DOWN") {
    if (dec.mode === "MODE_B_REVERSAL") {
      activeMs = modeB;
      activeModeLabel = "MODE B • ĐẢO CHIỀU";
    } else if (dec.mode === "MODE_C_EARLY") {
      activeMs = modeC;
      activeModeLabel = `MODE C 4p–3p30 • ${dec.grade || "A+"}`;
    } else {
      activeMs = modeA;
      activeModeLabel = `MODE A • ${dec.grade || "A+"}`;
    }
  } else if (modeA.triggered) {
    activeMs = modeA;
    activeModeLabel = `MODE A • ${modeA.grade || "A+"}`;
  } else if (modeC.triggered) {
    activeMs = modeC;
    activeModeLabel = `MODE C 4p–3p30 • ${modeC.grade || "A+"}`;
  } else if (modeB.triggered) {
    activeMs = modeB;
    activeModeLabel = "MODE B • ĐẢO CHIỀU";
  }

  const isTriggered = Boolean(activeMs && (activeMs.triggered || dec.action === "BUY_UP" || dec.action === "BUY_DOWN"));
  const dir = (dec.direction && dec.direction !== "NONE") ? dec.direction : (activeMs?.direction || "NONE");
  const isModeB = (dec.mode === "MODE_B_REVERSAL") || (activeMs === modeB && modeB.triggered);
  const isModeC = (dec.mode === "MODE_C_EARLY") || (activeMs === modeC && modeC.triggered);

  if (isTriggered && (dir === "UP" || dir === "DOWN")) {
    if (isModeB) {
      banner.className = "decision-banner banner-reversal";
      badge.className = "mode-badge badge-b";
    } else if (isModeC) {
      banner.className = dir === "UP" ? "decision-banner banner-up" : "decision-banner banner-down";
      badge.className = "mode-badge badge-c";
    } else {
      banner.className = dir === "UP" ? "decision-banner banner-up" : "decision-banner banner-down";
      badge.className = "mode-badge badge-a";
    }
    badge.textContent = activeModeLabel;
    const multStr = isModeB && (dec.potential_multiplier || activeMs?.potential_multiplier)
      ? ` (x${Number(dec.potential_multiplier || activeMs.potential_multiplier).toFixed(1)})`
      : "";
    actionEl.textContent = dir === "UP"
      ? `🚀 MUA TĂNG (UP)${multStr}`
      : `📉 MUA GIẢM (DOWN)${multStr}`;
    summaryEl.textContent = dec.summary_vi || (isModeB
      ? `Setup đảo chiều giá rẻ ${fmtCent(activeMs?.target_share_ask)} • Mua ≤ ${fmtCent(activeMs?.max_share_price)}`
      : isModeC
      ? `Tín hiệu vào sớm 4p–3p30 • Mua ≤ ${fmtCent(activeMs?.max_share_price)}`
      : "Đạt chuẩn tín hiệu sniper thuận xu hướng.");
  } else {
    banner.className = "decision-banner banner-wait";
    badge.className = "mode-badge badge-wait";
    badge.textContent = "NO TRADE";
    actionEl.textContent = "NO TRADE — ĐỨNG NGOÀI";

    const failedA = (modeA.gate_checks || []).filter((g) => !g.passed).slice(0, 2).map((g) => g.reason_vi);
    if (aDisabled && bDisabled && cDisabled) {
      summaryEl.textContent = "Cả MODE A, MODE C (4p–3p30) và MODE B đang bị tắt bởi R4 Holdout Guardrail (Holdout EV <= 0).";
    } else if (failedA.length) {
      summaryEl.textContent = `Chưa đủ cổng A+: ${failedA.join(" • ")}`;
    } else {
      summaryEl.textContent = dec.summary_vi || "Đang chờ setup rõ ràng đạt ngưỡng EV dương.";
    }
  }

  // Metrics
  const refMs = activeMs || (!cDisabled ? modeC : (!aDisabled ? modeA : modeB));
  const pmax = dec.max_share_price ?? refMs?.max_share_price ?? null;
  const ask = dec.target_share_ask ?? refMs?.target_share_ask ?? null;
  const prob = dec.model_prob ?? refMs?.model_prob ?? null;
  const ev = dec.expected_value ?? refMs?.expected_value ?? null;
  const mult = dec.potential_multiplier ?? refMs?.potential_multiplier ?? null;
  const minPayoutTxt = dec.min_net_payout_ratio
    ? `1 ăn >= ${Number(dec.min_net_payout_ratio).toFixed(2)}`
    : fmtPayout(pmax);

  $("decision-pmax").textContent = pmax !== null && pmax !== undefined ? `${fmtCent(pmax)} (${minPayoutTxt})` : "--";
  const trueEdge = dec.true_edge ?? null;
  const edgeBit = trueEdge !== null && trueEdge !== undefined
    ? ` • Edge ${Number(trueEdge) >= 0 ? "+" : ""}${(Number(trueEdge) * 100).toFixed(1)}%`
    : "";
  $("decision-ask").textContent = (ask !== null && ask !== undefined ? `Ask: ${fmtCent(ask)}` : "Ask: Chờ CLOB") + edgeBit;

  const stakeUsdt = ord.recommended_stake_usdt ?? ord.stake_usdt ?? 0;
  const shares = ord.shares ?? 0;
  const payout = ord.potential_payout_usdt ?? 0;
  $("decision-stake").textContent = `$${Number(stakeUsdt).toFixed(2)}`;
  $("decision-payout").textContent = ord.approved
    ? `${Number(shares).toFixed(1)} CP • Nhận $${Number(payout).toFixed(2)}`
    : (ord.block_reason_vi || "Đứng ngoài");

  $("decision-prob").textContent = prob !== null && prob !== undefined ? `${(Number(prob) * 100).toFixed(1)}%` : "--%";
  const evTxt = ev !== null && ev !== undefined ? `${ev >= 0 ? "+" : ""}${(ev * 100).toFixed(1)}¢` : "--";
  const multTxt = mult !== null && mult !== undefined ? `x${Number(mult).toFixed(2)}` : "--";
  $("decision-ev").textContent = `EV: ${evTxt} • Payoff: ${multTxt}`;

  // Gate summary & collapsible lists
  const gateLine = $("gate-summary-line");
  if (gateLine) {
    const topFail = (modeA.gate_checks || []).find((g) => !g.passed)?.reason_vi || "Đang chờ";
    gateLine.textContent = `Cổng lọc — Mode C (4p–3p30) ${modeC.passed_count ?? 0}/${modeC.total_count ?? 10} • Mode A ${modeA.passed_count ?? 0}/${modeA.total_count ?? 8} • Mode B ${modeB.passed_count ?? 0}/${modeB.total_count ?? 7} (${topFail}) — Nhấn để mở`;
  }
  renderGateList($("mode-c-gates"), modeC.gate_checks);
  renderGateList($("mode-a-gates"), modeA.gate_checks);
  renderGateList($("mode-b-gates"), modeB.gate_checks);
}

// ---------------- Priority: @4p-3p30s Early 5m Card Renderer ----------------
export function renderEarly4m30(p) {
  const card = $("early-4m30-card");
  if (!card) return;

  const scan = p.early_4m30 || null;
  const sig = p.early_4m30_signal || null;
  const ta = p.trading_agents || null;

  const action = sig?.action || scan?.recommended_action || "WAIT";
  const dir = sig?.direction && sig.direction !== "NONE"
    ? sig.direction
    : (scan?.lock_direction && scan.lock_direction !== "NONE"
      ? scan.lock_direction
      : (scan?.direction_4m30 || "NONE"));
  const lockVerdict = sig?.lock_verdict || scan?.lock_verdict || "OUT_OF_WINDOW";
  const eligible = Boolean(sig?.auto_signal_eligible) && sig?.r4_gated === false;

  card.className = "early-4m30-card";
  if (action === "ENTER_UP" || (lockVerdict === "CONFIRM" && dir === "UP")) {
    card.classList.add("state-up");
  } else if (action === "ENTER_DOWN" || (lockVerdict === "CONFIRM" && dir === "DOWN")) {
    card.classList.add("state-down");
  } else if (lockVerdict === "COUNTER_TREND") {
    card.classList.add("state-counter");
  } else if (lockVerdict === "DELAY_VETO") {
    card.classList.add("state-veto");
  }

  const actionBadge = $("early-4m30-action-badge");
  if (actionBadge) {
    actionBadge.className = "early-action-badge";
    if (action === "ENTER_UP") actionBadge.classList.add("up");
    else if (action === "ENTER_DOWN") actionBadge.classList.add("down");
    else if (lockVerdict === "DELAY_VETO") actionBadge.classList.add("veto");
    actionBadge.textContent = sig?.action_label_vi || "CHỜ MỐC 4P–3P30S";
  }

  const r4Badge = $("early-4m30-r4-badge");
  if (r4Badge) {
    r4Badge.className = `pr-r4-badge ${eligible ? "verified" : "gated"}`;
    r4Badge.textContent = eligible ? "✅ R4 ĐẠT CHUẨN" : "🔒 R4 KHÓA CHẨN ĐOÁN";
  }

  const lockBadge = $("early-4m30-lock-badge");
  if (lockBadge) {
    lockBadge.className = "early-lock-badge";
    if (lockVerdict === "CONFIRM") lockBadge.classList.add("confirm");
    else if (lockVerdict === "COUNTER_TREND") lockBadge.classList.add("counter");
    else if (lockVerdict === "DELAY_VETO") lockBadge.classList.add("veto");
    const lockDirTxt = (sig?.lock_direction && sig.lock_direction !== "NONE")
      ? ` • ${sig.lock_direction === "UP" ? "TĂNG" : "GIẢM"}`
      : "";
    lockBadge.textContent = `${lockVerdict}${lockDirTxt}`;
  }

  const setupTitle = $("early-4m30-setup-title");
  if (setupTitle) {
    const setupId = sig?.setup_id && sig.setup_id !== "NONE"
      ? sig.setup_id
      : (scan?.best_setup?.setup_id || "NONE");
    const setupName = sig?.setup_name_vi || scan?.best_setup?.name_vi || "";
    if (setupId !== "NONE") {
      setupTitle.textContent = setupName ? `${setupId} — ${setupName}` : setupId;
    } else if (scan?.in_window) {
      const dTxt = scan.direction_4m30 === "UP" ? "TĂNG" : "GIẢM";
      setupTitle.textContent = `Cửa sổ @4p–3p30s đang mở • Dự báo: ${dTxt} (${lockVerdict})`;
    } else {
      const tauVal = Number(p.tau_sec ?? scan?.tau_sec ?? 0);
      setupTitle.textContent = `Canh cửa sổ @4p–3p30s (tau ${tauVal.toFixed(0)}s • Mốc kích hoạt 210s–240s)`;
    }
  }

  const explEl = $("early-4m30-explanation");
  if (explEl) {
    explEl.textContent =
      sig?.explanation_vi ||
      scan?.lock_reason_vi ||
      "Đang đồng bộ nến 1m đã đóng & vi cấu trúc đa sàn cho mốc @4p–3p30s...";
  }

  // Calibrated P(Win)
  const pUp = sig?.p_up_4m30 ?? scan?.p_up_4m30 ?? null;
  const pWin = sig?.model_prob ?? scan?.confidence_4m30 ?? (pUp !== null ? Math.max(Number(pUp), 1 - Number(pUp)) : null);
  const dir4m30 = (dir === "UP" || dir === "DOWN") ? dir : (scan?.direction_4m30 || "NONE");
  const dirLabel = dir4m30 === "UP" ? "TĂNG" : (dir4m30 === "DOWN" ? "GIẢM" : "--");
  if ($("early-4m30-prob")) {
    $("early-4m30-prob").textContent = pWin !== null && pWin !== undefined
      ? `${(Number(pWin) * 100).toFixed(1)}% (${dirLabel})`
      : "--%";
  }
  if ($("early-4m30-prob-sub")) {
    $("early-4m30-prob-sub").textContent = pUp !== null && pUp !== undefined
      ? `P(Tăng): ${(Number(pUp) * 100).toFixed(1)}% • ${scan?.model_version || "early-4m30-l2-v1"}`
      : "Chưa đủ dữ liệu nến 1m";
  }

  // TradingAgents consensus
  const taRating = sig?.trading_agents_rating ?? ta?.rating ?? "--";
  const taAct = sig?.trading_agents_action ?? ta?.trader_action ?? "--";
  const taInterv = sig?.trading_agents_intervention ?? ta?.intervention_action ?? "NEUTRAL";
  if ($("early-4m30-ta")) {
    $("early-4m30-ta").textContent = `${taRating} / ${taInterv}`;
  }
  if ($("early-4m30-ta-sub")) {
    const bvb = ta ? Number(ta.bull_vs_bear_score ?? 0) : 0;
    const agreeTxt = sig?.trading_agents_confirmed ? "✅ Đồng thuận" : "Chẩn đoán";
    $("early-4m30-ta-sub").textContent = `Trader: ${taAct} • BvB ${bvb >= 0 ? "+" : ""}${bvb.toFixed(1)} (${agreeTxt})`;
  }

  // P_max & Poly Ask / Edge
  const pMax = sig?.p_max ?? scan?.p_max_4m30 ?? null;
  const polyAsk = sig?.poly_ask ?? scan?.poly_ask_4m30 ?? null;
  const edge = scan?.poly_edge_4m30 ?? sig?.expected_value ?? null;
  if ($("early-4m30-pmax")) {
    $("early-4m30-pmax").textContent = pMax !== null && pMax !== undefined ? fmtCent(pMax) : "--";
  }
  if ($("early-4m30-ask-edge")) {
    const askTxt = polyAsk !== null && polyAsk !== undefined ? fmtCent(polyAsk) : "Chờ CLOB";
    const edgeTxt = edge !== null && edge !== undefined
      ? `${Number(edge) >= 0 ? "+" : ""}${(Number(edge) * 100).toFixed(1)}¢`
      : "--";
    $("early-4m30-ask-edge").textContent = `Ask: ${askTxt} • Edge: ${edgeTxt}`;
  }

  // Holdout WR / Wilson 95% CI / EV
  const hEl = $("early-4m30-holdout");
  const hSub = $("early-4m30-holdout-sub");
  if (hEl && hSub) {
    if (sig?.holdout_wr !== null && sig?.holdout_wr !== undefined) {
      const wrStr = `${(Number(sig.holdout_wr) * 100).toFixed(1)}%`;
      const evStr = sig.holdout_ev_post_fee !== null && sig.holdout_ev_post_fee !== undefined
        ? ` • EV ${Number(sig.holdout_ev_post_fee) >= 0 ? "+" : ""}${(Number(sig.holdout_ev_post_fee) * 100).toFixed(2)}¢`
        : "";
      hEl.textContent = `WR ${wrStr}${evStr}`;
      const lo = sig.holdout_ci_low !== null && sig.holdout_ci_low !== undefined ? `${(Number(sig.holdout_ci_low) * 100).toFixed(1)}%` : "--";
      const hi = sig.holdout_ci_high !== null && sig.holdout_ci_high !== undefined ? `${(Number(sig.holdout_ci_high) * 100).toFixed(1)}%` : "--";
      hSub.textContent = `CI 95%: ${lo}–${hi} • N=${sig.holdout_sample_n ?? "--"}`;
    } else if (scan?.best_setup) {
      const bs = scan.best_setup;
      hEl.textContent = "R4 Chẩn đoán";
      hSub.textContent = `Val WR ${(Number(bs.val_wr || 0) * 100).toFixed(1)}% (n=${bs.val_n || 0}) • Chưa đạt Holdout EV>0`;
    } else {
      hEl.textContent = "R4 Chẩn đoán";
      hSub.textContent = "Chỉ tự báo kèo khi Holdout + CLOB EV > 0";
    }
  }

  // Diagnostics chips (escaped)
  const chipsEl = $("early-4m30-chips");
  if (chipsEl) {
    const d = scan?.diagnostics || null;
    if (d) {
      const items = [
        `CLV 1m: ${Number(d.clv_1m ?? 0).toFixed(2)}`,
        `Wick ngược: ${(Number(d.opp_wick_ratio ?? 0) * 100).toFixed(0)}%`,
        `NTVI Align: ${Number(d.ntvi_align ?? 0) >= 0 ? "+" : ""}${Number(d.ntvi_align ?? 0).toFixed(2)}`,
        `Flips <1m: ${Number(d.subminute_flip_count ?? 0)}`,
        `Z-Dist: ${Number(d.z_dist ?? 0) >= 0 ? "+" : ""}${Number(d.z_dist ?? 0).toFixed(2)}σ`,
        `Strike Gap: $${Number(d.strike_gap_usd ?? 0).toFixed(1)}`,
      ];
      chipsEl.innerHTML = items.map((txt) => `<span class="fx-chip">${escapeHtml(txt)}</span>`).join("");
    } else {
      chipsEl.innerHTML = '<span class="fx-chip">CLV 1m: --</span><span class="fx-chip">NTVI Align: --</span>';
    }
  }

  const reasonsEl = $("early-4m30-reasons");
  if (reasonsEl) {
    const vetoes = Array.isArray(sig?.veto_reasons_vi) && sig.veto_reasons_vi.length
      ? sig.veto_reasons_vi
      : (Array.isArray(scan?.veto_reasons_vi) ? scan.veto_reasons_vi : []);
    reasonsEl.textContent = vetoes.length ? `Lọc bẫy: ${vetoes.join(" • ")}` : "";
  }

  updateEarlyAudioChip();
}

// ---------------- A. @5:00 Post-Round & Counter-Trend Renderer ----------------
export function renderPostRoundAndPatterns(p) {
  const prs = p.post_round_signal || {};
  const scan = p.pattern_scan || {};
  const rec = scan.post_round_rec || {};
  const ct = scan.counter_trend_state || {};
  const patterns = Array.isArray(scan.patterns) ? scan.patterns : [];

  // @5:00 Capture Chip in #section-results
  const cap500 = $("cap-500");
  if (cap500) {
    cap500.className = "fx-chip";
    const act = prs.action || "WAIT";
    const rId = prs.rule_id || rec.rule_id || "NONE";
    if (act === "ENTER_UP") {
      cap500.classList.add("fx-chip-up");
      cap500.textContent = `@5:00: 🚀 TĂNG [${rId}]`;
    } else if (act === "ENTER_DOWN") {
      cap500.classList.add("fx-chip-down");
      cap500.textContent = `@5:00: 📉 GIẢM [${rId}]`;
    } else if (rId && rId !== "NONE") {
      cap500.classList.add("fx-chip-hold");
      cap500.textContent = `@5:00: 🛡️ LỌC (${rId})`;
    } else {
      cap500.textContent = "@5:00: ⏳ ĐỨNG NGOÀI";
    }
  }

  const card = $("post-round-card");
  if (card) {
    card.className = "post-round-card";
    if (prs.action === "ENTER_UP") card.classList.add("state-up");
    else if (prs.action === "ENTER_DOWN") card.classList.add("state-down");
  }

  const actionBadge = $("pr-action-badge");
  if (actionBadge) {
    actionBadge.className = "pr-action-badge";
    if (prs.action === "ENTER_UP") actionBadge.classList.add("up");
    else if (prs.action === "ENTER_DOWN") actionBadge.classList.add("down");
    actionBadge.textContent = prs.action_label_vi || rec.action_label_vi || "ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)";
  }

  const r4Badge = $("pr-r4-badge");
  if (r4Badge) {
    const verified = Boolean(prs.holdout_ev_verified) && prs.r4_gated === false;
    r4Badge.className = `pr-r4-badge ${verified ? "verified" : "gated"}`;
    r4Badge.textContent = verified ? "✅ R4 ĐẠT CHUẨN M2" : "🔒 R4 KHÓA CHẨN ĐOÁN";
  }

  const ruleChip = $("pr-rule-chip");
  if (ruleChip) ruleChip.textContent = prs.rule_id || rec.rule_id || "NONE";

  const ruleName = $("pr-rule-name");
  if (ruleName) ruleName.textContent = prs.rule_name_vi || rec.rule_name_vi || "Chưa có tín hiệu @5:00 đạt chuẩn";

  const explEl = $("pr-explanation");
  if (explEl) explEl.textContent = prs.explanation_vi || rec.explanation_vi || "Đang quét nến khép kín & vi cấu trúc đa sàn...";

  const wrEl = $("pr-holdout-wr");
  if (wrEl) {
    wrEl.textContent = (prs.holdout_wr !== null && prs.holdout_wr !== undefined)
      ? `${(Number(prs.holdout_wr) * 100).toFixed(2)}%`
      : "--";
  }

  const ciEl = $("pr-holdout-ci");
  if (ciEl) {
    ciEl.textContent = (prs.holdout_ci_low !== null && prs.holdout_ci_low !== undefined && prs.holdout_ci_high !== null && prs.holdout_ci_high !== undefined)
      ? `${(Number(prs.holdout_ci_low) * 100).toFixed(1)}%–${(Number(prs.holdout_ci_high) * 100).toFixed(1)}%`
      : "--";
  }

  const evEl = $("pr-holdout-ev");
  if (evEl) {
    if (prs.holdout_ev_post_fee !== null && prs.holdout_ev_post_fee !== undefined) {
      const evVal = Number(prs.holdout_ev_post_fee) * 100;
      evEl.textContent = `${evVal >= 0 ? "+" : ""}${evVal.toFixed(2)}¢/cp`;
      evEl.className = evVal >= 0 ? "pnl-pos" : "pnl-neg";
    } else {
      evEl.textContent = "--";
      evEl.className = "";
    }
  }

  const nEl = $("pr-holdout-n");
  if (nEl) {
    const nTxt = (prs.holdout_sample_n !== null && prs.holdout_sample_n !== undefined) ? `N=${prs.holdout_sample_n}` : "N=--";
    const pmaxTxt = (prs.p_max !== null && prs.p_max !== undefined)
      ? ` • P_max ${fmtCent(prs.p_max)} (${fmtPayout(prs.p_max)})`
      : "";
    const edgeTxt = (prs.true_edge !== null && prs.true_edge !== undefined)
      ? ` • Edge ${prs.true_edge >= 0 ? "+" : ""}${(Number(prs.true_edge) * 100).toFixed(1)}%`
      : "";
    const askTxt = (prs.poly_ask !== null && prs.poly_ask !== undefined) ? ` • Ask ${fmtCent(prs.poly_ask)}` : "";
    nEl.textContent = `${nTxt}${pmaxTxt}${edgeTxt}${askTxt}`;
  }

  // Counter-Trend Microstructure Strip
  const ctStrip = $("ct-state-strip");
  const ctBadge = $("ct-status-badge");
  if (ctStrip) ctStrip.classList.toggle("active", Boolean(ct.active));
  if (ctBadge) {
    ctBadge.className = "ct-status-badge";
    if (ct.active) {
      if (ct.direction === "UP") ctBadge.classList.add("up");
      else if (ct.direction === "DOWN") ctBadge.classList.add("down");
      const dTxt = ct.direction === "UP" ? "TĂNG" : (ct.direction === "DOWN" ? "GIẢM" : "CỰC TRỊ");
      ctBadge.textContent = `⚡ NGƯỢC XU THẾ: ${dTxt}`;
    } else {
      ctBadge.textContent = "NGƯỢC XU THẾ: BÌNH THƯỜNG";
    }
  }

  const rsi2 = Number(ct.rsi2 ?? 50);
  const bb = Number(ct.bb_pct_b ?? 0.5);
  const zw = Number(ct.z_vwap ?? 0);
  const cvdDiv = Number(ct.cvd_divergence ?? 0);
  const absorb = Number(ct.absorption_score ?? 0);
  if ($("ct-rsi2")) $("ct-rsi2").textContent = `RSI(2): ${rsi2.toFixed(1)}`;
  if ($("ct-bb")) $("ct-bb").textContent = `BB%B: ${bb.toFixed(2)}`;
  if ($("ct-zvwap")) $("ct-zvwap").textContent = `Z_VWAP: ${zw >= 0 ? "+" : ""}${zw.toFixed(2)}`;
  if ($("ct-streak")) $("ct-streak").textContent = `Streak: 1m(${ct.streak_1m ?? 0}) / 5m(${ct.streak_5m ?? 0})`;
  if ($("ct-cvd-div")) $("ct-cvd-div").textContent = `CVD Div: ${cvdDiv >= 0 ? "+" : ""}${cvdDiv.toFixed(2)}`;
  if ($("ct-absorb")) $("ct-absorb").textContent = `Hấp thụ: ${absorb.toFixed(2)}`;
  if ($("ct-summary-vi")) $("ct-summary-vi").textContent = ct.summary_vi || "Chưa có dữ liệu trạng thái ngược xu thế.";

  // Triggers & Counter-factors lists (strictly escaped)
  const trigUl = $("pr-triggers-list");
  if (trigUl) {
    const trigs = Array.isArray(prs.triggers_vi) && prs.triggers_vi.length ? prs.triggers_vi : (rec.triggers_vi || []);
    trigUl.innerHTML = trigs.length
      ? trigs.map((t) => `<li>${escapeHtml(t)}</li>`).join("")
      : '<li class="muted-xs">Chưa có yếu tố kích hoạt đạt chuẩn M2.</li>';
  }

  const cntUl = $("pr-counters-list");
  if (cntUl) {
    const cnts = Array.isArray(prs.counter_factors_vi) && prs.counter_factors_vi.length ? prs.counter_factors_vi : (rec.counter_factors_vi || []);
    cntUl.innerHTML = cnts.length
      ? cnts.map((c) => `<li>${escapeHtml(c)}</li>`).join("")
      : '<li class="muted-xs">Không có cảnh báo cản trở nổi bật.</li>';
  }

  const cavEl = $("pr-holdout-caveat");
  if (cavEl) cavEl.textContent = prs.holdout_caveat_vi || rec.holdout_caveat_vi || "";

  // Detected Patterns List (distinguish R4-eligible vs R4-gated diagnostic patterns)
  const countEl = $("pattern-scan-count");
  if (countEl) countEl.textContent = String(patterns.length);

  const gridEl = $("pattern-scan-grid");
  if (gridEl) {
    if (!patterns.length) {
      gridEl.innerHTML = '<div class="muted-xs">Chưa phát hiện mẫu hình nến nổi bật trong cửa sổ hiện tại.</div>';
    } else {
      gridEl.innerHTML = patterns.map((pat) => {
        const isElig = Boolean(pat.auto_signal_eligible) && !pat.r4_gated;
        const cardCls = isElig ? "eligible" : "gated";
        const dirCls = pat.direction === "UP" ? "fx-chip-up" : "fx-chip-down";
        const dirTxt = pat.direction === "UP" ? "TĂNG" : "GIẢM";
        const r4Tag = isElig
          ? '<span class="fx-chip fx-chip-ok">✅ R4 Đạt chuẩn M2</span>'
          : '<span class="fx-chip fx-chip-warn">🔒 R4 Chẩn đoán</span>';
        const strengthPct = Math.round(Number(pat.strength ?? 0) * 100);
        return `
          <div class="pattern-card ${cardCls}">
            <div class="pattern-card-head">
              <span class="pattern-title">${escapeHtml(pat.name_vi || pat.name_en || pat.id)}</span>
              <div class="pattern-meta">
                <span class="fx-chip ${dirCls}">${dirTxt} (${escapeHtml(pat.timeframe || "1m")})</span>
                ${r4Tag}
              </div>
            </div>
            <div class="muted-xs">${escapeHtml(pat.id)} • ${escapeHtml(pat.category)} • Cường độ ${strengthPct}%${pat.retail_claim ? ` • Dân gian: "${escapeHtml(pat.retail_claim)}"` : ""}</div>
            <div class="pattern-explain">${escapeHtml(pat.explanation_vi || "")}</div>
            ${pat.empirical_note_vi ? `<div class="pattern-note">📊 ${escapeHtml(pat.empirical_note_vi)}</div>` : ""}
          </div>
        `;
      }).join("");
    }
  }
}

// ---------------- B. TradingAgents Multi-Agent Council Renderer ----------------
export function setTaTab(tabName) {
  state.taTab = tabName;
  document.querySelectorAll("[data-ta-tab]").forEach((btn) => {
    const active = btn.getAttribute("data-ta-tab") === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  const panes = {
    overview: $("ta-pane-overview"),
    analysts: $("ta-pane-analysts"),
    debate: $("ta-pane-debate"),
    risk: $("ta-pane-risk"),
  };
  Object.entries(panes).forEach(([k, el]) => {
    if (el) el.classList.toggle("hidden", k !== tabName);
  });
}

export function renderTradingAgents(p) {
  const ta = p.trading_agents || {};
  const rating = ta.rating || "Hold";
  const traderAct = ta.trader_action || "Hold";
  const intAct = ta.intervention_action || "NEUTRAL";
  const engMode = ta.engine_mode || "QUANT_MICROSTRUCTURE";
  const bull = Number(ta.bull_score ?? 0);
  const bear = Number(ta.bear_score ?? 0);
  const diff = Number(ta.bull_vs_bear_score ?? (bull - bear));

  if ($("ta-engine-badge")) $("ta-engine-badge").textContent = engMode;

  const rBadge = $("ta-rating-badge");
  if (rBadge) {
    rBadge.textContent = `PM: ${rating}`;
    rBadge.className = "ta-pill rating";
    if (rating === "Buy" || rating === "Overweight") rBadge.classList.add("buy");
    else if (rating === "Sell" || rating === "Underweight") rBadge.classList.add("sell");
  }

  const tBadge = $("ta-trader-badge");
  if (tBadge) {
    tBadge.textContent = `Trader: ${traderAct}`;
    tBadge.className = "ta-pill trader";
    if (traderAct === "Buy") tBadge.classList.add("buy");
    else if (traderAct === "Sell") tBadge.classList.add("sell");
  }

  const iBadge = $("ta-intervention-badge");
  if (iBadge) {
    iBadge.textContent = intAct;
    iBadge.className = "ta-pill intervention";
    if (intAct === "CONFIRM") iBadge.classList.add("confirm");
    else if (intAct === "DELAY_VETO") iBadge.classList.add("veto");
    else if (intAct === "COUNTER_TREND") iBadge.classList.add("counter");
  }

  if ($("ta-bvb-badge")) $("ta-bvb-badge").textContent = `Bull ${bull.toFixed(1)} vs Bear ${bear.toFixed(1)}`;

  if ($("ta-meta-line")) {
    const lat = Number(ta.latency_ms ?? 0).toFixed(0);
    const cacheTxt = ta.cached ? " • cache" : "";
    const errTxt = ta.error_detail ? ` • Lỗi: ${ta.error_detail}` : "";
    $("ta-meta-line").textContent = `${ta.ticker || "BNB-USD"} (${ta.asset_type || "crypto"}) • ${ta.stage_key || "@MONITOR"} • Phiên ${ta.epoch || p.epoch || "--"} • ${lat}ms${cacheTxt}${errTxt}`;
  }

  // Safe textContent bindings across all 4 tabs
  if ($("ta-portfolio-decision")) $("ta-portfolio-decision").textContent = ta.portfolio_decision_vi || "Chưa có phán quyết Portfolio Manager.";
  if ($("ta-trader-proposal")) $("ta-trader-proposal").textContent = ta.trader_proposal_vi || "Chưa có đề xuất Trader.";
  if ($("ta-explanation-vi")) $("ta-explanation-vi").textContent = ta.explanation_vi || "Đang đồng bộ giải thích can thiệp AI.";
  const resPlan = ta.research_plan_vi ?? ta.research_manager_vi ?? "Chưa có kế hoạch nghiên cứu.";
  if ($("ta-research-plan")) $("ta-research-plan").textContent = resPlan;

  if ($("ta-market-report")) $("ta-market-report").textContent = ta.market_report_vi || ta.analyst_summary_vi || "Chưa có báo cáo Market Analyst.";
  if ($("ta-sentiment-report")) $("ta-sentiment-report").textContent = ta.sentiment_report_vi || "Chưa có báo cáo Sentiment / Orderflow.";
  if ($("ta-news-report")) $("ta-news-report").textContent = ta.news_report_vi || "Chưa có báo cáo News / Polymarket.";

  if ($("ta-bull-score")) $("ta-bull-score").textContent = bull.toFixed(1);
  if ($("ta-bear-score")) $("ta-bear-score").textContent = bear.toFixed(1);
  if ($("ta-bvb-diff")) $("ta-bvb-diff").textContent = `Chênh lệch: ${diff >= 0 ? "+" : ""}${diff.toFixed(2)}`;
  const totalBvB = bull + bear;
  const bullPct = totalBvB > 0 ? Math.max(8, Math.min(92, (bull / totalBvB) * 100)) : 50;
  if ($("ta-bvb-bar-bull")) $("ta-bvb-bar-bull").style.width = `${bullPct.toFixed(1)}%`;
  if ($("ta-bvb-bar-bear")) $("ta-bvb-bar-bear").style.width = `${(100 - bullPct).toFixed(1)}%`;

  if ($("ta-bull-thesis")) $("ta-bull-thesis").textContent = ta.bull_summary_vi ?? ta.bull_thesis_vi ?? "--";
  if ($("ta-bear-thesis")) $("ta-bear-thesis").textContent = ta.bear_summary_vi ?? ta.bear_thesis_vi ?? "--";
  if ($("ta-research-manager")) $("ta-research-manager").textContent = resPlan;

  if ($("ta-risk-aggressive")) $("ta-risk-aggressive").textContent = ta.aggressive_risk_vi ?? ta.risk_aggressive_vi ?? "--";
  if ($("ta-risk-neutral")) $("ta-risk-neutral").textContent = ta.neutral_risk_vi ?? ta.risk_neutral_vi ?? "--";
  if ($("ta-risk-conservative")) $("ta-risk-conservative").textContent = ta.conservative_risk_vi ?? ta.risk_conservative_vi ?? "--";
  if ($("ta-risk-summary")) $("ta-risk-summary").textContent = ta.risk_debate_vi || ta.portfolio_decision_vi || "--";
}

export function renderGeminiIntel(p) {
  const ext = p?.external_intel || {};
  const configured = Boolean(ext.configured);
  const status = ext.status || (configured ? "READY" : "DISABLED");
  const masked = ext.masked_key || "";
  const model = ext.model || "gemini-3.5-flash-lite";

  const topBtn = $("btn-gemini-open");
  if (topBtn) {
    topBtn.textContent = configured ? `🔑 Gemini: BẬT` : "🔑 API Key Gemini";
    topBtn.classList.toggle("btn-cyan", configured && status === "OK");
    topBtn.classList.toggle("btn-secondary", !(configured && status === "OK"));
  }

  const headerPill = $("ta-gemini-badge");
  if (headerPill) {
    headerPill.className = "ta-pill gemini-pill";
    if (!configured) {
      headerPill.textContent = "Gemini ngoài: Chưa có Key";
    } else if (status === "OK") {
      headerPill.classList.add("active");
      headerPill.textContent = `Gemini ngoài: ${ext.sentiment || "NEUTRAL"} • Vĩ mô ${ext.macro_risk || "LOW"}`;
    } else if (status === "ERROR") {
      headerPill.classList.add("err");
      headerPill.textContent = "Gemini ngoài: Lỗi Key/Quota";
    } else {
      headerPill.classList.add("warn");
      headerPill.textContent = `Gemini ngoài: ${status}`;
    }
  }

  const stPill = $("gemini-status-pill");
  if (stPill) {
    stPill.className = "fx-chip";
    if (!configured) {
      stPill.textContent = "Chưa cấu hình";
    } else if (status === "OK") {
      stPill.classList.add("fx-chip-ok");
      const ageTxt = ext.age_sec !== null && ext.age_sec !== undefined ? ` • ${Math.round(ext.age_sec)}s trước` : "";
      stPill.textContent = `Đã kết nối (${masked})${ageTxt}`;
    } else if (status === "ERROR") {
      stPill.classList.add("fx-chip-bad");
      stPill.textContent = `Lỗi (${masked})`;
    } else {
      stPill.textContent = `${status} (${masked})`;
    }
  }

  const macroPill = $("gemini-macro-pill");
  if (macroPill) {
    if (configured && status === "OK") {
      const mr = ext.macro_risk || "LOW";
      macroPill.classList.remove("hidden");
      macroPill.className = "fx-chip " + (mr === "HIGH" ? "fx-chip-bad" : (mr === "MEDIUM" ? "fx-chip-counter" : "fx-chip-ok"));
      macroPill.textContent = `Rủi ro vĩ mô: ${mr}`;
    } else {
      macroPill.classList.add("hidden");
    }
  }

  const sentPill = $("gemini-sentiment-pill");
  if (sentPill) {
    if (configured && status === "OK") {
      const sv = ext.sentiment || "NEUTRAL";
      sentPill.classList.remove("hidden");
      sentPill.className = "fx-chip " + (sv === "BULLISH" ? "fx-chip-ok" : (sv === "BEARISH" ? "fx-chip-bad" : ""));
      sentPill.textContent = `Tin BTC: ${sv}`;
    } else {
      sentPill.classList.add("hidden");
    }
  }

  const keyInput = $("input-gemini-key");
  if (keyInput) {
    keyInput.placeholder = configured
      ? `Đã lưu key: ${masked} (dán key mới để thay)`
      : "Dán Gemini API Key (AIza...) để quét tin ngoài";
  }
  const selModel = $("select-gemini-model");
  if (selModel && !state.geminiModelFocused) {
    selModel.value = model;
  }
  const chkTa = $("chk-gemini-ta-llm");
  if (chkTa && document.activeElement !== chkTa) {
    chkTa.checked = Boolean(ext.use_for_trading_agents);
  }

  const sumEl = $("gemini-intel-summary");
  if (sumEl) {
    if (!configured) {
      sumEl.textContent = "Chưa nhập Gemini API Key — Hội đồng AI hiện chỉ phân tích dữ liệu Binance & Polymarket nội bộ.";
    } else if (status === "ERROR") {
      sumEl.textContent = `Lỗi gọi Gemini API: ${ext.error_detail || "Không rõ nguyên nhân"}`;
    } else if (status === "FETCHING") {
      sumEl.textContent = `Đang tìm kiếm tin BTC & lịch vĩ mô qua ${model}...`;
    } else if (ext.summary_vi) {
      sumEl.textContent = ext.summary_vi;
    } else {
      sumEl.textContent = "Đã lưu Gemini API Key. Nhấn 'Quét tin' để cập nhật bối cảnh BTC & lịch sự kiện Mỹ.";
    }
  }

  const hlEl = $("gemini-intel-headlines");
  if (hlEl) {
    const hls = Array.isArray(ext.headlines) ? ext.headlines : [];
    hlEl.replaceChildren();
    if (hls.length && status === "OK") {
      hls.forEach((line) => {
        const li = document.createElement("li");
        li.textContent = String(line || "");
        hlEl.appendChild(li);
      });
      hlEl.classList.remove("hidden");
    } else {
      hlEl.classList.add("hidden");
    }
  }

  const srcEl = $("gemini-intel-sources");
  if (srcEl) {
    const srcs = Array.isArray(ext.sources) ? ext.sources : [];
    srcEl.replaceChildren();
    const valid = srcs.filter((s) => typeof s?.uri === "string" && /^https?:\/\//i.test(s.uri));
    if (valid.length && status === "OK") {
      const lbl = document.createElement("span");
      lbl.className = "muted-xs";
      lbl.textContent = "Nguồn Google Search:";
      srcEl.appendChild(lbl);
      valid.forEach((s) => {
        const a = document.createElement("a");
        a.href = s.uri;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = s.title || s.uri;
        srcEl.appendChild(a);
      });
      srcEl.classList.remove("hidden");
    } else {
      srcEl.classList.add("hidden");
    }
  }
}
