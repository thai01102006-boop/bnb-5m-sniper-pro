import { state, $, escapeHtml, fmtUsd, fmtCent, fmtPayout, fmtTimeRange, primaryResultOf, isSameLocalDay, fmtTodayCell, fmtAccCell } from "./state.js";

// ---------------- Forward Summary & Result Strip Renderer ----------------
export function getCurrentPmaxForMode(mode) {
  if (state.payload) {
    let m = state.payload.mode_a_status || state.payload.mode_a;
    if (mode === "B") {
      m = state.payload.mode_b_status || state.payload.mode_b;
    } else if (mode === "C") {
      m = state.payload.mode_c_status || state.payload.mode_c;
    } else if (mode === "P5" || mode === "CT") {
      const prs = state.payload.post_round_signal || {};
      const pre = state.payload.pre_open_signal || {};
      const pm = prs.p_max ?? pre.p_max;
      if (pm !== null && pm !== undefined) return Number(pm);
    }
    if (m && m.max_share_price !== null && m.max_share_price !== undefined) {
      return Number(m.max_share_price);
    }
  }
  const live = state.forwardSummary?.live;
  if (live) {
    const v = mode === "B" ? live.pmax_b : (mode === "C" ? live.pmax_c : ((mode === "P5" || mode === "CT") ? live.pmax_post_round : live.pmax_a));
    if (v !== null && v !== undefined) return Number(v);
  }
  return null;
}

export function updateTradePmaxHint() {
  const modeSel = $("in-trade-mode");
  const priceIn = $("in-trade-price");
  const inputModeSel = $("in-trade-price-mode");
  const hint = $("trade-pmax-hint");
  const warn = $("trade-pmax-warn");
  if (!modeSel || !hint || !warn) return;

  const mode = modeSel.value;
  const inputMode = inputModeSel ? inputModeSel.value : (state.tradeInputMode || "payout");
  const pmax = getCurrentPmaxForMode(mode);
  const pmaxPayout = fmtPayout(pmax);
  hint.textContent = `Chuẩn ${mode}: P_max ${fmtCent(pmax)} (${pmaxPayout})`;

  const rawVal = Number(priceIn ? priceIn.value : NaN);
  let impliedProb = NaN;
  if (!Number.isNaN(rawVal) && rawVal > 0) {
    impliedProb = inputMode === "payout" ? (1.0 / (1.0 + rawVal)) : rawVal;
  }
  if (pmax !== null && !Number.isNaN(impliedProb) && impliedProb > pmax + 1e-9) {
    warn.classList.remove("hidden");
  } else {
    warn.classList.add("hidden");
  }
}

export function renderForwardSummary(data) {
  if (!data) return;
  state.forwardSummary = data;

  const live = data.live || {};
  const last = data.last_round || null;

  // Live capture chips: separate Raw Spot Position vs Active AI Smart-Lock Decision
  const scanChip = $("cap-scan");
  if (scanChip) {
    scanChip.className = "fx-chip";
    const zNum = live.z_dist !== undefined && live.z_dist !== null ? Number(live.z_dist) : null;
    const dUsd = live.strike_delta_usd !== undefined && live.strike_delta_usd !== null ? Number(live.strike_delta_usd) : null;
    const spotPosDir = live.price_scan_dir || (zNum !== null ? (zNum >= 0 ? "UP" : "DOWN") : live.scan_dir);
    if (spotPosDir === "UP" || spotPosDir === "DOWN") {
      scanChip.classList.add(spotPosDir === "UP" ? "fx-chip-up" : "fx-chip-down");
      if (dUsd !== null && zNum !== null) {
        const sign = dUsd >= 0 ? "+" : "";
        const zSign = zNum >= 0 ? "+" : "";
        scanChip.textContent = `Giá Spot: ${sign}$${dUsd.toFixed(2)} (${zSign}${zNum.toFixed(2)}σ)`;
      } else {
        scanChip.textContent = `Giá Spot: ${spotPosDir === "UP" ? "TRÊN Strike" : "DƯỚI Strike"}`;
      }
    } else {
      scanChip.textContent = "Giá Spot: --";
    }
  }

  const holdInfo = live.ai_hold_info || null;

  function renderCaptureChip(el, label, winKey, captured, dir, pUp, meta) {
    if (!el) return;
    if (!captured) {
      if (holdInfo && holdInfo.window_key === winKey) {
        el.className = "fx-chip fx-chip-hold";
        const pct = Math.round(Number(holdInfo.conf || 0.5) * 100);
        const rem = Math.max(0, Math.round(Number(holdInfo.rem_sec || 0)));
        el.textContent = `${label}: ⏳ AI lọc nhiễu (${pct}% • ${rem}s)`;
        return;
      }
      el.className = "fx-chip";
      el.textContent = `${label}: Chờ`;
      return;
    }
    if (meta && (meta.mode === "ABSTAIN_SKIP" || meta.mode === "OVERPRICED_SKIP")) {
      el.className = "fx-chip fx-chip-warn";
      el.textContent = meta.mode === "OVERPRICED_SKIP"
        ? `${label}: ⛔ Bỏ (Quá đắt)`
        : `${label}: ⏸ Bỏ qua (Nhiễu)`;
      return;
    }
    if (dir === "UP" || dir === "DOWN") {
      const dirTxt = dir === "UP" ? "TĂNG" : "GIẢM";
      const pDir = pUp !== null && pUp !== undefined
        ? (dir === "UP" ? Number(pUp) : 1 - Number(pUp))
        : null;
      const pctTxt = pDir !== null ? `${(pDir * 100).toFixed(0)}%` : "";
      if (meta && meta.counter_chart) {
        el.className = "fx-chip fx-chip-counter";
        el.textContent = `${label}: ⚡ AI Chốt ${dirTxt}${pctTxt ? ` (${pctTxt} • Ngược giá)` : ""}`;
        return;
      }
      if (meta && meta.low_conviction) {
        el.className = "fx-chip fx-chip-warn";
        el.textContent = `${label}: ⚠️ AI Chốt ${dirTxt}${pctTxt ? ` (${pctTxt} • Nhiễu)` : ""}`;
        return;
      }
      el.className = `fx-chip ${dir === "UP" ? "fx-chip-up" : "fx-chip-down"}`;
      el.textContent = `${label}: 🧠 AI Chốt ${dirTxt}${pctTxt ? ` (${pctTxt})` : ""}`;
      return;
    }
    el.className = "fx-chip fx-chip-ok";
    el.textContent = `${label}: Đã chốt`;
  }

  const activeEpoch = live.epoch || state.payload?.epoch;
  const curRound = activeEpoch ? (data.rounds || []).find((r) => Number(r.epoch) === Number(activeEpoch)) : null;

  const m240 = live.lock_mode_240 ?? live.lock_meta_240?.mode ?? curRound?.lock_mode_240 ?? null;
  const m180 = live.lock_mode_180 ?? live.lock_meta_180?.mode ?? curRound?.lock_mode_180 ?? null;
  const meta240Eff = live.lock_meta_240 || (m240 ? { mode: m240, skipped: m240 === "ABSTAIN_SKIP" || m240 === "OVERPRICED_SKIP" } : null);
  const meta180Eff = live.lock_meta_180 || (m180 ? { mode: m180, skipped: m180 === "ABSTAIN_SKIP" || m180 === "OVERPRICED_SKIP" } : null);

  renderCaptureChip(
    $("cap-240"),
    "@4p–3p30",
    "240",
    Boolean(live.captured_240 || curRound?.pred_dir_240 || meta240Eff?.skipped),
    live.pred_dir_240 ?? curRound?.pred_dir_240 ?? null,
    live.p_up_240 ?? curRound?.p_up_240 ?? null,
    meta240Eff
  );
  renderCaptureChip(
    $("cap-180"),
    "@3:00",
    "180",
    Boolean(live.captured_180 || curRound?.pred_dir_180 || meta180Eff?.skipped),
    live.pred_dir_180 ?? curRound?.pred_dir_180 ?? null,
    live.p_up_180 ?? curRound?.p_up_180 ?? null,
    meta180Eff
  );
  renderCaptureChip(
    $("cap-60"),
    "@1:00",
    "60",
    Boolean(live.captured_60 || curRound?.pred_dir_60),
    live.pred_dir_60 ?? curRound?.pred_dir_60 ?? null,
    live.p_up_60 ?? curRound?.p_up_60 ?? null,
    live.lock_meta_60 || null
  );

  // Auto-prefill quick form dir directly from AI's locked verdict (never raw spot noise)
  const aiPreferredDir = live.ai_locked_dir || live.alert_dir || live.ai_dir || live.scan_dir;
  if (activeEpoch && state.lastPrefillEpoch !== activeEpoch && (live.mode_a_triggered || live.mode_c_triggered || live.mode_b_triggered)) {
    state.lastPrefillEpoch = activeEpoch;
    if (!state.userEditedMode && $("in-trade-mode")) {
      $("in-trade-mode").value = live.mode_a_triggered ? "A" : (live.mode_c_triggered ? "C" : "B");
    }
    if (!state.userEditedDir && (live.alert_dir || aiPreferredDir) && $("in-trade-dir")) {
      $("in-trade-dir").value = live.alert_dir || aiPreferredDir;
    }
  } else if (!state.userEditedDir && aiPreferredDir && $("in-trade-price")?.value === "") {
    if ($("in-trade-dir")) $("in-trade-dir").value = aiPreferredDir;
  }

  // Update epoch dropdown labels
  const epSel = $("in-trade-epoch");
  if (epSel && epSel.options.length >= 2) {
    epSel.options[0].textContent = activeEpoch ? `Hiện tại (${fmtTimeRange(activeEpoch)})` : "Phiên hiện tại";
    const prevEp = last ? last.epoch : (activeEpoch ? activeEpoch - 300 : null);
    epSel.options[1].textContent = prevEp ? `Vừa xong (${fmtTimeRange(prevEp)})` : "Phiên vừa xong";
  }
  updateTradePmaxHint();

  // Active AI Smart-Lock Controller Bar (clear, non-contradictory explanation + active verdict)
  const aiBarEl = $("ai-insight-bar");
  const aiBadgeEl = $("ai-lock-badge");
  const aiHeadEl = $("ai-insight-headline");
  const aiTextEl = $("ai-insight-text");
  if (aiBarEl && aiBadgeEl && aiHeadEl && aiTextEl) {
    const lockStatus = live.ai_lock_status || "MONITORING";
    const lockedDir = live.ai_locked_dir || null;
    aiBarEl.className = "ai-insight-bar";
    aiBadgeEl.className = "ai-lock-badge";

    if (lockStatus === "HOLDING") {
      aiBarEl.classList.add("ai-state-holding");
      aiBadgeEl.classList.add("hold");
      aiBadgeEl.textContent = "⏳ AI ĐANG LỌC NHIỄU";
    } else if (lockStatus === "SKIPPED") {
      aiBarEl.classList.add("ai-state-holding");
      aiBadgeEl.classList.add("hold");
      aiBadgeEl.textContent = "⏸ BỎ QUA PHIÊN";
    } else if (live.counter_chart) {
      aiBarEl.classList.add("ai-state-counter");
      aiBadgeEl.classList.add("counter");
      aiBadgeEl.textContent = "⚡ AI BẺ NGƯỢC GIÁ SPOT";
    } else if (lockStatus === "LOCKED" && (lockedDir === "UP" || lockedDir === "DOWN")) {
      aiBarEl.classList.add(lockedDir === "UP" ? "ai-state-up" : "ai-state-down");
      aiBadgeEl.classList.add(lockedDir === "UP" ? "up" : "down");
      aiBadgeEl.textContent = `🔒 AI ĐÃ CHỐT ${lockedDir === "UP" ? "TĂNG" : "GIẢM"}`;
    } else {
      aiBadgeEl.textContent = "🧠 AI CANH CHỐT KQ";
    }

    aiHeadEl.textContent = live.ai_status_headline_vi || "AI Bayes-ML v4 đang canh cửa sổ chốt tiếp theo.";
    aiTextEl.textContent = live.ai_status_detail_vi || "Đang đo đa nguồn Spot + Futures + Index.";

    const aiIntBadge = $("ai-intervention-badge");
    if (aiIntBadge) {
      const activeMeta = live.lock_meta_60 || live.lock_meta_180 || live.lock_meta_240 || null;
      const modeLabel = lockStatus === "HOLDING"
        ? (live.ai_hold_info?.mode || "HOLDING")
        : (activeMeta?.mode || live.ta_intervention_action || "NEUTRAL");
      aiIntBadge.textContent = modeLabel;
      aiIntBadge.className = "ai-intervention-badge";
      if (modeLabel === "AI_CONFIRMED" || modeLabel === "CONFIRM") {
        aiIntBadge.classList.add("confirm");
      } else if (modeLabel === "AI_VETO_CHOP" || modeLabel === "HOLDING" || modeLabel === "DELAY_VETO") {
        aiIntBadge.classList.add("veto");
      } else if (modeLabel === "AI_COUNTER_TREND" || modeLabel === "COUNTER_TREND") {
        aiIntBadge.classList.add("counter");
      }
    }

    const taChip = $("ai-ta-rating-chip");
    if (taChip) {
      const taRating = live.ta_rating || state.payload?.trading_agents?.rating || null;
      const taAct = live.ta_trader_action || state.payload?.trading_agents?.trader_action || null;
      taChip.textContent = taRating ? `TA: ${taRating}${taAct ? ` / ${taAct}` : ""}` : "TA: --";
      taChip.className = "ai-ta-rating-chip";
      if (taRating === "Buy" || taRating === "Overweight") {
        taChip.classList.add("buy");
      } else if (taRating === "Sell" || taRating === "Underweight") {
        taChip.classList.add("sell");
      }
    }

    const aiReasonEl = $("ai-insight-reason");
    if (aiReasonEl) {
      const reasonTxt = live.ai_intervention_reason_vi || state.payload?.trading_agents?.explanation_vi || "";
      aiReasonEl.textContent = reasonTxt;
      aiReasonEl.classList.toggle("hidden", !reasonTxt);
    }
  }

  // Last settled round card (strictly graded on locked primary checkpoint — NO @1:00 greenwashing!)
  const badge = $("last-round-badge");
  if (last && badge) {
    if (state.lastSettledEpoch !== null && state.lastSettledEpoch !== last.epoch) {
      state.flashUntilMs = Date.now() + 4500;
    }
    state.lastSettledEpoch = last.epoch;

    const outLabel = last.outcome === "UP" ? "🟢 TĂNG" : "🔴 GIẢM";
    const sigPart = last.had_signal
      ? ` • ★ Kèo ${escapeHtml(last.signal_mode)} (${last.signal_dir === "UP" ? "TĂNG" : "GIẢM"}): ${
          last.signal_correct === 1 ? "✅ ĐÚNG" : "❌ SAI"
        }`
      : "";
    $("last-round-time").textContent = `Phiên ${fmtTimeRange(last.epoch)} • ${outLabel}${sigPart}`;
    const strikeRef = last.strike_240 ?? last.strike_180 ?? last.strike_60;
    $("last-round-prices").textContent = `Strike: ${fmtUsd(strikeRef)} → Final: ${fmtUsd(last.final_price)}`;
    $("last-round-preds").textContent = `@4p–3p30: ${fmtDirProb(last.pred_dir_240, last.p_up_240, last.correct_240)} • @3:00: ${fmtDirProb(last.pred_dir_180, last.p_up_180, last.correct_180)} • @1:00: ${fmtDirProb(last.pred_dir_60, last.p_up_60, last.correct_60)}`;

    const prim = primaryResultOf(last);
    badge.className = "last-round-badge";
    if (prim.correct === 1) {
      badge.classList.add("win");
      badge.textContent = prim.sourceLabel ? `✅ ĐÚNG (${prim.sourceLabel})` : "✅ ĐÚNG";
    } else if (prim.correct === 0) {
      badge.classList.add("loss");
      badge.textContent = prim.sourceLabel ? `❌ SAI (${prim.sourceLabel})` : "❌ SAI";
    } else if (prim.skipped) {
      badge.textContent = last.primary_quality_tag === "OVERPRICED_SKIP" ? "⛔ BỎ (QUÁ ĐẮT)" : "⏸ BỎ (NHIỄU)";
    } else {
      badge.textContent = "— KHÔNG CHỐT";
    }
    if (Date.now() < state.flashUntilMs) {
      badge.classList.add("fx-flash");
    }
  }

  // 12-round strip (strictly graded on locked primary checkpoint — NEVER overridden by @1:00!)
  const allSettled = (data.rounds || []).filter((r) => r.outcome === "UP" || r.outcome === "DOWN");
  const settledRounds = allSettled.slice(0, 12);
  const stripEl = $("strip-12");
  if (stripEl) {
    if (!settledRounds.length) {
      stripEl.innerHTML = '<span class="muted-xs">Chưa có phiên 5p nào kết thúc.</span>';
    } else {
      stripEl.innerHTML = settledRounds.map((r) => {
        const prim = primaryResultOf(r);
        if (prim.skipped || r.primary_quality_tag === "DEADLINE_SKIP") {
          const isExp = r.primary_quality_tag === "OVERPRICED_SKIP";
          const icon = isExp ? "⛔" : "⏸";
          const skipLbl = isExp ? "BỎ (Quá đắt)" : (r.primary_quality_tag === "DEADLINE_SKIP" ? "Ép Deadline (cũ)" : "BỎ (Nhiễu)");
          const tip = `${fmtTimeRange(r.epoch)} | ${skipLbl} | @4p30: ${r.pred_dir_240 || "BỎ"} • @3p: ${r.pred_dir_180 || "BỎ"} -> KQ: ${r.outcome}`;
          return `<span class="round-dot skip" title="${escapeHtml(tip)}">${escapeHtml(fmtTimeRange(r.epoch).slice(0, 5))} ${icon}</span>`;
        }
        const mark = prim.correct === 1 ? "✅" : (prim.correct === 0 ? "❌" : "—");
        const cls = prim.correct === 1 ? "win" : (prim.correct === 0 ? "loss" : "");
        const star = r.had_signal ? "★" : "";
        const qTag = r.primary_quality_tag === "CHOP_SKIP"
          ? " (~<66%)"
          : (r.primary_quality_tag === "LATE_RESTART_60" ? " (@1p)" : "");
        const tip = `${fmtTimeRange(r.epoch)} | Chốt ${prim.sourceLabel || "--"}: ${prim.dir || "--"}${qTag ? ` [${r.primary_quality_tag}]` : ""} | @4p30: ${r.pred_dir_240 || "-"} • @3p: ${r.pred_dir_180 || "-"} • @1p: ${r.pred_dir_60 || "-"} -> KQ: ${r.outcome}`;
        return `<span class="round-dot ${cls}" title="${escapeHtml(tip)}">${escapeHtml(fmtTimeRange(r.epoch).slice(0, 5))} ${mark}${escapeHtml(qTag)}${star}</span>`;
      }).join("");
    }
  }

  // Full-day & All-saved expandable drawer
  const nowDate = new Date();
  const todayRounds = allSettled.filter((r) => isSameLocalDay(r.epoch, nowDate));
  const drawerBtn = $("btn-toggle-today-rounds");
  if (drawerBtn) {
    drawerBtn.setAttribute("aria-expanded", String(state.todayDrawerOpen));
    drawerBtn.textContent = state.todayDrawerOpen
      ? `Thu gọn hôm nay (${todayRounds.length} phiên) ▴`
      : `Xem tất cả hôm nay (${todayRounds.length} phiên) ▾`;
  }
  const drawerEl = $("today-rounds-drawer");
  if (drawerEl) {
    drawerEl.classList.toggle("hidden", !state.todayDrawerOpen);
    $("btn-scope-today")?.classList.toggle("active", state.roundsDrawerScope === "today");
    $("btn-scope-all")?.classList.toggle("active", state.roundsDrawerScope === "all");

    const viewRows = state.roundsDrawerScope === "all" ? allSettled : todayRounds;
    const graded = viewRows.filter((r) => {
      const p = primaryResultOf(r);
      return p.correct === 0 || p.correct === 1;
    });
    const wins = graded.filter((r) => primaryResultOf(r).correct === 1).length;
    const wr = graded.length ? ((wins / graded.length) * 100).toFixed(1) : "0.0";
    const sumEl = $("today-rounds-summary");
    if (sumEl) {
      const scopeLbl = state.roundsDrawerScope === "all" ? "Tất cả đã lưu" : "Trong ngày hôm nay";
      sumEl.textContent = `${scopeLbl}: Đúng sớm ${wins}/${graded.length} (${wr}%)`;
    }

    const tb = $("today-rounds-tbody");
    if (tb) {
      if (!viewRows.length) {
        tb.innerHTML = '<tr><td colspan="6" class="empty-row">Chưa có phiên nào đã chốt trong phạm vi này.</td></tr>';
      } else {
        tb.innerHTML = viewRows.map((r) => {
          const prim = primaryResultOf(r);
          const kqBadge = r.outcome === "UP" ? '<span class="pnl-pos">🟢 TĂNG</span>' : '<span class="pnl-neg">🔴 GIẢM</span>';
          const qSuffix = r.primary_quality_tag === "CHOP_SKIP"
            ? " • CHOP <66%"
            : (r.primary_quality_tag === "LATE_RESTART_60"
              ? " • BẬT LẠI @1p"
              : (r.primary_quality_tag === "DEADLINE_SKIP" ? " • ÉP DEADLINE (cũ)" : ""));
          const primTxt = prim.skipped
            ? `<span class="fx-chip fx-chip-warn">${r.primary_quality_tag === "OVERPRICED_SKIP" ? "⛔ BỎ (Quá đắt)" : "⏸ BỎ (Nhiễu)"}</span>`
            : (prim.correct === 1
              ? `<span class="fx-chip fx-chip-ok">✅ ĐÚNG (${escapeHtml(prim.sourceLabel)}${escapeHtml(qSuffix)})</span>`
              : (prim.correct === 0
                ? `<span class="fx-chip fx-chip-bad">❌ SAI (${escapeHtml(prim.sourceLabel)}${escapeHtml(qSuffix)})</span>`
                : '<span class="muted-xs">—</span>'));
          const flipCls = r.late_flip ? "row-flip" : "";
          const stPx = r.strike_240 ?? r.strike_180 ?? r.strike_60;
          const pxTip = `Strike ${fmtUsd(stPx)} -> Final ${fmtUsd(r.final_price)}`;
          return `
            <tr class="${flipCls}" title="${escapeHtml(pxTip)}">
              <td>${escapeHtml(fmtTimeRange(r.epoch))}</td>
              <td>${kqBadge}</td>
              <td>${fmtTodayCell(r.pred_dir_240, r.p_up_240, r.correct_240)}</td>
              <td>${fmtTodayCell(r.pred_dir_180, r.p_up_180, r.correct_180)}</td>
              <td>${fmtTodayCell(r.pred_dir_60, r.p_up_60, r.correct_60)}</td>
              <td>${primTxt}</td>
            </tr>
          `;
        }).join("");
      }
    }
  }

  // Accuracy + Wilson 95% CI tiles (anchor 12-round stat cleanly to honest primary!)
  const a240 = fmtAccCell(data.accuracy_240?.all);
  const aPrim12 = fmtAccCell(data.accuracy_primary?.last_12);
  const aQual = data.accuracy_qualified?.all;
  const qualPart = aQual && Number(aQual.n || 0) > 0
    ? ` • Chốt chuẩn (≥66%/≥72%): ${aQual.correct}/${aQual.n} (${(Number(aQual.acc || 0) * 100).toFixed(1)}%)`
    : "";
  $("acc-240-main").textContent = a240.main;
  $("acc-240-ci").textContent = `${a240.ci}${qualPart} • 12 gần: ${aPrim12.main}`;

  const a60 = fmtAccCell(data.accuracy_60?.all);
  $("acc-60-main").textContent = a60.main;
  $("acc-60-ci").textContent = `${a60.ci} (tham khảo muộn)`;

  const a180 = fmtAccCell(data.accuracy_180?.all);
  $("acc-180-main").textContent = a180.main;
  $("acc-180-ci").textContent = a180.ci;

  const aSig = fmtAccCell(data.accuracy_on_signal_rounds?.all);
  $("acc-sig-main").textContent = aSig.main;
  $("acc-sig-ci").textContent = aSig.ci;

  // Stop-criteria cards
  const ts = data.trade_stats || {};
  [
    { key: "mode_c", badgeId: "stop-c-badge", detailId: "stop-c-detail" },
    { key: "mode_a", badgeId: "stop-a-badge", detailId: "stop-a-detail" },
    { key: "mode_b", badgeId: "stop-b-badge", detailId: "stop-b-detail" },
  ].forEach((cfg) => {
    const m = ts[cfg.key] || {};
    const b = $(cfg.badgeId);
    const d = $(cfg.detailId);
    if (!b || !d) return;
    const isStop = m.status && m.status !== "CONTINUE";
    b.className = "fx-chip " + (isStop ? "fx-chip-bad" : "fx-chip-ok");
    b.textContent = isStop
      ? m.status.replace(/_/g, " ")
      : `TIẾP TỤC (cần ${m.needed_more ?? m.min_n ?? 0} lệnh)`;
    const pnlStr = `${Number(m.pnl || 0) >= 0 ? "+" : ""}$${Number(m.pnl || 0).toFixed(2)}`;
    const ciStr = m.n ? `${(m.ci_lo * 100).toFixed(0)}–${(m.ci_hi * 100).toFixed(0)}%` : "--";
    d.textContent = `${m.n || 0} lệnh (${m.wins || 0}W) • WR ${((m.wr || 0) * 100).toFixed(1)}% (CI ${ciStr}) • PnL ${pnlStr}`;
  });

  // Discipline stats bar (<= P_max vs above_pmax = 1)
  const discEl = $("discipline-summary-bar");
  if (discEl) {
    const ds = data.discipline_summary || {};
    const comp = ds.compliant || {};
    const viol = ds.violated_above_pmax || {};
    const cPnl = Number(comp.pnl || 0);
    const vPnl = Number(viol.pnl || 0);
    const cWr = ((comp.wr || 0) * 100).toFixed(1);
    const vWr = ((viol.wr || 0) * 100).toFixed(1);
    discEl.innerHTML = `<span class="disc-ok">✅ Đúng kỷ luật (≤ P_max): <b>${comp.n || 0}</b> lệnh • WR ${cWr}% • PnL <b class="${cPnl >= 0 ? "pnl-pos" : "pnl-neg"}">${cPnl >= 0 ? "+" : ""}$${cPnl.toFixed(2)}</b></span>`
      + `<span class="disc-sep"> | </span>`
      + `<span class="disc-bad">⛔ Vi phạm (> P_max): <b>${viol.n || 0}</b> lệnh • WR ${vWr}% • PnL <b class="${vPnl >= 0 ? "pnl-pos" : "pnl-neg"}">${vPnl >= 0 ? "+" : ""}$${vPnl.toFixed(2)}</b></span>`;
  }

  // Trades table
  const trades = data.trades || [];
  const tbody = $("trades-tbody");
  if (tbody) {
    if (!trades.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-row">Chưa có lệnh forward-test nào được ghi nhận.</td></tr>';
    } else {
      tbody.innerHTML = trades.map((t) => {
        const dirTxt = t.direction === "UP" ? "🟢 TĂNG" : "🔴 GIẢM";
        const entryProb = t.entry_implied_prob ?? t.binance_entry_price;
        const pmaxTxt = t.app_pmax !== null && t.app_pmax !== undefined ? `${fmtCent(t.app_pmax)} (${fmtPayout(t.app_pmax)})` : "--";
        const entryPayoutTxt = t.payout_ratio !== null && t.payout_ratio !== undefined
          ? `1 ăn ${Number(t.payout_ratio).toFixed(2)}`
          : fmtPayout(entryProb);
        const aboveCls = t.above_pmax ? "above-pmax" : "";
        const outTxt = t.outcome || "ĐANG CHỜ";
        const outCls = outTxt === "WIN" ? "fx-chip-ok" : (outTxt === "LOSS" ? "fx-chip-bad" : "");
        const pnlVal = t.pnl_usdt !== null && t.pnl_usdt !== undefined ? Number(t.pnl_usdt) : null;
        const pnlTxt = pnlVal !== null ? `${pnlVal >= 0 ? "+" : ""}$${pnlVal.toFixed(2)}` : "--";
        const pnlCls = pnlVal === null ? "" : (pnlVal >= 0 ? "pnl-pos" : "pnl-neg");
        const noteTitle = t.note ? ` title="${escapeHtml(t.note)}"` : "";
        return `
          <tr${noteTitle}>
            <td>${escapeHtml(fmtTimeRange(t.epoch))}</td>
            <td>Mode ${escapeHtml(t.mode)} • ${dirTxt}</td>
            <td class="${aboveCls}">${fmtCent(entryProb)} (${escapeHtml(entryPayoutTxt)}) / ${escapeHtml(pmaxTxt)}</td>
            <td>$${Number(t.stake_usdt).toFixed(2)}</td>
            <td><span class="fx-chip ${outCls}">${escapeHtml(outTxt)}</span></td>
            <td class="${pnlCls}">${escapeHtml(pnlTxt)}</td>
            <td><button type="button" class="btn-del" data-del-id="${Number(t.id)}" aria-label="Xóa lệnh">✕</button></td>
          </tr>
        `;
      }).join("");
    }
  }
}
