from __future__ import annotations

from datetime import datetime, timezone
import math
import time
from typing import Any, Iterable, Literal, Optional

from app.config import RiskConfig
from app.feeds.polymarket_feed import compute_taker_fee
from app.models import RiskState, SignalDecision, SizedOrder


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, k / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _summarize_subset(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    valid = [r for r in rows if r.get(key) is not None]
    n = len(valid)
    correct = sum(1 for r in valid if int(r[key]) == 1)
    acc = round(correct / n, 4) if n > 0 else 0.0
    lo, hi = wilson_ci(correct, n)
    return {"n": n, "correct": correct, "acc": acc, "ci_lo": lo, "ci_hi": hi}


def accuracy_summary(rows: Iterable[dict[str, Any]], key: str) -> dict[str, Any]:
    """Summarize accuracy across all, last 50, and last 12 settled items (newest first)."""
    row_list = [r for r in rows if r.get(key) is not None]
    return {
        "all": _summarize_subset(row_list, key),
        "last_50": _summarize_subset(row_list[:50], key),
        "last_12": _summarize_subset(row_list[:12], key),
    }


def bucket_accuracy(
    rows: Iterable[dict[str, Any]],
    p_key: str,
    correct_key: str,
) -> list[dict[str, Any]]:
    """Group settled predictions into confidence buckets (50-60..90-100%)."""
    ranges = [
        ("50-60%", 0.50, 0.60),
        ("60-70%", 0.60, 0.70),
        ("70-80%", 0.70, 0.80),
        ("80-90%", 0.80, 0.90),
        ("90-100%", 0.90, 1.01),
    ]
    row_list = [r for r in rows if r.get(p_key) is not None and r.get(correct_key) is not None]
    out: list[dict[str, Any]] = []
    for label, lo_b, hi_b in ranges:
        bucket_rows = []
        for r in row_list:
            p = float(r[p_key])
            conf = max(p, 1.0 - p)
            if lo_b <= conf < hi_b:
                bucket_rows.append(r)
        n = len(bucket_rows)
        correct = sum(1 for r in bucket_rows if int(r[correct_key]) == 1)
        acc = round(correct / n, 4) if n > 0 else 0.0
        ci_lo, ci_hi = wilson_ci(correct, n)
        out.append(
            {
                "bucket": label,
                "n": n,
                "correct": correct,
                "acc": acc,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
            }
        )
    return out


def trade_pnl(
    stake: float,
    entry_price: float,
    outcome: str,
    fee_rate: float = 0.05,
    slippage: float = 0.0,
) -> float:
    """Compute post-fee binary share PnL in USDT for WIN or LOSS."""
    if outcome == "WIN":
        if entry_price <= 0:
            return 0.0
        fee = compute_taker_fee(entry_price, fee_rate)
        eff = min(0.9999, float(entry_price) + fee + float(slippage))
        shares = float(stake) / eff
        return round(shares - float(stake), 4)
    if outcome == "LOSS":
        return round(-float(stake), 4)
    return 0.0


def _realized_breakeven_wr(
    settled: list[dict[str, Any]],
    fallback_wr: float,
    fee_rate: float = 0.05,
) -> float:
    """Compute stake-weighted break-even WR accounting for Polymarket taker fee."""
    total_stake = 0.0
    total_win_payout = 0.0
    for t in settled:
        ep = t.get("binance_entry_price")
        if ep is None:
            continue
        p = float(ep)
        if not (0.0 < p < 1.0):
            continue
        stake = float(t.get("stake_usdt") or 1.0)
        if stake <= 0.0:
            stake = 1.0
        eff = min(0.9999, p + compute_taker_fee(p, fee_rate))
        total_stake += stake
        total_win_payout += stake / eff
    if total_stake <= 0.0 or total_win_payout <= 0.0:
        return fallback_wr
    return round(min(0.99, max(0.01, total_stake / total_win_payout)), 4)


def _eval_mode_stop(
    trades: list[dict[str, Any]],
    mode: str,
    min_n: int,
    fallback_min_wr: float,
    require_non_negative_pnl: bool,
    fee_rate: float = 0.05,
) -> dict[str, Any]:
    settled = [t for t in trades if t.get("mode") == mode and t.get("outcome") in ("WIN", "LOSS")]
    n = len(settled)
    wins = sum(1 for t in settled if t["outcome"] == "WIN")
    wr = round(wins / n, 4) if n > 0 else 0.0
    ci = wilson_ci(wins, n)
    pnl = round(sum(float(t.get("pnl_usdt") or 0.0) for t in settled), 4)
    needed_more = max(0, min_n - n)
    be_wr = _realized_breakeven_wr(settled, fallback_min_wr, fee_rate=fee_rate)
    wilson_below_be = bool(n >= min_n and ci[1] < be_wr)

    stop = False
    reason = f"Cần thêm {needed_more} lệnh để đủ {min_n} mẫu" if needed_more > 0 else "Đạt ngưỡng tiếp tục"
    if n >= min_n:
        if wilson_below_be:
            stop = True
            reason = (
                f"Wilson CI [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%] dưới hòa vốn "
                f"{be_wr*100:.1f}% sau {n} lệnh"
            )
        elif require_non_negative_pnl and pnl < 0.0:
            stop = True
            reason = f"PnL âm (${pnl:.2f}) sau {n} lệnh"

    status = f"STOP_MODE_{mode}" if stop else "CONTINUE"
    return {
        "mode": mode,
        "n": n,
        "wins": wins,
        "wr": wr,
        "ci_lo": ci[0],
        "ci_hi": ci[1],
        "pnl": pnl,
        "status": status,
        "needed_more": needed_more,
        "min_n": min_n,
        "min_wr": be_wr,
        "break_even_wr": be_wr,
        "wilson_below_be": wilson_below_be,
        "reason": reason,
    }


def stop_criteria(trades: Iterable[dict[str, Any]], fee_rate: float = 0.05) -> dict[str, Any]:
    """Evaluate realized-cost-aware forward-test stop rules for Mode A, Mode B, and Mode C."""
    trade_list = list(trades)
    mode_a = _eval_mode_stop(
        trade_list, "A", min_n=30, fallback_min_wr=0.80, require_non_negative_pnl=True, fee_rate=fee_rate
    )
    mode_b = _eval_mode_stop(
        trade_list, "B", min_n=50, fallback_min_wr=0.20, require_non_negative_pnl=True, fee_rate=fee_rate
    )
    mode_c = _eval_mode_stop(
        trade_list, "C", min_n=30, fallback_min_wr=0.74, require_non_negative_pnl=True, fee_rate=fee_rate
    )
    stopped = []
    for item in (mode_a, mode_b, mode_c):
        if item["status"] != "CONTINUE":
            stopped.append(item["status"])
    verdict = ", ".join(stopped) if stopped else "CONTINUE"
    return {"mode_a": mode_a, "mode_b": mode_b, "mode_c": mode_c, "verdict": verdict}


_MEAN_REV_MODES = frozenset({
    "MODE_B_REVERSAL",
    "B",
    "POST_ROUND",
    "INTRA_CT",
    "P5",
    "CT",
    "B3_VWAP240_Z2.0_S2.0_REV",
    "INTRA_B3_VWAP_WICK_tau180",
})


class RiskManager:
    """Fractional Kelly position sizing + HWM/UTC drawdown, per-mode cooldown & MacroRegimeGuard."""

    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config = config or RiskConfig()
        init_br = self.config.initial_bankroll_usdt
        self.state = RiskState(
            bankroll_usdt=init_br,
            daily_start_bankroll_usdt=init_br,
            peak_bankroll_usdt=init_br,
            peak_drawdown_pct=0.0,
        )

    @staticmethod
    def _utc_date_from_ms(ts_ms: int) -> str:
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

    def _sync_utc_day(self, ts_ms: int) -> None:
        utc_date = self._utc_date_from_ms(ts_ms)
        if not self.state.last_reset_utc_date:
            self.state = self.state.model_copy(update={"last_reset_utc_date": utc_date})
            return
        if utc_date != self.state.last_reset_utc_date:
            updates: dict[str, object] = {
                "daily_start_bankroll_usdt": self.state.bankroll_usdt,
                "daily_pnl_usdt": 0.0,
                "daily_drawdown_pct": 0.0,
                "last_reset_utc_date": utc_date,
            }
            if (
                self.state.kill_switch_active
                and self.state.kill_switch_reason
                and self.state.kill_switch_reason.startswith("Daily drawdown")
                and self.state.peak_drawdown_pct < self.config.max_peak_drawdown_pct
            ):
                updates.update(
                    {
                        "kill_switch_active": False,
                        "kill_switch_reason": None,
                        "cooldown_until_ms": None,
                    }
                )
            self.state = self.state.model_copy(update=updates)

    def set_bankroll(self, bankroll_usdt: float) -> RiskState:
        if bankroll_usdt <= 0:
            raise ValueError("Bankroll must be positive")
        br = round(bankroll_usdt, 2)
        self.state = self.state.model_copy(
            update={
                "bankroll_usdt": br,
                "daily_start_bankroll_usdt": br,
                "peak_bankroll_usdt": br,
                "daily_pnl_usdt": 0.0,
                "daily_drawdown_pct": 0.0,
                "peak_drawdown_pct": 0.0,
            }
        )
        return self.state

    def reset_kill_switch(self) -> RiskState:
        br = self.state.bankroll_usdt
        self.state = self.state.model_copy(
            update={
                "consecutive_losses": 0,
                "kill_switch_active": False,
                "kill_switch_reason": None,
                "cooldown_until_ms": None,
                "manual_override_active": True,
                "daily_start_bankroll_usdt": br,
                "daily_pnl_usdt": 0.0,
                "daily_drawdown_pct": 0.0,
                "peak_bankroll_usdt": br,
                "peak_drawdown_pct": 0.0,
                "half_size_recovery": False,
                "mode_consecutive_losses": {},
                "mode_cooldown_until_ms": {},
                "mode_kill_reasons": {},
            }
        )
        return self.state

    def _sync_round_counter(self, epoch: int) -> None:
        if self.state.last_signal_epoch != epoch:
            self.state = self.state.model_copy(
                update={
                    "signals_this_round": 0,
                    "last_signal_epoch": epoch,
                }
            )

    def record_signal_emitted(self, epoch: int) -> None:
        self._sync_round_counter(epoch)
        self.state = self.state.model_copy(
            update={
                "signals_this_round": self.state.signals_this_round + 1,
                "last_signal_epoch": epoch,
            }
        )

    def record_trade_result(
        self,
        outcome: Literal["WIN", "LOSS"],
        pnl_usdt: float,
        now_ms: Optional[int] = None,
        sigma_1m_bps: Optional[float] = None,
        vol_ratio: Optional[float] = None,
        mode: str = "GLOBAL",
    ) -> RiskState:
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        self._sync_utc_day(ts_ms)

        new_bankroll = max(1.0, self.state.bankroll_usdt + pnl_usdt)
        new_peak = max(self.state.peak_bankroll_usdt, new_bankroll)
        peak_dd_pct = max(
            0.0,
            ((new_peak - new_bankroll) / max(new_peak, 1.0)) * 100.0,
        )
        new_daily_pnl = self.state.daily_pnl_usdt + pnl_usdt
        dd_pct = max(
            0.0,
            (-new_daily_pnl / max(self.state.daily_start_bankroll_usdt, 1.0)) * 100.0,
        )
        consec = 0 if outcome == "WIN" else (self.state.consecutive_losses + 1)
        half_rec = False if outcome == "WIN" else self.state.half_size_recovery

        mode_key = str(mode or "GLOBAL")
        mode_consec_map = dict(self.state.mode_consecutive_losses or {})
        mode_cd_map = dict(self.state.mode_cooldown_until_ms or {})
        mode_reason_map = dict(self.state.mode_kill_reasons or {})

        m_consec = 0 if outcome == "WIN" else (int(mode_consec_map.get(mode_key, 0)) + 1)
        mode_consec_map[mode_key] = m_consec
        if outcome == "WIN":
            mode_cd_map.pop(mode_key, None)
            mode_reason_map.pop(mode_key, None)

        is_chop_or_cascade = (
            (sigma_1m_bps is not None and sigma_1m_bps < 5.0)
            or (vol_ratio is not None and vol_ratio >= 1.30)
        )
        base_limit = (
            self.config.chop_max_consecutive_losses
            if is_chop_or_cascade
            else self.config.max_consecutive_losses
        )

        kill_active = self.state.kill_switch_active
        kill_reason = self.state.kill_switch_reason
        cooldown_until = self.state.cooldown_until_ms

        if peak_dd_pct >= self.config.max_peak_drawdown_pct:
            kill_active = True
            kill_reason = (
                f"Peak drawdown {peak_dd_pct:.1f}% >= {self.config.max_peak_drawdown_pct:.1f}%"
            )
            cooldown_until = ts_ms + self.config.cooldown_seconds_after_kill * 1000
        elif dd_pct >= self.config.max_daily_drawdown_pct:
            kill_active = True
            kill_reason = (
                f"Daily drawdown {dd_pct:.1f}% >= {self.config.max_daily_drawdown_pct:.1f}%"
            )
            cooldown_until = ts_ms + self.config.cooldown_seconds_after_kill * 1000
        elif mode_key != "GLOBAL" and getattr(self.config, "per_mode_kill_switch", True):
            mode_limit = (
                max(base_limit, int(getattr(self.config, "mean_rev_max_consecutive_losses", 8)))
                if mode_key in _MEAN_REV_MODES
                else max(base_limit, 4)
            )
            if m_consec >= mode_limit:
                mode_cd_map[mode_key] = ts_ms + self.config.cooldown_seconds_after_kill * 1000
                mode_reason_map[mode_key] = f"Mode {mode_key} streak {m_consec}/{mode_limit}"
        elif consec >= base_limit:
            kill_active = True
            kill_reason = f"Consecutive losses reached {consec}/{base_limit}"
            cooldown_until = ts_ms + self.config.cooldown_seconds_after_kill * 1000
            half_rec = True

        self.state = self.state.model_copy(
            update={
                "bankroll_usdt": round(new_bankroll, 2),
                "peak_bankroll_usdt": round(new_peak, 2),
                "daily_pnl_usdt": round(new_daily_pnl, 2),
                "daily_drawdown_pct": round(dd_pct, 2),
                "peak_drawdown_pct": round(peak_dd_pct, 2),
                "consecutive_losses": consec,
                "kill_switch_active": kill_active,
                "kill_switch_reason": kill_reason,
                "cooldown_until_ms": cooldown_until,
                "manual_override_active": False,
                "half_size_recovery": half_rec,
                "mode_consecutive_losses": mode_consec_map,
                "mode_cooldown_until_ms": mode_cd_map,
                "mode_kill_reasons": mode_reason_map,
            }
        )
        return self.state

    def size_trade(
        self,
        decision: SignalDecision,
        bankroll_usdt: Optional[float] = None,
        feed_age_ms: int = 0,
        now_ms: Optional[int] = None,
        sigma_1m_bps: Optional[float] = None,
        vol_ratio: Optional[float] = None,
        macro_size_multiplier: float = 1.0,
    ) -> SizedOrder:
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        self._sync_utc_day(ts_ms)
        bankroll = bankroll_usdt if bankroll_usdt is not None else self.state.bankroll_usdt

        if macro_size_multiplier <= 0.0:
            return SizedOrder(
                approved=False,
                stake_usdt=0.0,
                shares=0.0,
                kelly_full=0.0,
                kelly_applied=0.0,
                potential_payout_usdt=0.0,
                potential_profit_usdt=0.0,
                block_reason="Macro shock guard PAUSE",
                block_reason_vi="TẠM NGƯNG — Cảnh báo tin sốc vĩ mô (MacroRegimeGuard)",
            )

        if decision.action == "WAIT" or decision.mode == "NONE":
            return SizedOrder(
                approved=False,
                stake_usdt=0.0,
                shares=0.0,
                kelly_full=0.0,
                kelly_applied=0.0,
                potential_payout_usdt=0.0,
                potential_profit_usdt=0.0,
                block_reason="No active signal (WAIT)",
                block_reason_vi="Chưa có tín hiệu vào lệnh (WAIT)",
            )

        if feed_age_ms > self.config.feed_staleness_ms:
            return SizedOrder(
                approved=False,
                stake_usdt=0.0,
                shares=0.0,
                kelly_full=0.0,
                kelly_applied=0.0,
                potential_payout_usdt=0.0,
                potential_profit_usdt=0.0,
                block_reason=f"Feed stale ({feed_age_ms}ms > {self.config.feed_staleness_ms}ms)",
                block_reason_vi=f"Dữ liệu bị trễ ({feed_age_ms}ms > {self.config.feed_staleness_ms}ms)",
            )

        # Check cooldown expiry (preserve consecutive_losses until WIN; enter half_size_recovery)
        if (
            self.state.kill_switch_active
            and self.state.cooldown_until_ms is not None
            and ts_ms >= self.state.cooldown_until_ms
            and self.state.daily_drawdown_pct < self.config.max_daily_drawdown_pct
            and self.state.peak_drawdown_pct < self.config.max_peak_drawdown_pct
        ):
            self.state = self.state.model_copy(
                update={
                    "kill_switch_active": False,
                    "kill_switch_reason": None,
                    "cooldown_until_ms": None,
                    "half_size_recovery": True,
                }
            )

        if self.state.kill_switch_active:
            return SizedOrder(
                approved=False,
                stake_usdt=0.0,
                shares=0.0,
                kelly_full=0.0,
                kelly_applied=0.0,
                potential_payout_usdt=0.0,
                potential_profit_usdt=0.0,
                block_reason=self.state.kill_switch_reason or "Kill-switch active",
                block_reason_vi=f"Đang tạm khóa bảo vệ vốn: {self.state.kill_switch_reason}",
            )

        # Per-mode independent cooldown check (never blocks unrelated modes)
        mode_key = str(decision.mode)
        mode_cd = (self.state.mode_cooldown_until_ms or {}).get(mode_key)
        if mode_cd is not None:
            if ts_ms < int(mode_cd):
                m_reason = (self.state.mode_kill_reasons or {}).get(mode_key) or f"Mode {mode_key} cooldown"
                return SizedOrder(
                    approved=False,
                    stake_usdt=0.0,
                    shares=0.0,
                    kelly_full=0.0,
                    kelly_applied=0.0,
                    potential_payout_usdt=0.0,
                    potential_profit_usdt=0.0,
                    block_reason=m_reason,
                    block_reason_vi=f"Tạm khóa riêng {mode_key}: {m_reason}",
                )
            new_cd = dict(self.state.mode_cooldown_until_ms or {})
            new_reasons = dict(self.state.mode_kill_reasons or {})
            new_cd.pop(mode_key, None)
            new_reasons.pop(mode_key, None)
            self.state = self.state.model_copy(
                update={"mode_cooldown_until_ms": new_cd, "mode_kill_reasons": new_reasons}
            )

        self._sync_round_counter(decision.epoch)
        if self.state.signals_this_round >= self.config.max_signals_per_round:
            return SizedOrder(
                approved=False,
                stake_usdt=0.0,
                shares=0.0,
                kelly_full=0.0,
                kelly_applied=0.0,
                potential_payout_usdt=0.0,
                potential_profit_usdt=0.0,
                block_reason="Max signals per round reached",
                block_reason_vi="Đã bắn tối đa 1 kèo trong phiên 5 phút này",
            )

        eff_cost = decision.effective_cost
        if eff_cost is None or eff_cost <= 0.0 or eff_cost >= 0.99:
            return SizedOrder(
                approved=False,
                stake_usdt=0.0,
                shares=0.0,
                kelly_full=0.0,
                kelly_applied=0.0,
                potential_payout_usdt=0.0,
                potential_profit_usdt=0.0,
                block_reason="Invalid effective share cost",
                block_reason_vi="Giá share hiệu dụng không hợp lệ",
            )

        p = decision.model_prob
        kelly_full = max(0.0, (p - eff_cost) / (1.0 - eff_cost))
        if decision.mode == "MODE_A_SNIPER":
            frac = self.config.mode_a_kelly_fraction
            cap = self.config.mode_a_max_bankroll_pct
        elif decision.mode == "MODE_C_EARLY":
            frac = self.config.mode_c_kelly_fraction
            cap = self.config.mode_c_max_bankroll_pct
        else:
            frac = self.config.mode_b_kelly_fraction
            cap = self.config.mode_b_max_bankroll_pct

        is_chop_or_cascade = (
            (sigma_1m_bps is not None and sigma_1m_bps < 4.5)
            or (vol_ratio is not None and vol_ratio >= 1.35)
        )
        mode_consec = int((self.state.mode_consecutive_losses or {}).get(mode_key, 0))
        streak_throttle = (
            mode_consec >= 4 if mode_key in _MEAN_REV_MODES else mode_consec >= 2
        ) if getattr(self.config, "per_mode_kill_switch", True) else (
            self.state.consecutive_losses >= 1
            if (decision.profile == "ULTRA_STRICT" and decision.mode in ("MODE_A_SNIPER", "MODE_C_EARLY"))
            else self.state.consecutive_losses >= 2
        )
        throttled = self.config.enable_throttling and (
            self.state.half_size_recovery or streak_throttle or is_chop_or_cascade
        )
        if throttled != self.state.regime_throttled:
            self.state = self.state.model_copy(update={"regime_throttled": throttled})
        if throttled:
            frac *= 0.5
            cap *= 0.5

        if macro_size_multiplier < 1.0:
            frac *= macro_size_multiplier
            cap *= macro_size_multiplier

        kelly_applied = min(cap, frac * kelly_full)
        stake = round(bankroll * kelly_applied, 2)
        if (
            stake < self.config.min_stake_usdt
            and kelly_full >= 0.04
            and macro_size_multiplier >= 1.0
            and not self.state.half_size_recovery
            and getattr(self.config, "per_mode_kill_switch", True)
            and round(bankroll * cap, 2) >= self.config.min_stake_usdt
            and bankroll >= 20.0 * self.config.min_stake_usdt
        ):
            stake = round(self.config.min_stake_usdt, 2)
        if stake < self.config.min_stake_usdt or kelly_full <= 0.0:
            return SizedOrder(
                approved=False,
                stake_usdt=0.0,
                shares=0.0,
                kelly_full=round(kelly_full, 4),
                kelly_applied=round(kelly_applied, 4),
                potential_payout_usdt=0.0,
                potential_profit_usdt=0.0,
                block_reason=(
                    f"Stake ${stake:.2f} below min ${self.config.min_stake_usdt:.2f} or negative Kelly edge"
                ),
                block_reason_vi=(
                    f"Khối lượng ${stake:.2f} dưới mức tối thiểu ${self.config.min_stake_usdt:.2f} hoặc lợi thế Kelly âm"
                ),
            )

        shares = round(stake / eff_cost, 4)
        payout = round(shares * 1.0, 2)
        profit = round(payout - stake, 2)
        return SizedOrder(
            approved=True,
            stake_usdt=stake,
            shares=shares,
            kelly_full=round(kelly_full, 4),
            kelly_applied=round(kelly_applied, 4),
            potential_payout_usdt=payout,
            potential_profit_usdt=profit,
        )
