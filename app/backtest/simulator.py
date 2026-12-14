from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Literal, Optional

from app.config import FeeConfig, RiskConfig
from app.models import (
    BinanceSnapshot,
    FeatureVector,
    KlineBar,
    PolymarketSnapshot,
    SignalDecision,
)
from app.quant.features import FeatureExtractor, compute_ewma_vol
from app.quant.probability import ProbabilityModel
from app.quant.risk import RiskManager
from app.quant.signals import SignalEngine, compute_effective_cost


@dataclass
class RoundCheckpoint:
    epoch: int
    checkpoint_m: int
    now_sec: float
    strike: float
    final_price: float
    y_up: int
    features: FeatureVector
    sigma_lagged: float
    next_1m_close: Optional[float] = None


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def make_mm_quote_proxy(
    spot_price: float,
    strike: float,
    tau_min: float,
    sigma_mm: float,
    epoch: int,
    slippage_mult: float = 1.0,
) -> PolymarketSnapshot:
    """Lagged-volatility Brownian market-maker quote proxy with realistic spread."""
    if spot_price <= 0 or strike <= 0:
        fair_up = 0.5
    else:
        z_mm = math.log(spot_price / strike) / (max(sigma_mm, 0.00025) * math.sqrt(max(tau_min, 0.25)))
        fair_up = max(0.02, min(0.98, _norm_cdf(z_mm)))

    half_spread = 0.01 * slippage_mult
    up_ask = min(0.98, max(0.02, round(fair_up + half_spread, 2)))
    up_bid = max(0.01, min(up_ask - 0.01, round(fair_up - half_spread, 2)))
    down_fair = 1.0 - fair_up
    down_ask = min(0.98, max(0.02, round(down_fair + half_spread, 2)))
    down_bid = max(0.01, min(down_ask - 0.01, round(down_fair - half_spread, 2)))

    return PolymarketSnapshot(
        epoch=epoch,
        slug=f"bnb-updown-5m-{epoch}",
        gamma_price_to_beat=strike,
        up_best_bid=up_bid,
        up_best_ask=up_ask,
        down_best_bid=down_bid,
        down_best_ask=down_ask,
        up_mid=round((up_bid + up_ask) / 2.0, 4),
        down_mid=round((down_bid + down_ask) / 2.0, 4),
        up_book_depth_usdc=500.0,
        down_book_depth_usdc=500.0,
        feed_age_ms=100,
        status="ACTIVE",
    )


def build_round_checkpoints(
    bars_1m: list[KlineBar],
    bars_5m: list[KlineBar],
    bars_15m: list[KlineBar],
    checkpoints_m: tuple[int, ...] = (1, 2, 3, 4),
    fut_bars_1m: Optional[list[KlineBar]] = None,
    index_bars_1m: Optional[list[KlineBar]] = None,
) -> list[RoundCheckpoint]:
    """Build strictly causal intra-5m checkpoints from real Spot + optional Futures & Index klines."""
    extractor = FeatureExtractor()
    bar_by_open_1m = {b.open_time_ms: b for b in bars_1m}
    opens_1m = [b.open_time_ms for b in bars_1m]
    opens_5m = [b.open_time_ms for b in bars_5m]
    opens_15m = [b.open_time_ms for b in bars_15m]
    opens_fut = [b.open_time_ms for b in fut_bars_1m] if fut_bars_1m else []
    opens_idx = [b.open_time_ms for b in index_bars_1m] if index_bars_1m else []

    out: list[RoundCheckpoint] = []
    if len(bars_1m) < 100:
        return out

    first_epoch = ((bars_1m[80].open_time_ms // 1000) // 300 + 1) * 300
    last_epoch = ((bars_1m[-1].open_time_ms // 1000) // 300 - 1) * 300

    for epoch in range(first_epoch, last_epoch + 1, 300):
        e_ms = epoch * 1000
        round_1m = [bar_by_open_1m.get(e_ms + i * 60_000) for i in range(5)]
        if any(b is None for b in round_1m):
            continue
        r_bars: list[KlineBar] = [b for b in round_1m if b is not None]
        strike = r_bars[0].open
        final_price = r_bars[-1].close
        y_up = 1 if final_price >= strike else 0

        for m in checkpoints_m:
            now_ms = e_ms + m * 60_000
            now_sec = now_ms / 1000.0

            # Strictly slice bars with open_time_ms < now_ms
            idx1 = bisect_right(opens_1m, now_ms - 60_000)
            k1_slice = bars_1m[max(0, idx1 - 120) : idx1]
            if len(k1_slice) < 30:
                continue

            kf_slice: list[KlineBar] = []
            if fut_bars_1m and opens_fut:
                idxf = bisect_right(opens_fut, now_ms - 60_000)
                kf_slice = fut_bars_1m[max(0, idxf - 120) : idxf]
            ki_slice: list[KlineBar] = []
            if index_bars_1m and opens_idx:
                idxi = bisect_right(opens_idx, now_ms - 60_000)
                ki_slice = index_bars_1m[max(0, idxi - 120) : idxi]

            # Closed 5m & 15m strictly before current round/bucket
            idx5 = bisect_right(opens_5m, e_ms - 300_000)
            k5_slice = bars_5m[max(0, idx5 - 60) : idx5]
            b15_cur = (now_ms // 900_000) * 900_000
            idx15 = bisect_right(opens_15m, b15_cur - 900_000)
            k15_slice = bars_15m[max(0, idx15 - 60) : idx15]

            last_bar = k1_slice[-1]
            spot_px = last_bar.close
            fut_px = kf_slice[-1].close if kf_slice else spot_px
            idx_px = ki_slice[-1].close if ki_slice else spot_px
            basis_bps = ((fut_px - idx_px) / idx_px) * 10_000.0 if idx_px > 0 else 0.0
            # Lagged volatility for market-maker proxy (30m..5m before now)
            lag_closes = [b.close for b in k1_slice[-35:-5]] if len(k1_slice) >= 35 else [b.close for b in k1_slice[:-2]]
            sigma_mm = compute_ewma_vol(lag_closes, lam=0.94, sigma_min=0.00025)

            # In historical 1m klines we have exact taker delta for 1m (`last_bar.taker_delta`)
            snap = BinanceSnapshot.model_construct(
                ts_ms=now_ms,
                spot_price=spot_px,
                futures_mark=fut_px,
                binance_index=idx_px,
                funding_rate=0.0,
                basis_bps=basis_bps,
                lead_lag_10s=0.0,
                cvd_15s=last_bar.taker_delta * 0.50,
                cvd_60s=last_bar.taker_delta,
                spot_obi5=0.0,
                fut_obi5=0.0,
                klines_1m=k1_slice,
                klines_5m=k5_slice,
                klines_15m=k15_slice,
                fut_klines_1m=kf_slice,
                index_klines_1m=ki_slice,
                feed_age_ms=100,
                spot_connected=True,
                futures_connected=bool(kf_slice),
            )
            fv = extractor.compute(snap, strike=strike, now_sec=now_sec)
            if not fv.is_valid:
                continue
            next_close = r_bars[m].close if m < len(r_bars) else spot_px
            out.append(
                RoundCheckpoint(
                    epoch=epoch,
                    checkpoint_m=m,
                    now_sec=now_sec,
                    strike=strike,
                    final_price=final_price,
                    y_up=y_up,
                    features=fv,
                    sigma_lagged=sigma_mm,
                    next_1m_close=next_close,
                )
            )
    return out


def simulate_checkpoints(
    checkpoints: list[RoundCheckpoint],
    prob_model: ProbabilityModel,
    profile_name: Literal["ULTRA_STRICT", "STANDARD"] = "ULTRA_STRICT",
    slippage_mult: float = 1.0,
    initial_bankroll: float = 100.0,
    latency_sec: float = 0.0,
    use_default_risk: bool = False,
) -> dict[str, object]:
    """Simulate frozen ProbabilityModel + SignalEngine + RiskManager on a causal checkpoint stream."""
    fee_cfg = FeeConfig(fee_rate=0.05, default_slippage=0.01 * slippage_mult)
    signal_engine = SignalEngine(fee_config=fee_cfg)
    if use_default_risk:
        risk_cfg = RiskConfig(initial_bankroll_usdt=initial_bankroll)
    else:
        risk_cfg = RiskConfig(
            initial_bankroll_usdt=initial_bankroll,
            min_stake_usdt=0.10,
            max_consecutive_losses=999,
            chop_max_consecutive_losses=999,
            max_daily_drawdown_pct=100.0,
            max_peak_drawdown_pct=100.0,
            enable_throttling=False,
        )
    risk_mgr = RiskManager(config=risk_cfg)

    entered_epochs: set[int] = set()
    unique_epochs: set[int] = set()

    preds_up: list[float] = []
    trues_up: list[int] = []
    trades: list[dict[str, object]] = []
    latency_invalidated = 0
    risk_blocked = 0

    equity = initial_bankroll
    peak_equity = initial_bankroll
    max_dd_pct = 0.0

    for cp in checkpoints:
        unique_epochs.add(cp.epoch)
        probs = prob_model.predict(cp.features)
        preds_up.append(probs.p_cal_up)
        trues_up.append(cp.y_up)

        if cp.epoch in entered_epochs:
            continue

        poly = make_mm_quote_proxy(
            spot_price=cp.features.spot_price,
            strike=cp.strike,
            tau_min=cp.features.tau_min,
            sigma_mm=cp.sigma_lagged,
            epoch=cp.epoch,
            slippage_mult=slippage_mult,
        )
        decision: SignalDecision = signal_engine.evaluate(
            cp.features,
            probs,
            poly=poly,
            risk_state=risk_mgr.state,
            profile_name=profile_name,
            live_orderbook_available=False,
        )
        if decision.action == "WAIT":
            continue

        eval_decision = decision
        if latency_sec > 0.0:
            next_px = cp.next_1m_close if cp.next_1m_close is not None else cp.features.spot_price
            spot_dt = cp.features.spot_price + (next_px - cp.features.spot_price) * min(
                1.0, latency_sec / 60.0
            )
            tau_rem_sec = cp.features.tau_sec - latency_sec
            poly_dt = make_mm_quote_proxy(
                spot_price=spot_dt,
                strike=cp.strike,
                tau_min=max(tau_rem_sec / 60.0, 0.25),
                sigma_mm=cp.sigma_lagged,
                epoch=cp.epoch,
                slippage_mult=slippage_mult,
            )
            delayed_ask = (
                poly_dt.up_best_ask if decision.direction == "UP" else poly_dt.down_best_ask
            )
            if (
                delayed_ask is None
                or (
                    decision.max_share_price is not None
                    and delayed_ask > decision.max_share_price + 1e-9
                )
                or tau_rem_sec < 35.0
            ):
                latency_invalidated += 1
                continue
            d_fee, d_slip, d_eff = compute_effective_cost(
                delayed_ask, fee_rate=fee_cfg.fee_rate, slippage=fee_cfg.default_slippage
            )
            eval_decision = decision.model_copy(
                update={
                    "target_share_ask": delayed_ask,
                    "fee_per_share": d_fee,
                    "slippage_buffer": d_slip,
                    "effective_cost": d_eff,
                    "expected_value": round(decision.model_prob - d_eff, 4),
                    "potential_multiplier": round(1.0 / d_eff, 2) if d_eff > 0 else None,
                }
            )

        sigma_bps = cp.features.sigma_1m * 10000.0
        order = risk_mgr.size_trade(
            eval_decision,
            bankroll_usdt=equity,
            feed_age_ms=100,
            now_ms=cp.features.ts_ms + int(latency_sec * 1000),
            sigma_1m_bps=sigma_bps,
            vol_ratio=cp.features.vol_ratio,
        )
        if not order.approved:
            risk_blocked += 1
            continue

        entered_epochs.add(cp.epoch)
        risk_mgr.record_signal_emitted(cp.epoch)

        won = (eval_decision.direction == "UP" and cp.y_up == 1) or (
            eval_decision.direction == "DOWN" and cp.y_up == 0
        )
        pnl = (order.shares * 1.0 - order.stake_usdt) if won else (-order.stake_usdt)
        equity += pnl
        peak_equity = max(peak_equity, equity)
        dd = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        max_dd_pct = max(max_dd_pct, dd)

        risk_mgr.record_trade_result(
            "WIN" if won else "LOSS",
            pnl,
            now_ms=cp.features.ts_ms + int(latency_sec * 1000),
            sigma_1m_bps=sigma_bps,
            vol_ratio=cp.features.vol_ratio,
            mode=eval_decision.mode,
        )

        _, _, eff = compute_effective_cost(
            eval_decision.target_share_ask or 0.5,
            fee_rate=fee_cfg.fee_rate,
            slippage=fee_cfg.default_slippage,
        )
        unit_pnl = ((1.0 - eff) / eff) if won else -1.0

        trades.append(
            {
                "epoch": cp.epoch,
                "mode": eval_decision.mode,
                "direction": eval_decision.direction,
                "won": won,
                "ask": eval_decision.target_share_ask,
                "eff_cost": eff,
                "model_prob": eval_decision.model_prob,
                "stake_usdt": order.stake_usdt,
                "pnl_usdt": round(pnl, 4),
                "unit_return": round(unit_pnl, 4),
            }
        )

    total_rounds = len(unique_epochs)
    total_hours = max((total_rounds * 5.0) / 60.0, 1e-6)
    n_trades = len(trades)
    wins = sum(1 for t in trades if t["won"])
    losses = n_trades - wins
    mode_a = [t for t in trades if t["mode"] == "MODE_A_SNIPER"]
    mode_b = [t for t in trades if t["mode"] == "MODE_B_REVERSAL"]
    mode_c = [t for t in trades if t["mode"] == "MODE_C_EARLY"]
    ma_wins = sum(1 for t in mode_a if t["won"])
    mb_wins = sum(1 for t in mode_b if t["won"])
    mc_wins = sum(1 for t in mode_c if t["won"])

    gross_win = sum(float(t["pnl_usdt"]) for t in trades if float(t["pnl_usdt"]) > 0)
    gross_loss = abs(sum(float(t["pnl_usdt"]) for t in trades if float(t["pnl_usdt"]) < 0))
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (gross_win if gross_win > 0 else 0.0)
    net_pnl = equity - initial_bankroll
    expectancy_usdt = (net_pnl / n_trades) if n_trades > 0 else 0.0
    avg_unit_ev = (sum(float(t["unit_return"]) for t in trades) / n_trades) if n_trades > 0 else 0.0
    ma_unit_ev = (sum(float(t["unit_return"]) for t in mode_a) / len(mode_a)) if mode_a else 0.0
    mb_unit_ev = (sum(float(t["unit_return"]) for t in mode_b) / len(mode_b)) if mode_b else 0.0
    mc_unit_ev = (sum(float(t["unit_return"]) for t in mode_c) / len(mode_c)) if mode_c else 0.0
    mb_avg_mult = (
        sum(1.0 / max(float(t["eff_cost"]), 1e-9) for t in mode_b) / len(mode_b)
        if mode_b
        else 0.0
    )

    return {
        "total_rounds": total_rounds,
        "total_hours": round(total_hours, 2),
        "signals": n_trades,
        "signals_per_hour": round(n_trades / total_hours, 3),
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / n_trades, 4) if n_trades > 0 else 0.0,
        "mode_a_signals": len(mode_a),
        "mode_a_wins": ma_wins,
        "mode_a_win_rate": round(ma_wins / len(mode_a), 4) if mode_a else 0.0,
        "mode_a_unit_return": round(ma_unit_ev, 4),
        "mode_a_gross_win": round(sum(float(t["pnl_usdt"]) for t in mode_a if float(t["pnl_usdt"]) > 0), 4),
        "mode_a_gross_loss": round(abs(sum(float(t["pnl_usdt"]) for t in mode_a if float(t["pnl_usdt"]) < 0)), 4),
        "mode_a_net_pnl": round(sum(float(t["pnl_usdt"]) for t in mode_a), 4),
        "mode_b_signals": len(mode_b),
        "mode_b_wins": mb_wins,
        "mode_b_win_rate": round(mb_wins / len(mode_b), 4) if mode_b else 0.0,
        "mode_b_unit_return": round(mb_unit_ev, 4),
        "mode_b_avg_multiplier": round(mb_avg_mult, 2),
        "mode_b_gross_win": round(sum(float(t["pnl_usdt"]) for t in mode_b if float(t["pnl_usdt"]) > 0), 4),
        "mode_b_gross_loss": round(abs(sum(float(t["pnl_usdt"]) for t in mode_b if float(t["pnl_usdt"]) < 0)), 4),
        "mode_b_net_pnl": round(sum(float(t["pnl_usdt"]) for t in mode_b), 4),
        "mode_c_signals": len(mode_c),
        "mode_c_wins": mc_wins,
        "mode_c_win_rate": round(mc_wins / len(mode_c), 4) if mode_c else 0.0,
        "mode_c_unit_return": round(mc_unit_ev, 4),
        "mode_c_net_pnl": round(sum(float(t["pnl_usdt"]) for t in mode_c), 4),
        "gross_win_usdt": round(gross_win, 4),
        "gross_loss_usdt": round(gross_loss, 4),
        "profit_factor": round(pf, 4),
        "net_pnl_usdt": round(net_pnl, 4),
        "expectancy_usdt": round(expectancy_usdt, 4),
        "avg_unit_return": round(avg_unit_ev, 4),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "latency_invalidated": latency_invalidated,
        "risk_blocked": risk_blocked,
        "final_equity": round(equity, 2),
        "preds_up": preds_up,
        "trues_up": trues_up,
    }
