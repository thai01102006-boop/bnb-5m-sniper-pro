from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence

from app.config import PROFILES, FeeConfig, ProfileConfig
from app.feeds.polymarket_feed import compute_taker_fee
from app.models import (
    Early4m30Signal,
    FeatureVector,
    GateCheck,
    PolymarketSnapshot,
    PostRoundSignalSummary,
    ProbEstimate,
    RiskState,
    SignalDecision,
    TradingAgentsEvaluation,
)
from app.quant.patterns import PatternScanResult, R4_ELIGIBLE_RULE_STATS

if TYPE_CHECKING:  # pragma: no cover - import only for typing (avoid early_4m30 <-> signals cycle)
    from app.models import BinanceSnapshot
    from app.quant.early_4m30 import Early4m30ScanResult


def evaluate_early_4m30_execution_guards(
    *,
    epoch: int,
    direction: str,
    p_up_eff: float,
    fv: FeatureVector,
    poly: Optional[PolymarketSnapshot] = None,
    binance: Optional[Any] = None,
) -> dict[str, Any]:
    """Shared @4p–3p30 guards against Futures+Taker bull/bear traps & active Polymarket disagreement."""
    if direction not in ("UP", "DOWN"):
        return {
            "fut_minus_spot_usd": 0.0,
            "buy_ratio_1m": None,
            "poly_dir_mid": None,
            "strong_taker_confirms": False,
            "fut_taker_trap_veto": False,
            "poly_clob_veto": False,
            "veto_reasons_vi": [],
        }

    fut_minus_spot_usd = 0.0
    if (
        binance is not None
        and float(getattr(binance, "futures_mark", 0.0) or 0.0) > 0
        and float(getattr(binance, "spot_price", 0.0) or 0.0) > 0
    ):
        cand_fs = float(binance.futures_mark) - float(binance.spot_price)
        if abs(cand_fs) / float(binance.spot_price) <= 0.02:
            fut_minus_spot_usd = cand_fs
        elif float(getattr(fv, "spot_price", 0.0) or 0.0) > 0 and float(getattr(fv, "basis_bps", 0.0) or 0.0) != 0.0:
            fut_minus_spot_usd = float(fv.basis_bps) * float(fv.spot_price) / 10000.0
    elif float(getattr(fv, "spot_price", 0.0) or 0.0) > 0 and float(getattr(fv, "basis_bps", 0.0) or 0.0) != 0.0:
        fut_minus_spot_usd = float(fv.basis_bps) * float(fv.spot_price) / 10000.0

    buy_ratio_1m: Optional[float] = None
    target_open_ms = int(epoch) * 1000
    if binance is not None:
        for bar in reversed(list(getattr(binance, "klines_1m", None) or ())):
            if int(getattr(bar, "open_time_ms", -1)) == target_open_ms and bool(getattr(bar, "is_closed", True)):
                vol = float(getattr(bar, "volume", 0.0) or 0.0)
                if vol > 0.0:
                    tb = float(getattr(bar, "taker_buy_base_vol", 0.0) or 0.0)
                    buy_ratio_1m = max(0.0, min(1.0, tb / vol))
                break
    if buy_ratio_1m is None and float(getattr(fv, "spot_ntvi_1m", 0.0) or 0.0) != 0.0:
        buy_ratio_1m = max(0.0, min(1.0, 0.5 * (1.0 + float(fv.spot_ntvi_1m))))

    poly_dir_mid: Optional[float] = None
    if poly is not None and getattr(poly, "status", None) == "ACTIVE":
        if direction == "UP":
            if poly.up_mid is not None:
                poly_dir_mid = float(poly.up_mid)
            elif poly.up_best_bid is not None and poly.up_best_ask is not None:
                poly_dir_mid = 0.5 * (float(poly.up_best_bid) + float(poly.up_best_ask))
            elif poly.up_best_ask is not None:
                poly_dir_mid = float(poly.up_best_ask)
        else:
            if poly.down_mid is not None:
                poly_dir_mid = float(poly.down_mid)
            elif poly.down_best_bid is not None and poly.down_best_ask is not None:
                poly_dir_mid = 0.5 * (float(poly.down_best_bid) + float(poly.down_best_ask))
            elif poly.down_best_ask is not None:
                poly_dir_mid = float(poly.down_best_ask)

    e_conf = float(p_up_eff) if direction == "UP" else (1.0 - float(p_up_eff))
    fut_taker_trap_veto = bool(
        buy_ratio_1m is not None
        and (
            (direction == "UP" and fut_minus_spot_usd <= -0.12 and buy_ratio_1m < 0.49)
            or (direction == "DOWN" and fut_minus_spot_usd >= 0.12 and buy_ratio_1m > 0.51)
        )
    )
    strong_taker_confirms = bool(
        buy_ratio_1m is not None
        and (
            (direction == "UP" and buy_ratio_1m >= 0.60)
            or (direction == "DOWN" and buy_ratio_1m <= 0.40)
        )
    )
    poly_clob_veto = False
    if poly_dir_mid is not None and not strong_taker_confirms:
        poly_opposes = poly_dir_mid < 0.46
        fut_against_soft = (
            fut_minus_spot_usd <= -0.05 if direction == "UP" else fut_minus_spot_usd >= 0.05
        )
        poly_overconf = (
            (e_conf - poly_dir_mid) > 0.20
            and poly_dir_mid <= 0.53
            and fut_against_soft
        )
        poly_clob_veto = bool(poly_opposes or poly_overconf)

    reasons: list[str] = []
    if fut_taker_trap_veto and buy_ratio_1m is not None:
        reasons.append(
            f"Bẫy hồi ngược Futures–Taker: Futures–Spot {fut_minus_spot_usd:+.2f} USD "
            f"& mua chủ động nến phút 1 chỉ {buy_ratio_1m * 100:.0f}%"
        )
    if poly_clob_veto and poly_dir_mid is not None:
        reasons.append(
            f"Lệch pha Polymarket CLOB: AI {e_conf * 100:.0f}% vs thị trường chỉ trả {poly_dir_mid * 100:.0f}¢"
        )

    return {
        "fut_minus_spot_usd": round(fut_minus_spot_usd, 2),
        "buy_ratio_1m": round(buy_ratio_1m, 4) if buy_ratio_1m is not None else None,
        "poly_dir_mid": round(poly_dir_mid, 4) if poly_dir_mid is not None else None,
        "strong_taker_confirms": strong_taker_confirms,
        "fut_taker_trap_veto": fut_taker_trap_veto,
        "poly_clob_veto": poly_clob_veto,
        "veto_reasons_vi": reasons,
    }


def compute_effective_cost(
    price: float,
    fee_rate: float = 0.05,
    slippage: float = 0.01,
) -> tuple[float, float, float]:
    fee = compute_taker_fee(price, fee_rate)
    eff = price + fee + slippage
    return round(fee, 6), round(slippage, 6), round(eff, 6)


def implied_prob_to_payout_multiplier(p: Optional[float]) -> Optional[float]:
    """Gross payout multiplier on Binance/Poly binary option: 1 / implied_prob."""
    if p is None or p <= 0.0 or p >= 1.0:
        return None
    return round(1.0 / float(p), 3)


def implied_prob_to_net_payout_ratio(p: Optional[float]) -> Optional[float]:
    """Net profit ratio ('1 ăn X.XX') on Binance 5m: (1 - implied_prob) / implied_prob."""
    if p is None or p <= 0.0 or p >= 1.0:
        return None
    return round((1.0 - float(p)) / float(p), 3)


def net_payout_ratio_to_implied_prob(payout_ratio: float) -> float:
    """Convert Binance net payout ratio ('1 ăn X.XX') into implied probability 1/(1+ratio)."""
    ratio = max(0.01, float(payout_ratio))
    return round(max(0.01, min(0.99, 1.0 / (1.0 + ratio))), 6)


def compute_max_share_price(
    model_prob: float,
    min_ev: float,
    p_mode_cap: float,
    fee_rate: float = 0.05,
    slippage: float = 0.01,
    min_roi: float = 0.0,
) -> Optional[float]:
    """Find highest $0.01-tick share price p <= p_mode_cap meeting both min_ev and min_roi."""
    cap_cents = int(math.floor(min(0.98, p_mode_cap) * 100 + 1e-9))
    for cents in range(cap_cents, 1, -1):
        p = cents / 100.0
        _, _, eff = compute_effective_cost(p, fee_rate=fee_rate, slippage=slippage)
        ev = model_prob - eff
        roi = ev / max(eff, 1e-9)
        if ev >= min_ev - 1e-12 and roi >= min_roi - 1e-12:
            return round(p, 2)
    return None


def _ai_direction(fv: FeatureVector, probs: ProbEstimate) -> Literal["UP", "DOWN"]:
    if abs(probs.p_cal_up - 0.5) > 1e-6:
        return "UP" if probs.p_cal_up > 0.5 else "DOWN"
    return "UP" if fv.z_dist >= 0 else "DOWN"


class SignalEngine:
    """Dual-Mode signal engine (Mode A High Win-Rate Sniper + Mode B Cheap Reversal x3-x8)."""

    def __init__(self, fee_config: Optional[FeeConfig] = None) -> None:
        self.fee_config = fee_config or FeeConfig()

    def _get_quote_for_dir(
        self,
        poly: Optional[PolymarketSnapshot],
        direction: Literal["UP", "DOWN"],
    ) -> tuple[Optional[float], Optional[float], float]:
        # Synthetic Quote Guard: only return real quotes from an ACTIVE Polymarket CLOB book
        if poly is None or poly.status != "ACTIVE":
            return None, None, 0.0
        if direction == "UP":
            ask = poly.up_best_ask
            bid = poly.up_best_bid
        else:
            ask = poly.down_best_ask
            bid = poly.down_best_bid
        if ask is None:
            return None, None, 0.0
        spread = (ask - bid) if (bid is not None) else 0.02
        return ask, bid, max(0.0, spread)

    def _evaluate_mode_a(
        self,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: Optional[PolymarketSnapshot],
        cfg: ProfileConfig,
        live_orderbook_available: bool,
        mode_enabled: bool = True,
    ) -> tuple[bool, Literal["UP", "DOWN"], float, Optional[float], Optional[float], list[GateCheck]]:
        ma = cfg.mode_a
        direction: Literal["UP", "DOWN"] = _ai_direction(fv, probs)
        dir_sign = 1.0 if direction == "UP" else -1.0
        p_model = probs.p_cal_up if direction == "UP" else probs.p_cal_down
        if fv.vol_zscore >= ma.climax_vol_zscore:
            p_model = max(0.005, p_model - ma.climax_prob_haircut)

        ask, _, spread = self._get_quote_for_dir(poly, direction)
        p_max = compute_max_share_price(
            p_model,
            ma.min_ev,
            ma.max_share_ask,
            self.fee_config.fee_rate,
            self.fee_config.default_slippage,
            min_roi=ma.min_roi,
        )

        checks: list[GateCheck] = []

        if not mode_enabled:
            checks.append(
                GateCheck(
                    name="mode_a_holdout_guard",
                    passed=False,
                    actual="DISABLED (R4 Holdout Guard)",
                    required="Holdout net EV > 0",
                    reason_vi="Mode A tạm khóa theo bảo vệ R4 (Holdout EV <= 0)",
                    reason_en="Mode A disabled by R4 Holdout Guard (Holdout EV <= 0)",
                )
            )

        # 1. Time window
        tau_ok = ma.tau_min_sec <= fv.tau_sec <= ma.tau_max_sec
        checks.append(
            GateCheck(
                name="mode_a_tau",
                passed=tau_ok,
                actual=f"{fv.tau_sec:.0f}s",
                required=f"[{ma.tau_min_sec:.0f}s, {ma.tau_max_sec:.0f}s]",
                reason_vi=(
                    f"Còn {fv.tau_sec:.0f}s phù hợp cửa sổ Sniper"
                    if tau_ok
                    else f"Thời gian còn lại {fv.tau_sec:.0f}s ngoài vùng Sniper [{ma.tau_min_sec:.0f}-{ma.tau_max_sec:.0f}s]"
                ),
                reason_en=(
                    f"Remaining time {fv.tau_sec:.0f}s inside Sniper window"
                    if tau_ok
                    else f"Remaining time {fv.tau_sec:.0f}s outside [{ma.tau_min_sec:.0f}s, {ma.tau_max_sec:.0f}s]"
                ),
            )
        )

        # 2. Strike distance z_dist
        z_ok = abs(fv.z_dist) >= ma.min_abs_z_dist
        checks.append(
            GateCheck(
                name="mode_a_z_dist",
                passed=z_ok,
                actual=f"{abs(fv.z_dist):.2f}σ",
                required=f">= {ma.min_abs_z_dist:.2f}σ",
                reason_vi=(
                    f"Khoảng cách strike {fv.z_dist:+.2f}σ đủ an toàn"
                    if z_ok
                    else f"Giá quá sát strike ({abs(fv.z_dist):.2f}σ < {ma.min_abs_z_dist:.2f}σ)"
                ),
                reason_en=(
                    f"Strike distance {fv.z_dist:+.2f}σ clear"
                    if z_ok
                    else f"Price too close to strike (|z|={abs(fv.z_dist):.2f} < {ma.min_abs_z_dist:.2f})"
                ),
            )
        )

        # 3. MTF confluence
        mtf_signed = fv.mtf_score * dir_sign
        mtf_ok = mtf_signed >= ma.min_abs_mtf
        checks.append(
            GateCheck(
                name="mode_a_mtf",
                passed=mtf_ok,
                actual=f"{fv.mtf_score:+d} (1m:{fv.mtf_1m:+d}, 5m:{fv.mtf_5m:+d}, 15m:{fv.mtf_15m:+d})",
                required=f"{'+' if dir_sign > 0 else '-'}{ma.min_abs_mtf}",
                reason_vi=(
                    f"Đa khung 1m-5m-15m đồng thuận {fv.mtf_score:+d}"
                    if mtf_ok
                    else f"Đa khung 1m-5m-15m chưa đồng thuận hoàn toàn ({fv.mtf_score:+d})"
                ),
                reason_en=(
                    f"MTF 1m-5m-15m aligned ({fv.mtf_score:+d})"
                    if mtf_ok
                    else f"MTF 1m-5m-15m not aligned ({fv.mtf_score:+d})"
                ),
            )
        )

        # 4. Volume spike
        vol_ok = fv.vol_zscore >= ma.min_vol_zscore
        checks.append(
            GateCheck(
                name="mode_a_volume",
                passed=vol_ok,
                actual=f"{fv.vol_zscore:+.2f}σ",
                required=f">= {ma.min_vol_zscore:.2f}σ",
                reason_vi=(
                    f"Thanh khoản đột biến {fv.vol_zscore:+.2f}σ"
                    if vol_ok
                    else f"Chưa có đột biến thanh khoản ({fv.vol_zscore:+.2f}σ < {ma.min_vol_zscore:.2f}σ)"
                ),
                reason_en=(
                    f"Volume spike confirmed ({fv.vol_zscore:+.2f}σ)"
                    if vol_ok
                    else f"No volume spike ({fv.vol_zscore:+.2f}σ < {ma.min_vol_zscore:.2f}σ)"
                ),
            )
        )

        # 5. Taker CVD 60s
        cvd_signed = fv.cvd_zscore_60s * dir_sign
        cvd_ok = cvd_signed >= ma.min_abs_cvd_60s
        checks.append(
            GateCheck(
                name="mode_a_cvd_60s",
                passed=cvd_ok,
                actual=f"{fv.cvd_zscore_60s:+.2f}σ",
                required=f"{'>=' if dir_sign > 0 else '<='} {dir_sign * ma.min_abs_cvd_60s:+.2f}σ",
                reason_vi=(
                    f"Dòng tiền chủ động CVD xác nhận ({fv.cvd_zscore_60s:+.2f}σ)"
                    if cvd_ok
                    else f"Dòng tiền CVD 60s chưa đủ mạnh ({fv.cvd_zscore_60s:+.2f}σ)"
                ),
                reason_en=(
                    f"Taker CVD 60s confirms direction ({fv.cvd_zscore_60s:+.2f}σ)"
                    if cvd_ok
                    else f"Taker CVD 60s insufficient ({fv.cvd_zscore_60s:+.2f}σ)"
                ),
            )
        )

        # 6. Anti-Chop (Volatility floor & nominal USD distance from strike)
        sigma_bps = fv.sigma_1m * 10000.0
        strike_dist = (
            fv.strike_dist_usd if fv.strike_dist_usd > 0 else abs(fv.spot_price - fv.active_strike)
        )
        chop_ok = (
            sigma_bps >= ma.min_sigma_1m_bps - 1e-9
            and strike_dist >= ma.min_strike_dist_usd - 1e-9
            and getattr(fv, "market_regime", "normal") != "low_vol_chop"
        )
        checks.append(
            GateCheck(
                name="mode_a_anti_chop",
                passed=chop_ok,
                actual=f"σ={sigma_bps:.1f}bps, dist=${strike_dist:.2f}",
                required=f"σ >= {ma.min_sigma_1m_bps:.1f}bps & dist >= ${ma.min_strike_dist_usd:.2f}",
                reason_vi=(
                    f"Biến động thực {sigma_bps:.1f}bps & khoảng cách ${strike_dist:.2f} thoát vùng sideway"
                    if chop_ok
                    else f"Thị trường sideway/sát strike (σ={sigma_bps:.1f}bps, dist=${strike_dist:.2f})"
                ),
                reason_en=(
                    f"Volatility {sigma_bps:.1f}bps & distance ${strike_dist:.2f} clear of chop"
                    if chop_ok
                    else f"Low-ATR chop or tight strike (σ={sigma_bps:.1f}bps, dist=${strike_dist:.2f})"
                ),
            )
        )

        # 7. Anti-Absorption (Reject opposing rejection wick traps & low-body doji)
        wick_against = fv.wick_rejection_down if direction == "UP" else fv.wick_rejection_up
        wick_against_range = fv.wick_down_range if direction == "UP" else fv.wick_up_range
        absorption_trap = (
            wick_against >= ma.max_opposing_wick
            and wick_against_range >= ma.min_opposing_wick_range
        )
        absorb_ok = (not absorption_trap) and (fv.body_ratio >= ma.min_body_ratio - 1e-9)
        checks.append(
            GateCheck(
                name="mode_a_anti_absorption",
                passed=absorb_ok,
                actual=f"WickAgainst={wick_against:.2f}x ({wick_against_range*100:.0f}%), Body={fv.body_ratio*100:.0f}%",
                required=f"Body >= {ma.min_body_ratio*100:.0f}%, no opposing wick >= {ma.max_opposing_wick:.1f}x",
                reason_vi=(
                    f"Thân nến chắc ({fv.body_ratio*100:.0f}%), không gặp râu cản ngược chiều"
                    if absorb_ok
                    else f"Cảnh báo bẫy hấp thụ/râu cản ngược chiều (Wick {wick_against:.2f}x, Body {fv.body_ratio*100:.0f}%)"
                ),
                reason_en=(
                    f"Clean candle body ({fv.body_ratio*100:.0f}%), no opposing absorption wick"
                    if absorb_ok
                    else f"Opposing absorption trap or doji (wick={wick_against:.2f}x, body={fv.body_ratio*100:.0f}%)"
                ),
            )
        )

        # 8. Orderbook Imbalance (soft anti-wall when live L2 WS available)
        obi_signed = fv.obi_blended * dir_sign
        if live_orderbook_available and ma.require_obi_aligned:
            obi_ok = obi_signed > ma.min_obi_signed
        elif live_orderbook_available:
            obi_ok = obi_signed >= ma.min_obi_signed
        else:
            obi_ok = True
        checks.append(
            GateCheck(
                name="mode_a_obi",
                passed=obi_ok,
                actual=f"{fv.obi_blended:+.2f}",
                required=f"{'>' if ma.require_obi_aligned else '>='} {ma.min_obi_signed}",
                reason_vi=(
                    f"Sổ lệnh L2 OBI ủng hộ ({fv.obi_blended:+.2f})"
                    if obi_ok
                    else f"Sổ lệnh L2 OBI có tường cản ngược chiều ({fv.obi_blended:+.2f})"
                ),
                reason_en=(
                    f"Orderbook OBI within limit ({fv.obi_blended:+.2f})"
                    if obi_ok
                    else f"Orderbook OBI opposes direction ({fv.obi_blended:+.2f})"
                ),
            )
        )

        # 9. Calibrated Model Probability
        prob_ok = p_model >= ma.min_model_prob
        checks.append(
            GateCheck(
                name="mode_a_prob",
                passed=prob_ok,
                actual=f"{p_model * 100:.1f}%",
                required=f">= {ma.min_model_prob * 100:.0f}%",
                reason_vi=(
                    f"Xác suất thắng hiệu chỉnh {p_model * 100:.1f}% đạt chuẩn"
                    if prob_ok
                    else f"Xác suất thắng {p_model * 100:.1f}% < {ma.min_model_prob * 100:.0f}%"
                ),
                reason_en=(
                    f"Calibrated probability {p_model * 100:.1f}% meets threshold"
                    if prob_ok
                    else f"Calibrated probability {p_model * 100:.1f}% < {ma.min_model_prob * 100:.0f}%"
                ),
            )
        )

        # 10. Max Share Price, Positive Net EV & ROI (requires ACTIVE CLOB quote)
        if poly is not None and poly.status == "ACTIVE" and ask is not None:
            _, _, eff = compute_effective_cost(
                ask, self.fee_config.fee_rate, self.fee_config.default_slippage
            )
            ev = p_model - eff
            roi = ev / max(eff, 1e-9)
            price_ok = (
                p_max is not None
                and ask <= p_max + 1e-9
                and ask <= ma.max_share_ask + 1e-9
                and spread <= ma.max_spread + 1e-9
                and ev >= ma.min_ev - 1e-9
                and roi >= ma.min_roi - 1e-9
            )
            actual_str = f"${ask:.2f} (EV {ev:+.3f}, ROI {roi*100:+.1f}%, spr ${spread:.2f})"
        else:
            ev = None
            price_ok = False
            status_lbl = poly.status if poly is not None else "NONE"
            actual_str = (
                f"CLOB {status_lbl} (P_max ${p_max:.2f})"
                if p_max
                else f"CLOB {status_lbl} (Không đạt EV)"
            )

        checks.append(
            GateCheck(
                name="mode_a_price_ev",
                passed=price_ok,
                actual=actual_str,
                required=f"Ask <= ${p_max:.2f}, EV >= +{ma.min_ev:.2f}, ROI >= {ma.min_roi*100:.1f}%"
                if p_max
                else f"EV >= +{ma.min_ev:.2f}",
                reason_vi=(
                    f"Giá share hợp lệ, mua tối đa ${p_max:.2f}"
                    if price_ok and p_max
                    else "Chưa có sổ lệnh Polymarket ACTIVE"
                    if (poly is None or poly.status != "ACTIVE" or ask is None)
                    else f"Giá share quá đắt hoặc EV/ROI không đủ (P_max: ${p_max:.2f})"
                    if p_max
                    else "Không có mức giá share có lợi thế dương"
                ),
                reason_en=(
                    f"Share price, EV & ROI valid (P_max=${p_max:.2f})"
                    if price_ok and p_max
                    else "Polymarket CLOB not ACTIVE"
                    if (poly is None or poly.status != "ACTIVE" or ask is None)
                    else f"Share ask exceeds P_max (${p_max:.2f}) or low EV/ROI"
                    if p_max
                    else "No positive-EV share price available"
                ),
            )
        )

        all_passed = all(c.passed for c in checks)
        return all_passed, direction, p_model, ask, p_max, checks

    def _evaluate_mode_c(
        self,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: Optional[PolymarketSnapshot],
        cfg: ProfileConfig,
        live_orderbook_available: bool,
        mode_enabled: bool = True,
    ) -> tuple[bool, Literal["UP", "DOWN"], float, Optional[float], Optional[float], list[GateCheck]]:
        mc = cfg.mode_c
        direction: Literal["UP", "DOWN"] = _ai_direction(fv, probs)
        dir_sign = 1.0 if direction == "UP" else -1.0
        p_raw = probs.p_cal_up if direction == "UP" else probs.p_cal_down
        p_model = max(0.005, p_raw - mc.early_prob_haircut)
        if fv.vol_zscore >= mc.climax_vol_zscore:
            p_model = max(0.005, p_model - mc.climax_prob_haircut)

        ask, _, spread = self._get_quote_for_dir(poly, direction)
        p_max = compute_max_share_price(
            p_model,
            mc.min_ev,
            mc.max_share_ask,
            self.fee_config.fee_rate,
            self.fee_config.default_slippage,
            min_roi=mc.min_roi,
        )

        checks: list[GateCheck] = []

        if not mode_enabled:
            checks.append(
                GateCheck(
                    name="mode_c_holdout_guard",
                    passed=False,
                    actual="DISABLED (R4 Holdout Guard)",
                    required="Holdout net EV > 0",
                    reason_vi="Mode C (4p–3p30) tạm khóa theo bảo vệ R4 (Holdout EV <= 0)",
                    reason_en="Mode C (4:00–3:30) disabled by R4 Holdout Guard (Holdout EV <= 0)",
                )
            )

        # 1. Early Time window (4:00 -> 3:30 remaining = [210s, 240s])
        tau_ok = mc.tau_min_sec <= fv.tau_sec <= mc.tau_max_sec
        checks.append(
            GateCheck(
                name="mode_c_tau",
                passed=tau_ok,
                actual=f"{fv.tau_sec:.0f}s",
                required=f"[{mc.tau_min_sec:.0f}s, {mc.tau_max_sec:.0f}s]",
                reason_vi=(
                    f"Còn {fv.tau_sec:.0f}s đúng cửa sổ Vào Sớm 4p–3p30"
                    if tau_ok
                    else f"Thời gian còn lại {fv.tau_sec:.0f}s ngoài vùng Vào Sớm 4p–3p30 [{mc.tau_min_sec:.0f}-{mc.tau_max_sec:.0f}s]"
                ),
                reason_en=(
                    f"Remaining time {fv.tau_sec:.0f}s inside Early 4:00–3:30 window"
                    if tau_ok
                    else f"Remaining time {fv.tau_sec:.0f}s outside [{mc.tau_min_sec:.0f}s, {mc.tau_max_sec:.0f}s]"
                ),
            )
        )

        # 2. Strike distance z_dist within sweet spot [min, max]
        abs_z = abs(fv.z_dist)
        z_ok = mc.min_abs_z_dist <= abs_z <= mc.max_abs_z_dist
        checks.append(
            GateCheck(
                name="mode_c_z_dist",
                passed=z_ok,
                actual=f"{abs_z:.2f}σ",
                required=f"[{mc.min_abs_z_dist:.2f}σ, {mc.max_abs_z_dist:.2f}σ]",
                reason_vi=(
                    f"Khoảng cách strike {fv.z_dist:+.2f}σ hợp lệ vào sớm"
                    if z_ok
                    else f"Độ lệch strike {abs_z:.2f}σ ngoài vùng [{mc.min_abs_z_dist:.2f}–{mc.max_abs_z_dist:.2f}σ]"
                ),
                reason_en=(
                    f"Early strike distance {fv.z_dist:+.2f}σ in range"
                    if z_ok
                    else f"Strike distance |z|={abs_z:.2f} outside [{mc.min_abs_z_dist:.2f}, {mc.max_abs_z_dist:.2f}]"
                ),
            )
        )

        # 3. MTF confluence
        mtf_signed = fv.mtf_score * dir_sign
        mtf_ok = mtf_signed >= mc.min_abs_mtf
        checks.append(
            GateCheck(
                name="mode_c_mtf",
                passed=mtf_ok,
                actual=f"{fv.mtf_score:+d} (1m:{fv.mtf_1m:+d}, 5m:{fv.mtf_5m:+d}, 15m:{fv.mtf_15m:+d})",
                required=f"{'+' if dir_sign > 0 else '-'}{mc.min_abs_mtf}",
                reason_vi=(
                    f"Đa khung 1m-5m-15m đồng thuận sớm {fv.mtf_score:+d}"
                    if mtf_ok
                    else f"Đa khung 1m-5m-15m chưa đồng thuận đủ sớm ({fv.mtf_score:+d})"
                ),
                reason_en=(
                    f"MTF 1m-5m-15m early aligned ({fv.mtf_score:+d})"
                    if mtf_ok
                    else f"MTF 1m-5m-15m not aligned ({fv.mtf_score:+d})"
                ),
            )
        )

        # 4. Volume spike
        vol_ok = fv.vol_zscore >= mc.min_vol_zscore
        checks.append(
            GateCheck(
                name="mode_c_volume",
                passed=vol_ok,
                actual=f"{fv.vol_zscore:+.2f}σ",
                required=f">= {mc.min_vol_zscore:.2f}σ",
                reason_vi=(
                    f"Thanh khoản sớm đạt chuẩn ({fv.vol_zscore:+.2f}σ)"
                    if vol_ok
                    else f"Chưa có xung lực volume sớm ({fv.vol_zscore:+.2f}σ < {mc.min_vol_zscore:.2f}σ)"
                ),
                reason_en=(
                    f"Early volume spike confirmed ({fv.vol_zscore:+.2f}σ)"
                    if vol_ok
                    else f"Insufficient early volume ({fv.vol_zscore:+.2f}σ < {mc.min_vol_zscore:.2f}σ)"
                ),
            )
        )

        # 5. Taker CVD 60s
        cvd_signed = fv.cvd_zscore_60s * dir_sign
        cvd_ok = cvd_signed >= mc.min_abs_cvd_60s
        checks.append(
            GateCheck(
                name="mode_c_cvd_60s",
                passed=cvd_ok,
                actual=f"{fv.cvd_zscore_60s:+.2f}σ",
                required=f"{'>=' if dir_sign > 0 else '<='} {dir_sign * mc.min_abs_cvd_60s:+.2f}σ",
                reason_vi=(
                    f"Dòng tiền CVD 60s xác nhận sớm ({fv.cvd_zscore_60s:+.2f}σ)"
                    if cvd_ok
                    else f"Dòng tiền CVD 60s chưa đủ mạnh ({fv.cvd_zscore_60s:+.2f}σ)"
                ),
                reason_en=(
                    f"Early Taker CVD 60s aligned ({fv.cvd_zscore_60s:+.2f}σ)"
                    if cvd_ok
                    else f"Early Taker CVD 60s insufficient ({fv.cvd_zscore_60s:+.2f}σ)"
                ),
            )
        )

        # 6. Anti-Chop + Strike-Basis Gap guard (critical at 4:00-3:30 where basis flips early entries)
        sigma_bps = fv.sigma_1m * 10000.0
        strike_dist = (
            fv.strike_dist_usd if fv.strike_dist_usd > 0 else abs(fv.spot_price - fv.active_strike)
        )
        poly_ptb = poly.gamma_price_to_beat if poly is not None else None
        basis_gap = (
            abs(fv.active_strike - poly_ptb)
            if (poly_ptb is not None and poly_ptb > 0 and fv.active_strike > 0)
            else 0.0
        )
        gap_ok = basis_gap <= mc.max_strike_gap_usd + 1e-9
        chop_ok = (
            sigma_bps >= mc.min_sigma_1m_bps - 1e-9
            and strike_dist >= mc.min_strike_dist_usd - 1e-9
            and gap_ok
            and getattr(fv, "market_regime", "normal") != "low_vol_chop"
        )
        checks.append(
            GateCheck(
                name="mode_c_anti_chop",
                passed=chop_ok,
                actual=f"σ={sigma_bps:.1f}bps, dist=${strike_dist:.2f}, gap=${basis_gap:.2f}",
                required=f"σ>={mc.min_sigma_1m_bps:.1f}bps, dist>=${mc.min_strike_dist_usd:.2f}, gap<=${mc.max_strike_gap_usd:.2f}",
                reason_vi=(
                    f"Biến động {sigma_bps:.1f}bps, cách ${strike_dist:.2f}, lệch Strike ${basis_gap:.2f} an toàn"
                    if chop_ok
                    else f"Chặn nhiễu sớm hoặc lệch Strike Polymarket lớn (${basis_gap:.2f} > ${mc.max_strike_gap_usd:.2f})"
                    if not gap_ok
                    else f"Thị trường sideway/sát strike (σ={sigma_bps:.1f}bps, dist=${strike_dist:.2f})"
                ),
                reason_en=(
                    f"Early chop & strike-gap safe (σ={sigma_bps:.1f}bps, gap=${basis_gap:.2f})"
                    if chop_ok
                    else f"Strike basis gap ${basis_gap:.2f} > ${mc.max_strike_gap_usd:.2f}"
                    if not gap_ok
                    else f"Low-ATR chop or tight strike (σ={sigma_bps:.1f}bps, dist=${strike_dist:.2f})"
                ),
            )
        )

        # 7. Anti-Absorption
        wick_against = fv.wick_rejection_down if direction == "UP" else fv.wick_rejection_up
        wick_against_range = fv.wick_down_range if direction == "UP" else fv.wick_up_range
        absorption_trap = (
            wick_against >= mc.max_opposing_wick
            and wick_against_range >= mc.min_opposing_wick_range
        )
        absorb_ok = (not absorption_trap) and (fv.body_ratio >= mc.min_body_ratio - 1e-9)
        checks.append(
            GateCheck(
                name="mode_c_anti_absorption",
                passed=absorb_ok,
                actual=f"WickAgainst={wick_against:.2f}x ({wick_against_range*100:.0f}%), Body={fv.body_ratio*100:.0f}%",
                required=f"Body >= {mc.min_body_ratio*100:.0f}%, no opposing wick >= {mc.max_opposing_wick:.1f}x",
                reason_vi=(
                    f"Thân nến chắc ({fv.body_ratio*100:.0f}%), chưa thấy râu cản ngược"
                    if absorb_ok
                    else f"Cảnh báo bẫy hấp thụ/thân nến yếu (Wick {wick_against:.2f}x, Body {fv.body_ratio*100:.0f}%)"
                ),
                reason_en=(
                    f"Clean early body ({fv.body_ratio*100:.0f}%), no opposing absorption"
                    if absorb_ok
                    else f"Opposing absorption or weak body (wick={wick_against:.2f}x, body={fv.body_ratio*100:.0f}%)"
                ),
            )
        )

        # 8. Orderbook Imbalance
        obi_signed = fv.obi_blended * dir_sign
        if live_orderbook_available and mc.require_obi_aligned:
            obi_ok = obi_signed > mc.min_obi_signed
        elif live_orderbook_available:
            obi_ok = obi_signed >= mc.min_obi_signed
        else:
            obi_ok = True
        checks.append(
            GateCheck(
                name="mode_c_obi",
                passed=obi_ok,
                actual=f"{fv.obi_blended:+.2f}",
                required=f"{'>' if mc.require_obi_aligned else '>='} {mc.min_obi_signed}",
                reason_vi=(
                    f"Sổ lệnh L2 OBI ủng hộ sớm ({fv.obi_blended:+.2f})"
                    if obi_ok
                    else f"Sổ lệnh L2 OBI có tường cản ngược chiều ({fv.obi_blended:+.2f})"
                ),
                reason_en=(
                    f"Orderbook OBI within limit ({fv.obi_blended:+.2f})"
                    if obi_ok
                    else f"Orderbook OBI opposes direction ({fv.obi_blended:+.2f})"
                ),
            )
        )

        # 9. Calibrated Probability with Early-Horizon Haircut
        prob_ok = p_model >= mc.min_model_prob
        checks.append(
            GateCheck(
                name="mode_c_prob",
                passed=prob_ok,
                actual=f"{p_model * 100:.1f}% (-{mc.early_prob_haircut*100:.1f}% sớm)",
                required=f">= {mc.min_model_prob * 100:.0f}%",
                reason_vi=(
                    f"Xác suất sau chiết khấu sớm đạt {p_model * 100:.1f}%"
                    if prob_ok
                    else f"Xác suất sau chiết khấu sớm {p_model * 100:.1f}% < {mc.min_model_prob * 100:.0f}%"
                ),
                reason_en=(
                    f"Early-haircut probability {p_model * 100:.1f}% meets threshold"
                    if prob_ok
                    else f"Early-haircut probability {p_model * 100:.1f}% < {mc.min_model_prob * 100:.0f}%"
                ),
            )
        )

        # 10. Max Share Price, Net EV & ROI
        if poly is not None and poly.status == "ACTIVE" and ask is not None:
            _, _, eff = compute_effective_cost(
                ask, self.fee_config.fee_rate, self.fee_config.default_slippage
            )
            ev = p_model - eff
            roi = ev / max(eff, 1e-9)
            price_ok = (
                p_max is not None
                and ask <= p_max + 1e-9
                and ask <= mc.max_share_ask + 1e-9
                and spread <= mc.max_spread + 1e-9
                and ev >= mc.min_ev - 1e-9
                and roi >= mc.min_roi - 1e-9
            )
            actual_str = f"${ask:.2f} (EV {ev:+.3f}, ROI {roi*100:+.1f}%, spr ${spread:.2f})"
        else:
            price_ok = False
            status_lbl = poly.status if poly is not None else "NONE"
            actual_str = (
                f"CLOB {status_lbl} (P_max ${p_max:.2f})"
                if p_max
                else f"CLOB {status_lbl} (Không đạt EV)"
            )

        checks.append(
            GateCheck(
                name="mode_c_price_ev",
                passed=price_ok,
                actual=actual_str,
                required=f"Ask <= ${p_max:.2f}, EV >= +{mc.min_ev:.3f}, ROI >= {mc.min_roi*100:.0f}%"
                if p_max
                else f"EV >= +{mc.min_ev:.3f}",
                reason_vi=(
                    f"Giá share vào sớm hợp lệ, tối đa ${p_max:.2f}"
                    if price_ok and p_max
                    else "Chưa có sổ lệnh Polymarket ACTIVE"
                    if (poly is None or poly.status != "ACTIVE" or ask is None)
                    else f"Giá share quá đắt hoặc EV/ROI vào sớm không đủ (P_max: ${p_max:.2f})"
                    if p_max
                    else "Không có mức giá share có lợi thế dương"
                ),
                reason_en=(
                    f"Early share price, EV & ROI valid (P_max=${p_max:.2f})"
                    if price_ok and p_max
                    else "Polymarket CLOB not ACTIVE"
                    if (poly is None or poly.status != "ACTIVE" or ask is None)
                    else f"Share ask exceeds P_max (${p_max:.2f}) or low EV/ROI"
                    if p_max
                    else "No positive-EV share price available"
                ),
            )
        )

        all_passed = all(c.passed for c in checks)
        return all_passed, direction, p_model, ask, p_max, checks

    def _evaluate_mode_b(
        self,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: Optional[PolymarketSnapshot],
        cfg: ProfileConfig,
        live_orderbook_available: bool = True,
        live_lead_lag_available: Optional[bool] = None,
        mode_enabled: bool = True,
    ) -> tuple[bool, Literal["UP", "DOWN"], float, Optional[float], Optional[float], list[GateCheck]]:
        mb = cfg.mode_b
        lead_live = live_orderbook_available if live_lead_lag_available is None else live_lead_lag_available
        # Contrarian reversal direction: opposite of current strike displacement
        direction: Literal["UP", "DOWN"] = "UP" if fv.z_dist < 0 else "DOWN"
        dir_sign = 1.0 if direction == "UP" else -1.0
        p_base = probs.p_cal_up if direction == "UP" else probs.p_cal_down
        ask, _, spread = self._get_quote_for_dir(poly, direction)

        checks: list[GateCheck] = []

        if not mode_enabled:
            checks.append(
                GateCheck(
                    name="mode_b_holdout_guard",
                    passed=False,
                    actual="DISABLED (R4 Holdout Guard)",
                    required="Holdout net EV > 0",
                    reason_vi="Mode B tạm khóa theo bảo vệ R4 (Holdout EV <= 0)",
                    reason_en="Mode B disabled by R4 Holdout Guard (Holdout EV <= 0)",
                )
            )

        # 1. Time window
        tau_ok = mb.tau_min_sec <= fv.tau_sec <= mb.tau_max_sec
        checks.append(
            GateCheck(
                name="mode_b_tau",
                passed=tau_ok,
                actual=f"{fv.tau_sec:.0f}s",
                required=f"[{mb.tau_min_sec:.0f}s, {mb.tau_max_sec:.0f}s]",
                reason_vi=(
                    f"Còn {fv.tau_sec:.0f}s đủ thời gian đảo chiều"
                    if tau_ok
                    else f"Thời gian {fv.tau_sec:.0f}s ngoài vùng Đảo chiều"
                ),
                reason_en=(
                    f"Remaining time {fv.tau_sec:.0f}s inside Reversal window"
                    if tau_ok
                    else f"Remaining time {fv.tau_sec:.0f}s outside Reversal window"
                ),
            )
        )

        # 2. Recoverable z_dist against target direction
        abs_z = abs(fv.z_dist)
        z_ok = mb.min_abs_z_dist <= abs_z <= mb.max_abs_z_dist
        checks.append(
            GateCheck(
                name="mode_b_recoverable_z",
                passed=z_ok,
                actual=f"{fv.z_dist:+.2f}σ",
                required=f"|z| in [{mb.min_abs_z_dist:.2f}, {mb.max_abs_z_dist:.2f}]",
                reason_vi=(
                    f"Độ lệch {abs_z:.2f}σ nằm trong vùng có thể hồi phục"
                    if z_ok
                    else f"Độ lệch {abs_z:.2f}σ quá nhỏ hoặc quá xa để đảo chiều"
                ),
                reason_en=(
                    f"Displacement {abs_z:.2f}σ is recoverable"
                    if z_ok
                    else f"Displacement {abs_z:.2f}σ out of recoverable range"
                ),
            )
        )

        # 3. Cheap share price range (strictly requires ACTIVE CLOB quote)
        if poly is not None and poly.status == "ACTIVE" and ask is not None:
            ask_ok = (
                mb.min_share_ask - 1e-9 <= ask <= mb.max_share_ask + 1e-9
                and spread <= mb.max_spread + 1e-9
            )
            ask_str = f"${ask:.2f} (spr ${spread:.2f})"
        else:
            ask_ok = False
            status_lbl = poly.status if poly is not None else "NONE"
            ask_str = f"CLOB {status_lbl} (Không có giá)"
        checks.append(
            GateCheck(
                name="mode_b_cheap_share",
                passed=ask_ok,
                actual=ask_str,
                required=f"[${mb.min_share_ask:.2f}, ${mb.max_share_ask:.2f}]",
                reason_vi=(
                    f"Giá share rẻ {ask_str} (tiềm năng x{1.0 / ask:.1f})"
                    if ask_ok and ask
                    else f"Giá share {ask_str} không nằm trong vùng kèo rẻ x3-x8"
                ),
                reason_en=(
                    f"Cheap share price {ask_str} in x3-x8 zone"
                    if ask_ok and ask
                    else f"Share price {ask_str} outside cheap x3-x8 zone"
                ),
            )
        )

        # 4. Rejection wick + Volume spike
        wick_val = fv.wick_rejection_up if direction == "UP" else fv.wick_rejection_down
        wick_vol_ok = wick_val >= mb.min_rejection_wick and fv.vol_zscore >= mb.min_vol_zscore
        checks.append(
            GateCheck(
                name="mode_b_wick_vol",
                passed=wick_vol_ok,
                actual=f"Wick {wick_val:.2f}x, Vol {fv.vol_zscore:+.2f}σ",
                required=f"Wick >= {mb.min_rejection_wick:.1f}x & Vol >= {mb.min_vol_zscore:.1f}σ",
                reason_vi=(
                    f"Nến rút chân mạnh ({wick_val:.2f}x) kèm volume {fv.vol_zscore:+.2f}σ"
                    if wick_vol_ok
                    else "Chưa thấy nến rút chân đảo chiều + volume đột biến"
                ),
                reason_en=(
                    f"Strong rejection wick ({wick_val:.2f}x) + volume ({fv.vol_zscore:+.2f}σ)"
                    if wick_vol_ok
                    else "Missing rejection wick + volume confirmation"
                ),
            )
        )

        # 5. Session & Volatility Regime / Cascade / Real-Range Gate
        utc_h = int((fv.ts_ms // 1000) % 86400 // 3600) if fv.ts_ms > 0 else fv.utc_hour
        london_ok = not (mb.suppress_london_utc and 8 <= utc_h < 13)
        sigma_bps = fv.sigma_1m * 10000.0
        vr_ok = fv.vol_ratio < mb.max_vol_ratio - 1e-9
        sig_ok = sigma_bps >= mb.min_sigma_1m_bps - 1e-9
        range_ok = (not mb.require_real_range) or (fv.bar_range_sigma_ratio >= 0.5 - 1e-9)
        regime_ok = london_ok and vr_ok and sig_ok and range_ok and getattr(fv, "market_regime", "normal") != "cascade"
        checks.append(
            GateCheck(
                name="mode_b_session_regime",
                passed=regime_ok,
                actual=f"UTC {utc_h:02d}h, VR={fv.vol_ratio:.2f}x, σ={sigma_bps:.1f}bps, R={fv.bar_range_sigma_ratio:.2f}σ",
                required=f"Non-London, VR<{mb.max_vol_ratio:.2f}, σ>={mb.min_sigma_1m_bps:.1f}, R>=0.5σ",
                reason_vi=(
                    f"Phiên & chế độ biến động phù hợp đảo chiều (VR {fv.vol_ratio:.2f}x)"
                    if regime_ok
                    else (
                        "Tạm lọc phiên London (08-13 UTC) hay quét 2 đầu"
                        if not london_ok
                        else f"Cảnh báo thác thanh lý / nến nhiễu (VR {fv.vol_ratio:.2f}x, R {fv.bar_range_sigma_ratio:.2f}σ)"
                    )
                ),
                reason_en=(
                    f"Session & regime safe for reversal (VR={fv.vol_ratio:.2f}x)"
                    if regime_ok
                    else (
                        "London session (08-13 UTC) chop suppressed"
                        if not london_ok
                        else f"Cascade expansion or doji noise (VR={fv.vol_ratio:.2f}x, R={fv.bar_range_sigma_ratio:.2f}σ)"
                    )
                ),
            )
        )

        # 6. Fast 15s Taker CVD flip (or optional confirmed passive limit absorption)
        cvd15_signed = fv.cvd_zscore_15s * dir_sign
        cvd60_signed = fv.cvd_zscore_60s * dir_sign
        wick_range = fv.wick_up_range if direction == "UP" else fv.wick_down_range
        passive_ok = (
            mb.allow_passive_absorption
            and (cvd60_signed <= -0.5)
            and (wick_val >= mb.min_rejection_wick)
            and (wick_range >= 0.45 or wick_range == 0.0)
            and (fv.bar_range_sigma_ratio >= 0.5 - 1e-9)
        )
        cvd_ok = (cvd15_signed >= mb.min_abs_cvd_15s) or passive_ok
        checks.append(
            GateCheck(
                name="mode_b_cvd_15s_flip",
                passed=cvd_ok,
                actual=f"15s {fv.cvd_zscore_15s:+.2f}σ (60s {fv.cvd_zscore_60s:+.2f}σ)",
                required=f"{'>=' if dir_sign > 0 else '<='} {dir_sign * mb.min_abs_cvd_15s:+.2f}σ",
                reason_vi=(
                    f"Dòng tiền 15s đảo chiều mạnh ({fv.cvd_zscore_15s:+.2f}σ)"
                    if cvd_ok
                    else f"Dòng tiền 15s chưa đảo chiều đủ mạnh ({fv.cvd_zscore_15s:+.2f}σ)"
                ),
                reason_en=(
                    f"15s Taker CVD flipped ({fv.cvd_zscore_15s:+.2f}σ)"
                    if cvd_ok
                    else f"15s Taker CVD flip insufficient ({fv.cvd_zscore_15s:+.2f}σ)"
                ),
            )
        )

        # 7. Futures-Spot Lead-Lag flip (enforced when live futures feed is active)
        lead_signed = fv.lead_lag_10s * dir_sign
        if lead_live and mb.require_lead_lag_flip:
            lead_ok = lead_signed > 0
        elif lead_live:
            lead_ok = lead_signed >= -1e-5
        else:
            lead_ok = True
        checks.append(
            GateCheck(
                name="mode_b_lead_lag",
                passed=lead_ok,
                actual=f"{fv.lead_lag_10s * 10000:+.2f} bps",
                required="> 0 bps theo hướng đảo chiều" if mb.require_lead_lag_flip else ">= -0.1 bps",
                reason_vi=(
                    f"Futures dẫn nhịp đảo chiều ({fv.lead_lag_10s * 10000:+.2f} bps)"
                    if lead_ok
                    else "Futures chưa xác nhận đảo chiều"
                ),
                reason_en=(
                    f"Futures lead-lag flipped ({fv.lead_lag_10s * 10000:+.2f} bps)"
                    if lead_ok
                    else "Futures lead-lag not confirming reversal"
                ),
            )
        )

        # Apply bounded reversal log-odds boost ONLY after microstructure gates pass
        micro_passed = all(c.passed for c in checks)
        if micro_passed and mb.delta_logit_rev > 0.0:
            p_c = max(0.005, min(0.995, p_base))
            logit_base = math.log(p_c / (1.0 - p_c))
            p_model = max(
                0.005,
                min(0.995, 1.0 / (1.0 + math.exp(-(logit_base + mb.delta_logit_rev)))),
            )
        else:
            p_model = p_base

        p_max = compute_max_share_price(
            p_model,
            mb.min_ev,
            mb.max_share_ask,
            self.fee_config.fee_rate,
            self.fee_config.default_slippage,
            min_roi=mb.min_roi,
        )

        # 8. Mispricing edge + EV + ROI
        if poly is not None and poly.status == "ACTIVE" and ask is not None:
            _, _, eff = compute_effective_cost(
                ask, self.fee_config.fee_rate, self.fee_config.default_slippage
            )
            ev = p_model - eff
            roi = ev / max(eff, 1e-9)
            edge_ok = (
                p_model >= mb.min_model_prob
                and p_model >= mb.min_cost_multiplier * eff
                and ev >= mb.min_ev - 1e-9
                and roi >= mb.min_roi - 1e-9
                and (p_max is not None and ask <= p_max + 1e-9)
            )
            edge_str = (
                f"P={p_model * 100:.1f}% vs {mb.min_cost_multiplier:.2f}*c="
                f"{mb.min_cost_multiplier * eff * 100:.1f}%, EV={ev:+.3f}, ROI={roi*100:+.1f}%"
            )
        else:
            edge_ok = False
            edge_str = "CLOB không ACTIVE"

        checks.append(
            GateCheck(
                name="mode_b_edge_ev",
                passed=edge_ok,
                actual=edge_str,
                required=f"P >= {mb.min_model_prob * 100:.0f}%, EV >= +{mb.min_ev:.2f}, ROI >= {mb.min_roi*100:.0f}%",
                reason_vi=(
                    f"Định giá rẻ vượt trội (EV dương, P_max ${p_max:.2f})"
                    if edge_ok and p_max
                    else "Biên an toàn (EV/ROI) kèo đảo chiều chưa đủ"
                ),
                reason_en=(
                    f"Mispricing edge confirmed (P_max=${p_max:.2f})"
                    if edge_ok and p_max
                    else "Insufficient mispricing EV/ROI for reversal"
                ),
            )
        )

        all_passed = all(c.passed for c in checks)
        return all_passed, direction, p_model, ask, p_max, checks

    def build_post_round_signal(
        self,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: Optional[PolymarketSnapshot],
        pattern_scan: Optional[PatternScanResult],
        trading_agents: Optional[TradingAgentsEvaluation] = None,
        post_round_enabled: bool = True,
        intra_counter_trend_enabled: bool = True,
    ) -> PostRoundSignalSummary:
        """Build M2-calibrated @5:00 & @3:00 counter-trend summary fused with TradingAgents council."""
        if pattern_scan is None or not pattern_scan.is_valid:
            return PostRoundSignalSummary(
                epoch=fv.epoch,
                tau_sec=round(float(fv.tau_sec), 1),
                enabled=post_round_enabled,
                action="WAIT",
                direction="NONE",
                action_label_vi="ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)",
                rule_id="INSUFFICIENT_HISTORY",
                rule_name_vi="Chưa đủ dữ liệu nến lịch sử để quét @5:00",
                explanation_vi="Chưa đủ nến 1m/5m khép kín để kích hoạt phân tích @5:00 & ngược xu thế.",
            )

        rec = pattern_scan.post_round_rec
        ta_rating = trading_agents.rating if trading_agents else None
        ta_action = trading_agents.trader_action if trading_agents else None
        ta_bvb = trading_agents.bull_vs_bear_score if trading_agents else 0.0
        triggers = list(rec.triggers_vi)
        counters = list(rec.counter_factors_vi)

        # Case 1: Intra-round @3:00 cheap counter-trend setup takes precedence inside 140..210s window
        intra_pat = next(
            (p for p in pattern_scan.patterns if p.id == "INTRA_B3_VWAP_WICK_tau180"),
            None,
        )
        if intra_counter_trend_enabled and intra_pat is not None and 140.0 <= fv.tau_sec <= 210.0:
            stats = R4_ELIGIBLE_RULE_STATS["INTRA_B3_VWAP_WICK_tau180"]
            ask, _, _ = self._get_quote_for_dir(poly, intra_pat.direction)
            ask_ok = ask is not None and ask <= 0.28 + 1e-9
            intra_action: Literal["ENTER_UP", "ENTER_DOWN", "WAIT"] = (
                ("ENTER_UP" if intra_pat.direction == "UP" else "ENTER_DOWN")
                if ask_ok
                else "WAIT"
            )
            intra_label = (
                "VÀO TĂNG ĐẦU PHIÊN"
                if intra_action == "ENTER_UP"
                else (
                    "VÀO GIẢM ĐẦU PHIÊN (NGƯỢC XU THẾ)"
                    if intra_action == "ENTER_DOWN"
                    else "ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)"
                )
            )
            if ask is None:
                counters.insert(
                    0,
                    "Polymarket CLOB chưa ACTIVE (chưa xác thực được giá share <= $0.28 cho INTRA_B3_VWAP_WICK_tau180) -> giữ WAIT.",
                )
            elif not ask_ok:
                counters.insert(
                    0,
                    f"Giá share ${ask:.2f} > $0.28 (vượt trần mua rẻ M2 cho INTRA_B3_VWAP_WICK_tau180) -> giữ WAIT.",
                )
            triggers.insert(0, f"[INTRA_B3_VWAP_WICK_tau180 • M2 @3:00] {intra_pat.explanation_vi}")
            if getattr(fv, "market_regime", "normal") == "cascade":
                intra_action = "WAIT"
                intra_label = "ĐỨNG NGOÀI @3:00 (CHẶN THÁC THANH LÝ CASCADE)"
                counters.insert(0, "Regime Classifier phát hiện CASCADE -> chặn bắt đảo chiều ngược nến.")
            ct_pmax = float(stats.get("max_share_ask") or 0.28)
            ct_implied = round(ask, 4) if ask is not None else None
            ct_edge = round(float(stats["holdout_wr"]) - ask, 4) if ask is not None else None
            return PostRoundSignalSummary(
                epoch=fv.epoch,
                tau_sec=round(float(fv.tau_sec), 1),
                enabled=intra_counter_trend_enabled,
                action=intra_action,
                direction=intra_pat.direction if intra_action != "WAIT" else "NONE",
                action_label_vi=intra_label,
                rule_id=intra_pat.id,
                rule_name_vi=intra_pat.name_vi,
                confidence=round(float(stats["holdout_wr"]), 4),
                holdout_ev_verified=True,
                r4_gated=False,
                auto_signal_eligible=True,
                holdout_wr=stats["holdout_wr"],
                holdout_ci_low=stats["holdout_ci_low"],
                holdout_ci_high=stats["holdout_ci_high"],
                holdout_ev_post_fee=stats["holdout_ev_post_fee"],
                holdout_sample_n=stats["holdout_sample_n"],
                holdout_caveat_vi=stats["caveat_vi"],
                poly_ask=ask,
                p_max=ct_pmax,
                min_payout_multiplier=implied_prob_to_payout_multiplier(ct_pmax),
                min_net_payout_ratio=implied_prob_to_net_payout_ratio(ct_pmax),
                implied_binance_prob=ct_implied,
                true_edge=ct_edge,
                trading_agents_rating=ta_rating,
                trading_agents_action=ta_action,
                bull_vs_bear_score=ta_bvb,
                triggers_vi=triggers[:6],
                counter_factors_vi=counters[:5],
                explanation_vi=(
                    f"@3:00 Ngược xu thế [{intra_pat.id}]: {intra_pat.explanation_vi} | "
                    f"Holdout A 31.25% (EV +13.41¢), Poly +3s <=28¢ 30.0% (N=10, EV +19.89¢). {stats['caveat_vi']}"
                ),
            )

        # Case 2: M2-verified @5:00 rule active (B3_VWAP240_Z2.0_S2.0_REV or D4_LOGIT_CONF_56)
        if post_round_enabled and rec.auto_signal_eligible and rec.direction in ("UP", "DOWN"):
            ask, _, _ = self._get_quote_for_dir(poly, rec.direction)
            conf = float(rec.confidence)
            action: Literal["ENTER_UP", "ENTER_DOWN", "WAIT"] = (
                "ENTER_UP" if rec.direction == "UP" else "ENTER_DOWN"
            )
            action_label = rec.action_label_vi
            expl = rec.explanation_vi

            if trading_agents is not None:
                ta_opposes = (
                    (rec.direction == "UP" and ta_rating in ("Sell", "Underweight"))
                    or (rec.direction == "DOWN" and ta_rating in ("Buy", "Overweight"))
                )
                if trading_agents.intervention_action == "DELAY_VETO" and abs(fv.z_dist) < 0.35 and rec.rule_id != "B3_VWAP240_Z2.0_S2.0_REV":
                    action = "WAIT"
                    action_label = "ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)"
                    counters.insert(
                        0,
                        f"[TradingAgents VETO] Hội đồng ({ta_rating}) cảnh báo vùng nhiễu sát Strike -> tạm lọc lệnh {rec.rule_id}.",
                    )
                    expl = f"ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU): {rec.rule_id} bị Hội đồng TradingAgents trì hoãn do vùng nhiễu sát Strike ({trading_agents.explanation_vi})."
                elif ta_opposes and abs(ta_bvb) >= 2.0:
                    counters.insert(
                        0,
                        f"[TradingAgents CẢNH BÁO] Hội đồng nghiêng ngược chiều ({ta_rating}, Bull-Bear={ta_bvb:+.1f}).",
                    )
                    conf = max(0.51, conf - 0.03)
                elif (
                    (rec.direction == "UP" and ta_rating in ("Buy", "Overweight"))
                    or (rec.direction == "DOWN" and ta_rating in ("Sell", "Underweight"))
                ):
                    conf = min(0.85, conf + max(0.0, float(trading_agents.confidence_adj)))
                    triggers.insert(
                        0,
                        f"[TradingAgents ĐỒNG THUẬN] {ta_rating} / Trader {ta_action} (Bull-Bear={ta_bvb:+.1f}).",
                    )

            if ask is not None and ask > 0.56:
                counters.insert(
                    0,
                    f"Giá Polymarket hiện tại ${ask:.2f} > $0.56 (cao hơn vùng tối ưu M2) -> cân nhắc chờ nhịp lùi hoặc bỏ qua.",
                )

            pr_pmax = compute_max_share_price(
                model_prob=conf,
                min_ev=0.02,
                p_mode_cap=0.56,
                fee_rate=self.fee_config.fee_rate,
                slippage=self.fee_config.default_slippage,
            ) or 0.52
            pr_implied = round(ask, 4) if ask is not None else 0.52
            pr_edge = round(conf - pr_implied, 4)
            return PostRoundSignalSummary(
                epoch=fv.epoch,
                tau_sec=round(float(fv.tau_sec), 1),
                enabled=post_round_enabled,
                action=action,
                direction=rec.direction if action != "WAIT" else "NONE",
                action_label_vi=action_label,
                rule_id=rec.rule_id,
                rule_name_vi=rec.rule_name_vi,
                confidence=round(conf, 4),
                holdout_ev_verified=rec.holdout_ev_verified,
                r4_gated=rec.r4_gated,
                auto_signal_eligible=rec.auto_signal_eligible,
                holdout_wr=rec.holdout_wr,
                holdout_ci_low=rec.holdout_ci_low,
                holdout_ci_high=rec.holdout_ci_high,
                holdout_ev_post_fee=rec.holdout_ev_post_fee,
                holdout_sample_n=rec.holdout_sample_n,
                holdout_caveat_vi=rec.holdout_caveat_vi,
                poly_ask=ask,
                p_max=pr_pmax,
                min_payout_multiplier=implied_prob_to_payout_multiplier(pr_pmax),
                min_net_payout_ratio=implied_prob_to_net_payout_ratio(pr_pmax),
                implied_binance_prob=pr_implied,
                true_edge=pr_edge,
                trading_agents_rating=ta_rating,
                trading_agents_action=ta_action,
                bull_vs_bear_score=ta_bvb,
                triggers_vi=triggers[:6],
                counter_factors_vi=counters[:5],
                explanation_vi=expl,
            )

        # Case 3: Default WAIT (all Family A & 9 unverified generalized rules remain R4-gated)
        return PostRoundSignalSummary(
            epoch=fv.epoch,
            tau_sec=round(float(fv.tau_sec), 1),
            enabled=post_round_enabled,
            action="WAIT",
            direction="NONE",
            action_label_vi="ĐỨNG NGOÀI ĐẦU PHIÊN (LỌC BẪY NHIỄU)",
            rule_id=rec.rule_id,
            rule_name_vi=rec.rule_name_vi,
            confidence=round(float(rec.confidence), 4),
            holdout_ev_verified=False,
            r4_gated=True,
            auto_signal_eligible=False,
            holdout_caveat_vi=rec.holdout_caveat_vi,
            trading_agents_rating=ta_rating,
            trading_agents_action=ta_action,
            bull_vs_bear_score=ta_bvb,
            triggers_vi=triggers[:5],
            counter_factors_vi=counters[:5],
            explanation_vi=rec.explanation_vi,
        )

    def build_early_4m30_signal(
        self,
        fv: FeatureVector,
        scan: Optional["Early4m30ScanResult"],
        trading_agents: Optional[TradingAgentsEvaluation] = None,
        early_enabled: bool = True,
        eligible_rules: Optional[Sequence[str]] = None,
        rule_stats: Optional[dict[str, dict[str, Any]]] = None,
        poly: Optional[PolymarketSnapshot] = None,
    ) -> Early4m30Signal:
        """Priority @4p–3p30s 5m entry: ONLY Holdout-verified (R4 ENABLE_ONLY_ELIGIBLE) sniper setups may ENTER."""
        eligible = [str(r) for r in (eligible_rules or ())] if early_enabled else []
        eligible_set = set(eligible)
        stats_map = rule_stats or {}
        ta_rating = trading_agents.rating if trading_agents is not None else None
        ta_action = trading_agents.trader_action if trading_agents is not None else None
        ta_interv = trading_agents.intervention_action if trading_agents is not None else None

        if scan is None or not bool(getattr(scan, "is_valid", False)):
            return Early4m30Signal(
                epoch=fv.epoch,
                tau_sec=round(float(fv.tau_sec), 1),
                enabled=early_enabled,
                eligible_rules=eligible,
                trading_agents_rating=ta_rating,
                trading_agents_action=ta_action,
                trading_agents_intervention=ta_interv,
                action_label_vi="CHỜ DỮ LIỆU @4P–3P30S",
                explanation_vi=(
                    str(getattr(scan, "lock_reason_vi", "") or "")
                    or "Chưa đủ nến 1m đã đóng để quét kèo sớm @4p–3p30s."
                ),
            )

        in_window = bool(scan.in_window)
        base = dict(
            epoch=fv.epoch,
            tau_sec=round(float(fv.tau_sec), 1),
            in_window=in_window,
            enabled=early_enabled,
            lock_verdict=str(scan.lock_verdict),
            lock_direction=scan.lock_direction,
            p_up_4m30=float(scan.p_up_4m30),
            confidence_4m30=float(scan.confidence_4m30),
            p_max=scan.p_max_4m30,
            min_payout_multiplier=implied_prob_to_payout_multiplier(scan.p_max_4m30),
            min_net_payout_ratio=implied_prob_to_net_payout_ratio(scan.p_max_4m30),
            poly_ask=scan.poly_ask_4m30,
            implied_binance_prob=scan.poly_ask_4m30,
            true_edge=(
                round(float(scan.confidence_4m30) - float(scan.poly_ask_4m30), 4)
                if scan.poly_ask_4m30 is not None
                else None
            ),
            eligible_rules=eligible,
            trading_agents_rating=ta_rating,
            trading_agents_action=ta_action,
            trading_agents_intervention=ta_interv,
            veto_reasons_vi=list(scan.veto_reasons_vi)[:5],
        )

        triggered = [s for s in scan.setups if s.triggered and s.structural_match]
        chosen = next((s for s in triggered if s.setup_id in eligible_set), None)
        if chosen is None or not in_window:
            gated = triggered[0] if triggered else scan.best_setup
            if gated is not None and in_window:
                label = "THEO DÕI @4P–3P30S (R4 KHÓA — CHƯA ĐẠT HOLDOUT EV>0)"
                expl = (
                    f"[{gated.setup_id}] {gated.explanation_vi} | Setup chưa nằm trong danh sách R4 "
                    f"ENABLE_ONLY_ELIGIBLE (Holdout + Poly CLOB EV>0) -> chỉ hiển thị, KHÔNG báo vào kèo."
                )
            elif in_window:
                label = "ĐỨNG NGOÀI @4P–3P30S (LỌC BẪY NHIỄU)"
                expl = scan.lock_reason_vi or "Chưa có setup @4p–3p30s đạt chuẩn."
            else:
                label = "CHỜ MỐC 4P–3P30S"
                expl = scan.lock_reason_vi or "Ngoài cửa sổ @4p–3p30s."
            return Early4m30Signal(
                **base,
                action="WAIT",
                direction="NONE",
                action_label_vi=label,
                setup_id=gated.setup_id if gated is not None else "NONE",
                setup_name_vi=gated.name_vi if gated is not None else "",
                model_prob=gated.model_prob if gated is not None else None,
                expected_value=gated.expected_value if gated is not None else None,
                holdout_ev_verified=False,
                r4_gated=True,
                auto_signal_eligible=False,
                explanation_vi=expl,
            )

        st = stats_map.get(chosen.setup_id, {})
        direction: Literal["UP", "DOWN"] = chosen.direction
        ta_opposes = (
            trading_agents is not None
            and trading_agents.direction in ("UP", "DOWN")
            and trading_agents.direction != direction
            and abs(float(trading_agents.bull_vs_bear_score)) >= 2.2
        )
        ta_delay = (
            trading_agents is not None
            and trading_agents.intervention_action == "DELAY_VETO"
        )
        diag = getattr(scan, "diagnostics", None)
        diag_flags = list(getattr(diag, "failure_flags", ()) or ())
        diag_gap = float(getattr(diag, "strike_gap_usd", 0.0) or 0.0)
        basis_veto = ("STRIKE_BASIS_GAP_HIGH" in diag_flags) or (diag_gap > 0.50)
        exec_guards = evaluate_early_4m30_execution_guards(
            epoch=fv.epoch,
            direction=direction,
            p_up_eff=float(scan.p_up_4m30),
            fv=fv,
            poly=poly,
        )
        fut_taker_veto = bool(exec_guards["fut_taker_trap_veto"])
        poly_clob_veto = bool(exec_guards["poly_clob_veto"])
        ta_confirmed = bool(
            trading_agents is not None
            and trading_agents.available
            and trading_agents.direction == direction
            and trading_agents.intervention_action in ("CONFIRM", "COUNTER_TREND")
        )
        dir_vi = "TĂNG" if direction == "UP" else "GIẢM"
        stats_kwargs = dict(
            holdout_wr=st.get("holdout_wr"),
            holdout_ci_low=st.get("holdout_ci_low"),
            holdout_ci_high=st.get("holdout_ci_high"),
            holdout_ev_post_fee=st.get("holdout_ev_post_fee"),
            holdout_sample_n=st.get("holdout_sample_n"),
        )
        if ta_opposes or ta_delay or basis_veto or fut_taker_veto or poly_clob_veto:
            if basis_veto:
                reason = f"[Basis Divergence VETO] Lệch Strike Binance–Chainlink ${diag_gap:.2f} (> $0.50) — chặn {chosen.setup_id}."
            elif fut_taker_veto or poly_clob_veto:
                reason = "[Bẫy nhiễu @4p–3p30 VETO] " + " | ".join(exec_guards["veto_reasons_vi"])
            elif trading_agents is not None:
                reason = (
                    f"[TradingAgents VETO] Hội đồng {ta_rating}/{ta_interv} "
                    f"(Bull-Bear={float(trading_agents.bull_vs_bear_score):+.1f}) phản đối {chosen.setup_id}."
                )
            else:
                reason = "TradingAgents VETO"
            return Early4m30Signal(
                **base,
                action="WAIT",
                direction="NONE",
                action_label_vi="ĐỨNG NGOÀI @4P–3P30S (TRADINGAGENTS VETO)",
                setup_id=chosen.setup_id,
                setup_name_vi=chosen.name_vi,
                model_prob=chosen.model_prob,
                expected_value=chosen.expected_value,
                holdout_ev_verified=True,
                r4_gated=False,
                auto_signal_eligible=True,
                trading_agents_confirmed=False,
                explanation_vi=f"{reason} | {chosen.explanation_vi}",
                **stats_kwargs,
            )

        return Early4m30Signal(
            **base,
            action="ENTER_UP" if direction == "UP" else "ENTER_DOWN",
            direction=direction,
            action_label_vi=f"VÀO {dir_vi} @4P–3P30S (ƯU TIÊN)",
            setup_id=chosen.setup_id,
            setup_name_vi=chosen.name_vi,
            model_prob=chosen.model_prob,
            expected_value=chosen.expected_value,
            holdout_ev_verified=True,
            r4_gated=False,
            auto_signal_eligible=True,
            trading_agents_confirmed=ta_confirmed,
            explanation_vi=(
                f"KÈO SỚM 4P–3P30S [{chosen.setup_id}] VÀO {dir_vi}: {chosen.explanation_vi}"
                + (f" | TradingAgents đồng thuận ({ta_rating}/{ta_interv})." if ta_confirmed else "")
            ),
            **stats_kwargs,
        )

    def evaluate(
        self,
        fv: FeatureVector,
        probs: ProbEstimate,
        poly: Optional[PolymarketSnapshot] = None,
        risk_state: Optional[RiskState] = None,
        profile_name: Literal["ULTRA_STRICT", "STANDARD"] = "ULTRA_STRICT",
        live_orderbook_available: bool = True,
        live_lead_lag_available: Optional[bool] = None,
        mode_a_enabled: bool = True,
        mode_b_enabled: bool = True,
        mode_c_enabled: bool = True,
        holdout_warnings: Optional[list[str]] = None,
    ) -> SignalDecision:
        cfg = PROFILES[profile_name]
        cand_dir: Literal["UP", "DOWN"] = _ai_direction(fv, probs)
        warnings_list = list(holdout_warnings or [])

        if not fv.is_valid:
            return SignalDecision(
                epoch=fv.epoch,
                ts_ms=fv.ts_ms,
                profile=profile_name,
                action="WAIT",
                mode="NONE",
                grade="WAIT",
                direction="NONE",
                candidate_direction=cand_dir,
                model_prob=0.5,
                summary_vi="CHỜ DỮ LIỆU NẾN — Chưa đủ nến lịch sử để tính tín hiệu",
                summary_en="WAIT FOR DATA — Insufficient causal candle history",
                holdout_warnings=warnings_list,
                gate_checks=[
                    GateCheck(
                        name="data_valid",
                        passed=False,
                        actual="insufficient bars",
                        required=">= 15 1m bars",
                        reason_vi="Chưa đủ dữ liệu nến 1m tối thiểu",
                        reason_en="Insufficient 1m bars",
                    )
                ],
            )

        # Evaluate Mode A first
        a_ok, a_dir, a_prob, a_ask, a_pmax, a_checks = self._evaluate_mode_a(
            fv,
            probs,
            poly,
            cfg,
            live_orderbook_available=live_orderbook_available,
            mode_enabled=mode_a_enabled,
        )
        if a_ok and a_ask is not None:
            fee, slip, eff = compute_effective_cost(
                a_ask, self.fee_config.fee_rate, self.fee_config.default_slippage
            )
            ev = round(a_prob - eff, 4)
            mult = round(1.0 / eff, 2) if eff > 0 else None
            grade: Literal["A+", "A"] = "A+" if profile_name == "ULTRA_STRICT" else "A"
            dir_vi = "TĂNG (UP)" if a_dir == "UP" else "GIẢM (DOWN)"
            return SignalDecision(
                epoch=fv.epoch,
                ts_ms=fv.ts_ms,
                profile=profile_name,
                action="BUY_UP" if a_dir == "UP" else "BUY_DOWN",
                mode="MODE_A_SNIPER",
                grade=grade,
                direction=a_dir,
                candidate_direction=a_dir,
                model_prob=round(a_prob, 4),
                target_share_ask=a_ask,
                max_share_price=a_pmax,
                fee_per_share=fee,
                slippage_buffer=slip,
                effective_cost=eff,
                expected_value=ev,
                break_even_prob=round(eff, 4),
                potential_multiplier=mult,
                min_payout_multiplier=implied_prob_to_payout_multiplier(a_pmax),
                min_net_payout_ratio=implied_prob_to_net_payout_ratio(a_pmax),
                implied_binance_prob=a_ask,
                true_edge=ev,
                summary_vi=f"KÈO {grade} SNIPER: VÀO {dir_vi} | XS {a_prob*100:.1f}% | Giá tối đa ${a_pmax:.2f}",
                summary_en=f"{grade} SNIPER: BUY {a_dir} | P={a_prob*100:.1f}% | P_max=${a_pmax:.2f}",
                holdout_warnings=warnings_list,
                gate_checks=a_checks,
            )

        # Evaluate Mode C (Early 4:00–3:30) next
        c_ok, c_dir, c_prob, c_ask, c_pmax, c_checks = self._evaluate_mode_c(
            fv,
            probs,
            poly,
            cfg,
            live_orderbook_available=live_orderbook_available,
            mode_enabled=mode_c_enabled,
        )
        if c_ok and c_ask is not None:
            fee, slip, eff = compute_effective_cost(
                c_ask, self.fee_config.fee_rate, self.fee_config.default_slippage
            )
            ev = round(c_prob - eff, 4)
            mult = round(1.0 / eff, 2) if eff > 0 else None
            grade_c: Literal["A+", "A"] = "A+" if profile_name == "ULTRA_STRICT" else "A"
            dir_vi = "TĂNG (UP)" if c_dir == "UP" else "GIẢM (DOWN)"
            return SignalDecision(
                epoch=fv.epoch,
                ts_ms=fv.ts_ms,
                profile=profile_name,
                action="BUY_UP" if c_dir == "UP" else "BUY_DOWN",
                mode="MODE_C_EARLY",
                grade=grade_c,
                direction=c_dir,
                candidate_direction=c_dir,
                model_prob=round(c_prob, 4),
                target_share_ask=c_ask,
                max_share_price=c_pmax,
                fee_per_share=fee,
                slippage_buffer=slip,
                effective_cost=eff,
                expected_value=ev,
                break_even_prob=round(eff, 4),
                potential_multiplier=mult,
                min_payout_multiplier=implied_prob_to_payout_multiplier(c_pmax),
                min_net_payout_ratio=implied_prob_to_net_payout_ratio(c_pmax),
                implied_binance_prob=c_ask,
                true_edge=ev,
                summary_vi=f"KÈO SỚM 4P–3P30 ({grade_c}): VÀO {dir_vi} | XS {c_prob*100:.1f}% | Giá tối đa ${c_pmax:.2f}",
                summary_en=f"EARLY 4:00–3:30 ({grade_c}): BUY {c_dir} | P={c_prob*100:.1f}% | P_max=${c_pmax:.2f}",
                holdout_warnings=warnings_list,
                gate_checks=c_checks,
            )

        # Evaluate Mode B next
        b_ok, b_dir, b_prob, b_ask, b_pmax, b_checks = self._evaluate_mode_b(
            fv,
            probs,
            poly,
            cfg,
            live_orderbook_available=live_orderbook_available,
            live_lead_lag_available=live_lead_lag_available,
            mode_enabled=mode_b_enabled,
        )
        if b_ok and b_ask is not None:
            fee, slip, eff = compute_effective_cost(
                b_ask, self.fee_config.fee_rate, self.fee_config.default_slippage
            )
            ev = round(b_prob - eff, 4)
            mult = round(1.0 / eff, 2) if eff > 0 else None
            grade_b: Literal["A+", "A"] = "A+" if profile_name == "ULTRA_STRICT" else "A"
            dir_vi = "TĂNG (UP)" if b_dir == "UP" else "GIẢM (DOWN)"
            return SignalDecision(
                epoch=fv.epoch,
                ts_ms=fv.ts_ms,
                profile=profile_name,
                action="BUY_UP" if b_dir == "UP" else "BUY_DOWN",
                mode="MODE_B_REVERSAL",
                grade=grade_b,
                direction=b_dir,
                candidate_direction=b_dir,
                model_prob=round(b_prob, 4),
                target_share_ask=b_ask,
                max_share_price=b_pmax,
                fee_per_share=fee,
                slippage_buffer=slip,
                effective_cost=eff,
                expected_value=ev,
                break_even_prob=round(eff, 4),
                potential_multiplier=mult,
                min_payout_multiplier=implied_prob_to_payout_multiplier(b_pmax),
                min_net_payout_ratio=implied_prob_to_net_payout_ratio(b_pmax),
                implied_binance_prob=b_ask,
                true_edge=ev,
                summary_vi=f"CẢNH BÁO ĐẢO CHIỀU GIÁ RẺ x{mult:.1f}: VÀO {dir_vi} @ ${b_ask:.2f} (Tối đa ${b_pmax:.2f})",
                summary_en=f"CHEAP REVERSAL x{mult:.1f}: BUY {b_dir} @ ${b_ask:.2f} (P_max=${b_pmax:.2f})",
                holdout_warnings=warnings_list,
                gate_checks=b_checks,
            )

        # Neither Mode A nor Mode B passed -> NO TRADE / WAIT with full checklist
        failed_a = [c.reason_vi for c in a_checks if not c.passed]
        top_reasons_vi = "; ".join(failed_a[:2]) if failed_a else "Chưa đạt đủ tiêu chuẩn"
        failed_a_en = [c.reason_en for c in a_checks if not c.passed]
        top_reasons_en = "; ".join(failed_a_en[:2]) if failed_a_en else "Criteria not met"

        return SignalDecision(
            epoch=fv.epoch,
            ts_ms=fv.ts_ms,
            profile=profile_name,
            action="WAIT",
            mode="NONE",
            grade="WAIT",
            direction="NONE",
            candidate_direction=a_dir,
            model_prob=round(a_prob, 4),
            target_share_ask=a_ask,
            max_share_price=a_pmax,
            summary_vi=f"KHÔNG VÀO LỆNH (WAIT) — {top_reasons_vi}",
            summary_en=f"NO TRADE / WAIT — {top_reasons_en}",
            holdout_warnings=warnings_list,
            gate_checks=a_checks + c_checks + b_checks,
        )
