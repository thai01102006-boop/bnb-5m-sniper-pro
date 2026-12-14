# BNBUSDT Retrain & Blind Holdout Report
- Generated: `2026-12-14T09:43:00.235832+00:00` (elapsed `248.79s`)
- Data: `45` days BNBUSDT 1m (`12898` 5m rounds) -> Train `7738` | 60m Purge | Val `1934` | 60m Purge | Blind Holdout `3204`

## Model 1 — `ProbabilityModel` (`bayes-multifeed-t5-v4-bnb`)
- Promoted: `True`
- Holdout Before (BTC): Overall Brier `0.159901`, WR `75.69%`, @4:00 Brier `0.216971` WR `65.11%`
- Holdout After (BNB):  Overall Brier `0.159864`, WR `75.90%`, @4:00 Brier `0.217023` WR `65.39%`

## Model 2 — `EARLY_4M30` (`@4:00` L2 Logistic)
- Promoted: `False` (Best C on Val: `0.002`)
- Holdout M2 Before (BTC): Brier `0.216427`, WR `64.83%` | 60-70%: `62.98%` (n=1040) | >=70%: `77.74%` (n=1114)
- Holdout M2 After (BNB):  Brier `0.217429`, WR `64.76%` | 60-70%: `64.41%` (n=1048) | >=70%: `76.34%` (n=1158)
- Blended 0.6*M2+0.4*M1 Before: Brier `0.216393`, WR `65.20%`, 60-70% `63.07%` vs >=70% `77.87%`
- Blended 0.6*M2+0.4*M1 After:  Brier `0.216416`, WR `65.11%`, 60-70% `63.21%` (n=1022) vs >=70% `77.37%` (n=1140)

## Model 3 — `D5_BINANCE_SELECTIVE` (`@5:00`)
- Promoted: `True` (Best C=`0.05`, Val Thr=`0.55`)
- Holdout Before (BTC): Brier `0.25001`, n=`261`, Spot WR `54.02%` (CI_lo `48.0%`, EV `-0.0133`), Index WR `52.49%`
- Holdout After (BNB):  Brier `0.249783`, n=`436`, Spot WR `53.90%` (CI_lo `49.2%`, EV `-0.0145`), Index WR `54.59%`

## `B3_VWAP240_Z2.0_S2.0_REV` Holdout Audit
- n=`0`, Spot WR `0.00%` (CI_lo `0.0%`, EV `+0.0000`), Index WR `0.00%`
