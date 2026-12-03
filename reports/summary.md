# SET50 Trend Prediction (LightGBM Model 1) — Evaluation Summary

- **Universe:** 49 SET50 stocks (`marketInfo/daily_history/`)
- **Features:** 26 stationary indicators (Multi-EMA 5/10/20/50/200, RSI 7/14, MACD, ADX/DI, ATR%, Bollinger %B/Width, Relative Volume, OBV Slope)
- **Validation:** 5-Fold Purged Expanding-Window Walk-Forward CV (embargo = horizon days, zero lookahead)
- **Train Cutoff:** `<= 2026-08-31` | **Unseen Exam Holdout:** `> 2026-08-31`

## 1. Classification Performance (3-Class: Down / Sideways / Up)

| Model | Split | Rows | Accuracy | Balanced Acc | Macro F1 | LogLoss |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **1D (Next Day)** | Walk-Forward OOF | 13865 | 0.3894 | 0.3430 | 0.3338 | 1.0804 |
| **1D (Next Day)** | Unseen Holdout | 2158 | 0.3554 | 0.3442 | 0.3213 | 1.1079 |
| **5D (Next Week)** | Walk-Forward OOF | 13865 | 0.3370 | 0.3416 | 0.3210 | 1.0952 |
| **5D (Next Week)** | Unseen Holdout | 1966 | 0.3408 | 0.3344 | 0.3226 | 1.0967 |

## 2. High-Confidence Directional Signals (OOF, `p >= 0.40`)

- **1D:** Up signals = `1569` (precision `0.2224`, avg fwd ret `0.152%`) | Down signals = `1800` (precision `0.2022`, avg fwd ret `0.107%`)
- **5D:** Up signals = `490` (precision `0.3429`, avg fwd ret `1.628%`) | Down signals = `481` (precision `0.2744`, avg fwd ret `-0.587%`)

## 3. Out-of-Fold Weekly Top-5 Signal Backtest (5D)

- **Rebalance Weeks:** 62
- **LGBM Top-5 Cumulative Return (net of 0.16% fee):** `37.34%`
- **SET50 Equal-Weight Benchmark Return:** `38.32%`

## 4. Top 5 Most Important Features (Gain)

- **1D:** `plus_di_14`, `rel_vol_20`, `atr_pct_14`, `adx_14`, `ret_1d`
- **5D:** `atr_pct_14`, `ema50_200_spread`, `bb_width`, `adx_14`, `macd_hist_norm`

## 5. Generated Charts

- `walk_forward_scores.png`
- `confusion_matrix_1d.png` & `confusion_matrix_5d.png`
- `feature_importance_1d.png` & `feature_importance_5d.png`
- `signal_backtest_5d.png`