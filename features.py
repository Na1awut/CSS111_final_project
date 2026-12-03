from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

EPS = 1e-9

FEATURE_COLUMNS: list[str] = [
    # Multi-EMA Trend (stationary distance, alignment spread, slope)
    "close_ema5_dist",
    "close_ema10_dist",
    "close_ema20_dist",
    "close_ema50_dist",
    "close_ema200_dist",
    "ema5_20_spread",
    "ema20_50_spread",
    "ema50_200_spread",
    "ema20_slope_5",
    # Momentum & Returns
    "rsi_7",
    "rsi_14",
    "rsi_14_delta3",
    "macd_hist_norm",
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    # Trend Strength (Wilder ADX / DI)
    "adx_14",
    "plus_di_14",
    "minus_di_14",
    # Volatility
    "atr_pct_14",
    "bb_pct_b",
    "bb_width",
    # Volume
    "rel_vol_20",
    "obv_slope_10",
]


def _safe_div(num: pd.Series, denom: pd.Series, fill: float = 0.0) -> pd.Series:
    denom_safe = denom.where(denom.abs() > EPS, np.nan)
    res = num / denom_safe
    return res.replace([np.inf, -np.inf], np.nan).fillna(fill)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder_smooth(gain, period)
    avg_loss = _wilder_smooth(loss, period)
    denom = avg_gain + avg_loss
    rsi = 100.0 * avg_gain / denom.where(denom > EPS, np.nan)
    # Flat price (avg_gain == 0 and avg_loss == 0) -> neutral 50.0
    rsi = rsi.where(denom > EPS, 50.0)
    return rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return _wilder_smooth(tr, period)


def _adx_di(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)

    atr = _atr(high, low, close, period)
    atr_safe = atr.where(atr > EPS, np.nan)

    plus_di = 100.0 * _wilder_smooth(plus_dm, period) / atr_safe
    minus_di = 100.0 * _wilder_smooth(minus_dm, period) / atr_safe
    plus_di = plus_di.fillna(0.0).where(atr.notna(), np.nan)
    minus_di = minus_di.fillna(0.0).where(atr.notna(), np.nan)

    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.where(di_sum > EPS, np.nan)
    dx = dx.fillna(0.0).where(atr.notna(), np.nan)
    adx = _wilder_smooth(dx, period)
    return adx, plus_di, minus_di


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute stationary technical features strictly causally for a single symbol OHLCV DataFrame.

    Returns a copy of `df` with all `FEATURE_COLUMNS` appended.
    """
    out = df.copy()
    if out.empty:
        for col in FEATURE_COLUMNS:
            out[col] = pd.Series(dtype="float64")
        return out

    close = out["Close"].astype("float64")
    high = out["High"].astype("float64")
    low = out["Low"].astype("float64")
    volume = out["Volume"].astype("float64")

    # 1. Multi-EMA Trend
    ema5 = _ema(close, 5)
    ema10 = _ema(close, 10)
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    ema200 = _ema(close, 200)

    out["close_ema5_dist"] = _safe_div(close - ema5, ema5, fill=np.nan)
    out["close_ema10_dist"] = _safe_div(close - ema10, ema10, fill=np.nan)
    out["close_ema20_dist"] = _safe_div(close - ema20, ema20, fill=np.nan)
    out["close_ema50_dist"] = _safe_div(close - ema50, ema50, fill=np.nan)
    out["close_ema200_dist"] = _safe_div(close - ema200, ema200, fill=np.nan)

    out["ema5_20_spread"] = _safe_div(ema5 - ema20, ema20, fill=np.nan)
    out["ema20_50_spread"] = _safe_div(ema20 - ema50, ema50, fill=np.nan)
    out["ema50_200_spread"] = _safe_div(ema50 - ema200, ema200, fill=np.nan)
    out["ema20_slope_5"] = _safe_div(ema20 - ema20.shift(5), ema20.shift(5), fill=np.nan)

    # 2. Momentum & Returns
    out["rsi_7"] = _rsi(close, 7)
    out["rsi_14"] = _rsi(close, 14)
    out["rsi_14_delta3"] = out["rsi_14"] - out["rsi_14"].shift(3)

    ema12 = _ema(close, 12)
    ema26 = _ema(close, 26)
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist_norm"] = _safe_div(macd - macd_signal, close, fill=np.nan)

    for lag in (1, 3, 5, 10, 20):
        out[f"ret_{lag}d"] = _safe_div(close - close.shift(lag), close.shift(lag), fill=np.nan)

    # 3. Trend Strength (ADX / DI)
    adx, plus_di, minus_di = _adx_di(high, low, close, period=14)
    out["adx_14"] = adx
    out["plus_di_14"] = plus_di
    out["minus_di_14"] = minus_di

    # 4. Volatility (ATR%, Bollinger %B & Width)
    atr14 = _atr(high, low, close, period=14)
    out["atr_pct_14"] = _safe_div(atr14, close, fill=np.nan)

    bb_mid = close.rolling(window=20, min_periods=20).mean()
    bb_std = close.rolling(window=20, min_periods=20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_span = bb_upper - bb_lower
    # Flat price -> bb_span == 0 -> neutral 0.5 for %B and 0.0 for width
    bb_pct_b = (close - bb_lower) / bb_span.where(bb_span > EPS, np.nan)
    out["bb_pct_b"] = bb_pct_b.where(bb_span > EPS, 0.5).where(bb_mid.notna(), np.nan)
    out["bb_width"] = _safe_div(bb_span, bb_mid, fill=0.0).where(bb_mid.notna(), np.nan)

    # 5. Volume (Relative Volume & Normalized OBV Slope)
    vol_sma20 = volume.rolling(window=20, min_periods=20).mean()
    rel_vol = volume / vol_sma20.where(vol_sma20 > EPS, np.nan)
    out["rel_vol_20"] = rel_vol.where(vol_sma20 > EPS, 0.0).where(vol_sma20.notna(), np.nan)

    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume).cumsum()
    obv_delta10 = obv - obv.shift(10)
    vol_sum10 = volume.rolling(window=10, min_periods=10).sum()
    obv_slope = obv_delta10 / vol_sum10.where(vol_sum10 > EPS, np.nan)
    out["obv_slope_10"] = obv_slope.where(vol_sum10 > EPS, 0.0).where(vol_sum10.notna(), np.nan)

    # Ensure no +/-inf slips through anywhere
    for col in FEATURE_COLUMNS:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)

    return out


def compute_features_from_bars(bars: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Convert `handler.get_historical_data()` list of dicts into DataFrame and compute features."""
    if not bars:
        empty = pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Volume"])
        return compute_features(empty)
    df = pd.DataFrame(list(bars))
    if "Date" not in df.columns and "Timestamp" in df.columns:
        df["Date"] = df["Timestamp"]
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
    return compute_features(df)


def compute_features_multi_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """Compute features independently per symbol (no cross-symbol bleed)."""
    parts = [
        compute_features(grp.sort_values("Date").reset_index(drop=True))
        for _, grp in df.groupby("Symbol", sort=True)
    ]
    return pd.concat(parts, ignore_index=True)
