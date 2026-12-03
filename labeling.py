from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_MAP: dict[int, str] = {
    0: "Down",
    1: "Sideways",
    2: "Up",
}


def create_trend_labels(
    df: pd.DataFrame,
    horizon: int,
    atr_mult: float = 0.5,
    min_threshold: float = 0.005,
) -> pd.DataFrame:
    """Create 3-class volatility-adjusted future trend labels for a single symbol.

    Classes:
      0 = Down     (fwd_ret < -threshold)
      1 = Sideways (-threshold <= fwd_ret <= threshold)
      2 = Up       (fwd_ret > threshold)
    Trailing `horizon` rows receive NaN so no future data is ever fabricated.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if "Close" not in df.columns or "atr_pct_14" not in df.columns:
        raise ValueError("DataFrame must contain 'Close' and 'atr_pct_14' columns")

    out = df.copy()
    close = out["Close"].astype("float64")
    fwd_close = close.shift(-horizon)
    fwd_ret = (fwd_close - close) / close

    thresh = np.maximum(atr_mult * out["atr_pct_14"].astype("float64"), min_threshold)

    target = pd.Series(np.nan, index=out.index, dtype="float64")
    valid = fwd_ret.notna() & thresh.notna()
    target.loc[valid] = 1.0  # Sideways default
    target.loc[valid & (fwd_ret > thresh)] = 2.0  # Up
    target.loc[valid & (fwd_ret < -thresh)] = 0.0  # Down

    out[f"fwd_ret_{horizon}d"] = fwd_ret
    out[f"target_{horizon}d"] = target
    return out


def create_trend_labels_multi_symbol(
    df: pd.DataFrame,
    horizon: int,
    atr_mult: float = 0.5,
    min_threshold: float = 0.005,
) -> pd.DataFrame:
    """Apply `create_trend_labels` independently per symbol to prevent cross-stock shifting."""
    parts = [
        create_trend_labels(
            grp.sort_values("Date").reset_index(drop=True),
            horizon=horizon,
            atr_mult=atr_mult,
            min_threshold=min_threshold,
        )
        for _, grp in df.groupby("Symbol", sort=True)
    ]
    return pd.concat(parts, ignore_index=True)
