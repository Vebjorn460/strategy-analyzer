"""Technical indicator calculations.

All functions accept a pd.DataFrame with lowercase OHLCV columns and
return a new DataFrame with additional indicator columns appended.
No in-place mutation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── ATR ────────────────────────────────────────────────────────────────────────

def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average True Range."""
    out = df.copy()
    prev_close = out["close"].shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    out[f"atr_{period}"] = tr.ewm(alpha=1 / period, adjust=False).mean()
    return out


# ── RSI ────────────────────────────────────────────────────────────────────────

def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Relative Strength Index (Wilder smoothing)."""
    out = df.copy()
    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    return out


# ── EMA ────────────────────────────────────────────────────────────────────────

def add_ema(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Exponential Moving Average on close."""
    out = df.copy()
    out[f"ema_{period}"] = out["close"].ewm(span=period, adjust=False).mean()
    return out


# ── Bollinger Bands ────────────────────────────────────────────────────────────

def add_bollinger(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: mid (SMA), upper, lower, %B, bandwidth."""
    out = df.copy()
    mid = out["close"].rolling(period).mean()
    sigma = out["close"].rolling(period).std(ddof=0)
    upper = mid + std_dev * sigma
    lower = mid - std_dev * sigma
    out["bb_mid"] = mid
    out["bb_upper"] = upper
    out["bb_lower"] = lower
    band_width = upper - lower
    out["bb_pct_b"] = (out["close"] - lower) / band_width.replace(0, np.nan)
    out["bb_width"] = band_width / mid.replace(0, np.nan)
    return out


# ── Volume SMA ────────────────────────────────────────────────────────────────

def add_volume_sma(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Simple moving average of volume + relative volume ratio."""
    out = df.copy()
    vol_sma = out["volume"].rolling(period).mean()
    out[f"vol_sma_{period}"] = vol_sma
    out["rel_volume"] = out["volume"] / vol_sma.replace(0, np.nan)
    return out


# ── Composite: compute all indicators in one call ─────────────────────────────

def compute_all(
    df: pd.DataFrame,
    atr_period: int = 14,
    rsi_period: int = 14,
    bb_period: int = 20,
    bb_std: float = 2.0,
    vol_period: int = 20,
) -> pd.DataFrame:
    """Apply all indicators and return a single enriched DataFrame.

    Drops leading NaN rows that result from the longest lookback window.
    """
    out = df.copy()
    out = add_atr(out, period=atr_period)
    out = add_rsi(out, period=rsi_period)
    out = add_ema(out, period=20)
    out = add_ema(out, period=50)
    out = add_bollinger(out, period=bb_period, std_dev=bb_std)
    out = add_volume_sma(out, period=vol_period)

    # Drop rows where any indicator is still NaN (warm-up phase).
    out = out.dropna()
    return out


# ── Grid-level helper ─────────────────────────────────────────────────────────

def compute_grid_levels(
    price: float,
    atr: float,
    n_grids: int,
    atr_multiplier: float = 1.0,
) -> list[float]:
    """Return n_grids+1 price levels centred on `price` with ATR-based spacing.

    Used by strategy modules to initialise or extend the grid range without
    cancelling existing levels — only new levels outside the current range
    should be added by the caller.
    """
    spacing = atr * atr_multiplier
    half = (n_grids / 2) * spacing
    low = price - half
    levels = [low + i * spacing for i in range(n_grids + 1)]
    return levels
