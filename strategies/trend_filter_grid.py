"""Trend-filter grid — only trades when the market is ranging (not trending).

Active condition: RSI is between rsi_low and rsi_high AND the EMA20/EMA50
spread (as a fraction of price) is below trend_threshold.
When a strong trend is detected the grid pauses; existing positions are kept.
"""

from __future__ import annotations

import pandas as pd

from strategies.base import GridStrategy, StrategyResult, run_grid

ATR_COL = "atr_14"
ATR_MULT = 1.0
RSI_COL = "rsi_14"
DEFAULT_RSI_LOW = 35
DEFAULT_RSI_HIGH = 65
DEFAULT_TREND_THRESH = 0.02  # EMA spread > 2% of price → trending


class TrendFilterGrid(GridStrategy):
    name = "trend_filter_grid"

    def run(
        self,
        df: pd.DataFrame,
        ticker: str,
        capital: float,
        n_grids: int,
        atr_multiplier: float = ATR_MULT,
        rsi_low: float = DEFAULT_RSI_LOW,
        rsi_high: float = DEFAULT_RSI_HIGH,
        trend_threshold: float = DEFAULT_TREND_THRESH,
        **kwargs,
    ) -> StrategyResult:
        initial_atr = float(df[ATR_COL].iloc[0])
        spacing = initial_atr * atr_multiplier

        rsi = df[RSI_COL]
        ema_spread = (df["ema_20"] - df["ema_50"]).abs() / df["close"]

        # Grid is active only when market is sideways
        active = (rsi >= rsi_low) & (rsi <= rsi_high) & (ema_spread < trend_threshold)
        active_pct = active.mean() * 100

        m = run_grid(df, capital, n_grids, spacing=spacing, active=active)

        return StrategyResult(
            name=self.name,
            ticker=ticker,
            params={
                "atr_multiplier": atr_multiplier,
                "n_grids": n_grids,
                "spacing": round(spacing, 4),
                "rsi_low": rsi_low,
                "rsi_high": rsi_high,
                "trend_threshold": trend_threshold,
                "active_pct": round(active_pct, 1),
            },
            **m,
        )
