"""Momentum grid — grid extends preferentially in the EMA20/EMA50 trend direction.

When EMA20 > EMA50 (bullish): new levels are added only above the current range.
When EMA20 < EMA50 (bearish): new levels are added only below the current range.
This lets the grid follow momentum without cancelling existing filled orders.
"""

from __future__ import annotations

import pandas as pd

from strategies.base import GridStrategy, StrategyResult, run_grid

ATR_COL = "atr_14"
ATR_MULT = 1.0


class MomentumGrid(GridStrategy):
    name = "momentum_grid"

    def run(
        self,
        df: pd.DataFrame,
        ticker: str,
        capital: float,
        n_grids: int,
        atr_multiplier: float = ATR_MULT,
        **kwargs,
    ) -> StrategyResult:
        initial_atr = float(df[ATR_COL].iloc[0])
        spacing = initial_atr * atr_multiplier

        # +1 = extend upward only (bullish), -1 = extend downward only (bearish), 0 = neutral
        trend = df["ema_20"] - df["ema_50"]
        extend_dir = trend.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0)).astype(int)

        m = run_grid(df, capital, n_grids, spacing=spacing, extend_dir=extend_dir)

        bullish_pct = (extend_dir > 0).mean() * 100
        return StrategyResult(
            name=self.name,
            ticker=ticker,
            params={
                "atr_multiplier": atr_multiplier,
                "n_grids": n_grids,
                "spacing": round(spacing, 4),
                "ema_fast": 20,
                "ema_slow": 50,
                "bullish_bars_pct": round(bullish_pct, 1),
            },
            **m,
        )
