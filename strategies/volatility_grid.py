"""Volatility grid — spacing tracks current ATR each bar, wider in high-vol periods."""

from __future__ import annotations

import pandas as pd

from strategies.base import GridStrategy, StrategyResult, run_grid

ATR_COL = "atr_14"
ATR_MULT = 1.0


class VolatilityGrid(GridStrategy):
    name = "volatility_grid"

    def run(
        self,
        df: pd.DataFrame,
        ticker: str,
        capital: float,
        n_grids: int,
        atr_multiplier: float = ATR_MULT,
        **kwargs,
    ) -> StrategyResult:
        # Spacing updates every bar to reflect current volatility regime.
        dynamic_spacing = df[ATR_COL] * atr_multiplier

        m = run_grid(df, capital, n_grids, spacing=dynamic_spacing)

        return StrategyResult(
            name=self.name,
            ticker=ticker,
            params={
                "atr_multiplier": atr_multiplier,
                "n_grids": n_grids,
                "avg_spacing": round(float(dynamic_spacing.mean()), 4),
                "vol_regime": "dynamic",
            },
            **m,
        )
