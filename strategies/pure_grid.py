"""Pure grid — equidistant ATR-based levels, no indicator filters, always active."""

from __future__ import annotations

import pandas as pd

from strategies.base import GridStrategy, StrategyResult, run_grid

ATR_COL = "atr_14"
ATR_MULT = 1.0


class PureGrid(GridStrategy):
    name = "pure_grid"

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

        m = run_grid(df, capital, n_grids, spacing=spacing)

        return StrategyResult(
            name=self.name,
            ticker=ticker,
            params={
                "atr_multiplier": atr_multiplier,
                "n_grids": n_grids,
                "spacing": round(spacing, 4),
                "initial_atr": round(initial_atr, 4),
            },
            **m,
        )
