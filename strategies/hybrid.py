"""Hybrid grid — combines three layers of signal filtering:

1. Dynamic ATR spacing (like VolatilityGrid)
2. Trend filter: inactive during strong EMA divergence (like TrendFilterGrid)
3. RSI gate: buy only when RSI is oversold, sell only when overbought

This reduces trade frequency but significantly improves trade quality by
only entering mean-reversion positions at extreme RSI levels in sideways markets.
"""

from __future__ import annotations

import pandas as pd

from strategies.base import GridStrategy, StrategyResult, run_grid

ATR_COL = "atr_14"
ATR_MULT = 1.2
RSI_COL = "rsi_14"
DEFAULT_RSI_BUY = 40    # only buy when RSI < this
DEFAULT_RSI_SELL = 60   # only sell when RSI > this
DEFAULT_TREND_THRESH = 0.025


class HybridGrid(GridStrategy):
    name = "hybrid"

    def run(
        self,
        df: pd.DataFrame,
        ticker: str,
        capital: float,
        n_grids: int,
        atr_multiplier: float = ATR_MULT,
        rsi_buy: float = DEFAULT_RSI_BUY,
        rsi_sell: float = DEFAULT_RSI_SELL,
        trend_threshold: float = DEFAULT_TREND_THRESH,
        **kwargs,
    ) -> StrategyResult:
        # Layer 1: dynamic spacing tracks current volatility
        dynamic_spacing = df[ATR_COL] * atr_multiplier

        # Layer 2: trend filter — pause when EMA spread exceeds threshold
        ema_spread = (df["ema_20"] - df["ema_50"]).abs() / df["close"]
        active = ema_spread < trend_threshold

        # Layer 3: RSI-gated entries/exits
        rsi = df[RSI_COL]
        buy_filter = rsi < rsi_buy
        sell_filter = rsi > rsi_sell

        active_pct = active.mean() * 100
        buy_opp_pct = (buy_filter & active).mean() * 100
        sell_opp_pct = (sell_filter & active).mean() * 100

        m = run_grid(
            df, capital, n_grids,
            spacing=dynamic_spacing,
            active=active,
            buy_filter=buy_filter,
            sell_filter=sell_filter,
        )

        return StrategyResult(
            name=self.name,
            ticker=ticker,
            params={
                "atr_multiplier": atr_multiplier,
                "n_grids": n_grids,
                "rsi_buy_threshold": rsi_buy,
                "rsi_sell_threshold": rsi_sell,
                "trend_threshold": trend_threshold,
                "active_pct": round(active_pct, 1),
                "buy_opportunity_pct": round(buy_opp_pct, 1),
                "sell_opportunity_pct": round(sell_opp_pct, 1),
            },
            **m,
        )
