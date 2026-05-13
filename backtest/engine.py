"""Backtest orchestrator and walk-forward parameter optimizer."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
from rich.progress import Progress, SpinnerColumn, BarColumn, TaskProgressColumn, TextColumn

from data.fetcher import fetch_ohlcv
from indicators.calc import compute_all
from strategies.base import StrategyResult
from strategies.pure_grid import PureGrid
from strategies.volatility_grid import VolatilityGrid
from strategies.momentum_grid import MomentumGrid
from strategies.trend_filter_grid import TrendFilterGrid
from strategies.hybrid import HybridGrid

_STRATEGIES = [PureGrid(), VolatilityGrid(), MomentumGrid(), TrendFilterGrid(), HybridGrid()]
_STRATEGY_MAP = {s.name: s for s in _STRATEGIES}

DEFAULT_PARAM_GRID: Dict[str, list] = {
    "atr_multiplier":    [0.8, 1.0, 1.2, 1.5, 2.0],
    "rsi_buy":           [25, 30, 35, 40, 45, 50],
    "rsi_sell":          [60, 65, 70, 75],
    "n_grids":           [8, 10, 12, 15],
    "trend_threshold":   [0.025, 0.05, 0.08, 0.12],
}


# ── Regular backtest ───────────────────────────────────────────────────────────

def run_all(
    enriched_data: Dict[str, pd.DataFrame],
    capital: float,
    n_grids: int,
) -> List[StrategyResult]:
    """Run every strategy on every ticker. Returns a flat list of StrategyResult."""
    results: List[StrategyResult] = []
    for ticker, df in enriched_data.items():
        for strategy in _STRATEGIES:
            try:
                result = strategy.run(df, ticker=ticker, capital=capital, n_grids=n_grids)
            except Exception as exc:
                result = StrategyResult(
                    name=strategy.name, ticker=ticker, params={"error": str(exc)}
                )
            results.append(result)
    return results


# ── Optimizer ─────────────────────────────────────────────────────────────────

@dataclass
class OptimResult:
    params: Dict
    is_sharpe: float
    oos_sharpe: float
    is_pnl: float
    oos_pnl: float
    is_drawdown: float
    oos_drawdown: float
    is_trades: int
    oos_trades: int
    is_win_rate: float
    oos_win_rate: float
    score: float = field(init=False)

    def __post_init__(self) -> None:
        # Penalise large IS→OOS Sharpe divergence (proxy for overfitting).
        divergence = abs(self.is_sharpe - self.oos_sharpe) * 0.3
        self.score = self.oos_sharpe - divergence


def _period_to_days(period: str) -> int:
    if period.endswith("d"):
        return int(period[:-1])
    if period.endswith("mo"):
        return int(period[:-2]) * 30
    if period.endswith("y"):
        return int(period[:-1]) * 365
    return 180


def _bars_for_period(period: str, interval: str = "1d") -> int:
    days = _period_to_days(period)
    bars_per_day = {"1d": 1, "1wk": 0.2, "1h": 6.5, "30m": 13, "15m": 26}.get(interval, 1)
    return max(1, int(days * 5 / 7 * bars_per_day))


def _fetch_period_with_warmup(period: str) -> str:
    """Return a longer yfinance period string that includes EMA50 warmup (~3mo extra)."""
    mapping = {
        "1mo": "4mo", "2mo": "5mo", "3mo": "6mo",
        "6mo": "1y",  "1y":  "2y",  "2y":  "5y",
    }
    return mapping.get(period, "1y")


def optimize(
    ticker: str,
    period: str = "3mo",
    interval: str = "1d",
    capital: float = 1000.0,
    strategy_name: str = "hybrid",
    param_grid: Optional[Dict[str, list]] = None,
    train_frac: float = 2 / 3,
) -> tuple[List[OptimResult], dict]:
    """
    Walk-forward grid-search optimizer.

    Returns (sorted results, split_info) where split_info contains bar counts.

    Warmup handling: fetches a longer period than requested so that EMA50 has
    enough history, then trims to the last `period` worth of bars for evaluation.
    The IS/OOS split is applied only to that trimmed evaluation window.
    """
    if param_grid is None:
        param_grid = DEFAULT_PARAM_GRID

    strategy = _STRATEGY_MAP.get(strategy_name)
    if strategy is None:
        raise ValueError(f"Unknown strategy '{strategy_name}'. Valid: {list(_STRATEGY_MAP)}")

    fetch_period = _fetch_period_with_warmup(period)
    raw = fetch_ohlcv(ticker, period=fetch_period, interval=interval)
    if not raw.success:
        raise RuntimeError(f"Fetch failed for {ticker}: {raw.error}")

    df_full = compute_all(raw.df)

    target_bars = _bars_for_period(period, interval)
    df_eval = df_full.iloc[-target_bars:] if len(df_full) >= target_bars else df_full

    if len(df_eval) < 10:
        raise RuntimeError(
            f"Only {len(df_eval)} bars available after warmup for {ticker} "
            f"({period}/{interval}). Try a longer period or finer interval."
        )

    split_idx = max(5, int(len(df_eval) * train_frac))
    df_is  = df_eval.iloc[:split_idx].copy()
    df_oos = df_eval.iloc[split_idx:].copy()

    split_info = {
        "ticker": ticker,
        "period": period,
        "total_bars": len(df_eval),
        "is_bars": len(df_is),
        "oos_bars": len(df_oos),
        "is_start": str(df_is.index[0].date()),
        "is_end":   str(df_is.index[-1].date()),
        "oos_start": str(df_oos.index[0].date()),
        "oos_end":   str(df_oos.index[-1].date()),
    }

    # Generate valid combinations
    keys = list(param_grid.keys())
    combos = [
        dict(zip(keys, vals))
        for vals in itertools.product(*[param_grid[k] for k in keys])
        if not (
            "rsi_buy" in dict(zip(keys, vals))
            and "rsi_sell" in dict(zip(keys, vals))
            and dict(zip(keys, vals))["rsi_buy"] >= dict(zip(keys, vals))["rsi_sell"]
        )
    ]

    results: List[OptimResult] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        transient=True,
    ) as progress:
        task = progress.add_task(
            f"Optimising {strategy_name} on {ticker} ({len(combos)} combos)…",
            total=len(combos),
        )

        for combo in combos:
            n_grids = combo.get("n_grids", 10)
            extra = {k: v for k, v in combo.items() if k != "n_grids"}

            try:
                r_is  = strategy.run(df_is,  ticker=ticker, capital=capital, n_grids=n_grids, **extra)
                r_oos = strategy.run(df_oos, ticker=ticker, capital=capital, n_grids=n_grids, **extra)
            except Exception:
                progress.advance(task)
                continue

            results.append(OptimResult(
                params=combo,
                is_sharpe=r_is.sharpe,   oos_sharpe=r_oos.sharpe,
                is_pnl=r_is.pnl_pct,     oos_pnl=r_oos.pnl_pct,
                is_drawdown=r_is.max_drawdown, oos_drawdown=r_oos.max_drawdown,
                is_trades=r_is.n_trades,  oos_trades=r_oos.n_trades,
                is_win_rate=r_is.win_rate, oos_win_rate=r_oos.win_rate,
            ))
            progress.advance(task)

    results.sort(key=lambda r: r.score, reverse=True)
    return results, split_info
