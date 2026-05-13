"""Abstract base class and core grid simulation engine shared by all strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from indicators.calc import compute_grid_levels


@dataclass
class StrategyResult:
    name: str
    ticker: str
    pnl_pct: float = 0.0
    n_trades: int = 0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    params: Dict[str, Any] = field(default_factory=dict)


class GridStrategy(ABC):
    name: str = "base"

    @abstractmethod
    def run(
        self,
        df: pd.DataFrame,
        ticker: str,
        capital: float,
        n_grids: int,
        **kwargs,
    ) -> StrategyResult:
        pass


# ── Shared simulation helpers ──────────────────────────────────────────────────

def _spacing_at(spacing: Union[float, pd.Series], i: int) -> float:
    if isinstance(spacing, pd.Series):
        return max(float(spacing.iloc[i]), 1e-8)
    return max(float(spacing), 1e-8)


def _extend_levels(
    levels: list,
    close: float,
    sp: float,
    extend_dir: int,  # +1 up only, -1 down only, 0 both
    max_add: int = 5,
) -> list:
    """Extend grid range without removing existing levels."""
    ls = list(levels)

    if extend_dir <= 0:  # add below
        added = 0
        while close < ls[0] and added < max_add:
            new_l = ls[0] - sp
            if new_l <= 0:
                break
            ls.insert(0, new_l)
            added += 1

    if extend_dir >= 0:  # add above
        added = 0
        while close > ls[-1] and added < max_add:
            ls.append(ls[-1] + sp)
            added += 1

    return ls


def _metrics(equity: List[float], capital: float, trades: List[dict]) -> dict:
    eq = np.array(equity, dtype=float)
    pnl_pct = (eq[-1] - capital) / capital * 100

    returns = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1.0)
    sharpe = 0.0
    if len(returns) > 1 and returns.std() > 1e-10:
        sharpe = float(returns.mean() / returns.std() * np.sqrt(252))

    peak = np.maximum.accumulate(eq)
    drawdown = (peak - eq) / np.where(peak != 0, peak, 1.0)
    max_dd = float(drawdown.max()) * 100

    wins = sum(1 for t in trades if t["pnl"] > 0)
    n = len(trades)
    win_rate = (wins / n * 100) if n > 0 else 0.0

    return {
        "pnl_pct": float(pnl_pct),
        "n_trades": n,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
    }


def run_grid(
    df: pd.DataFrame,
    capital: float,
    n_grids: int,
    spacing: Union[float, pd.Series],
    active: Optional[pd.Series] = None,
    buy_filter: Optional[pd.Series] = None,
    sell_filter: Optional[pd.Series] = None,
    extend_dir: Union[int, pd.Series] = 0,
) -> dict:
    """
    Core grid backtest loop used by every strategy.

    spacing      – fixed float or per-bar Series (dynamic ATR)
    active       – bool Series; False bars skip all trading
    buy_filter   – additional per-bar condition on top of active
    sell_filter  – additional per-bar condition on top of active
    extend_dir   – +1=extend up only, -1=down only, 0=both, or per-bar Series
    """
    closes = df["close"].values
    n = len(closes)
    if n < 2:
        return {"pnl_pct": 0.0, "n_trades": 0, "sharpe": 0.0, "max_drawdown": 0.0, "win_rate": 0.0}

    sp0 = _spacing_at(spacing, 0)
    levels = sorted(compute_grid_levels(closes[0], sp0, n_grids, atr_multiplier=1.0))

    qty = (capital / n_grids) / closes[0]
    cash = capital
    inventory = 0.0
    buy_queue: deque = deque()
    trades: List[dict] = []
    equity = [capital]

    for i in range(1, n):
        close = closes[i]
        prev = closes[i - 1]

        is_active = True if active is None else bool(active.iloc[i])
        can_buy = True if buy_filter is None else bool(buy_filter.iloc[i])
        can_sell = True if sell_filter is None else bool(sell_filter.iloc[i])
        edir = int(extend_dir.iloc[i]) if isinstance(extend_dir, pd.Series) else int(extend_dir)

        if is_active:
            going_down = close < prev
            lo, hi = (close, prev) if going_down else (prev, close)

            for level in levels:
                if lo < level <= hi:
                    if going_down and can_buy:
                        cost = qty * level
                        if cash >= cost:
                            cash -= cost
                            inventory += qty
                            buy_queue.append(level)
                    elif not going_down and can_sell and inventory >= qty and buy_queue:
                        buy_price = buy_queue.popleft()
                        cash += qty * level
                        inventory -= qty
                        trades.append({"pnl": (level - buy_price) * qty})

            sp = _spacing_at(spacing, i)
            levels = _extend_levels(levels, close, sp, edir)

        equity.append(cash + inventory * close)

    return _metrics(equity, capital, trades)
