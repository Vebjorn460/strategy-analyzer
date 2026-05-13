"""Grid level state tracking for the live Hyperliquid bot."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class GridLevel:
    price: float
    qty: float
    side: str           # "buy" | "sell"
    order_id: Optional[int] = None
    cloid: Optional[str] = None
    status: str = "idle"  # idle | placed | filled

    def __repr__(self) -> str:
        return f"GridLevel({self.side:4} {self.qty:.4f} @ {self.price:.4f}  [{self.status}])"


class GridManager:
    """
    Tracks all grid levels and their live order state.

    Design invariant: levels are never removed. When price exits the current
    range, new levels are added on the appropriate side. Existing placed orders
    are never cancelled — they either fill naturally or persist.
    """

    def __init__(self, prices: List[float], qty_per_level: float, current_price: float):
        self.qty = qty_per_level
        self.levels: List[GridLevel] = []
        self._add_levels(prices, current_price)

    # ── Level management ───────────────────────────────────────────────────────

    def _add_levels(self, prices: List[float], current_price: float) -> None:
        for p in sorted(prices):
            side = "buy" if p < current_price else "sell"
            self.levels.append(GridLevel(price=p, qty=self.qty, side=side))

    def extend_below(self, spacing: float, n: int = 3) -> List[GridLevel]:
        """Add n new buy levels below the current lowest level."""
        new: List[GridLevel] = []
        base = self.min_price
        for i in range(1, n + 1):
            p = round(base - i * spacing, 6)
            if p > 0 and not self._exists(p):
                lvl = GridLevel(price=p, qty=self.qty, side="buy")
                self.levels.append(lvl)
                new.append(lvl)
        return new

    def extend_above(self, spacing: float, n: int = 3) -> List[GridLevel]:
        """Add n new sell levels above the current highest level."""
        new: List[GridLevel] = []
        base = self.max_price
        for i in range(1, n + 1):
            p = round(base + i * spacing, 6)
            if not self._exists(p):
                lvl = GridLevel(price=p, qty=self.qty, side="sell")
                self.levels.append(lvl)
                new.append(lvl)
        return new

    def _exists(self, price: float, tol: float = 0.01) -> bool:
        return any(abs(lv.price - price) < tol for lv in self.levels)

    # ── Order state sync ───────────────────────────────────────────────────────

    def mark_placed(self, price: float, order_id: int, cloid: str) -> None:
        lv = self._find(price)
        if lv and lv.status == "idle":
            lv.status = "placed"
            lv.order_id = order_id
            lv.cloid = cloid

    def sync_open_orders(self, open_oids: set) -> List[GridLevel]:
        """
        Compare placed levels against current open order IDs.
        Returns levels whose orders are no longer open (filled or cancelled).
        """
        disappeared = []
        for lv in self.levels:
            if lv.status == "placed" and lv.order_id not in open_oids:
                lv.status = "filled"
                disappeared.append(lv)
        return disappeared

    def _find(self, price: float, tol: float = 0.02) -> Optional[GridLevel]:
        return next((lv for lv in self.levels if abs(lv.price - price) < tol), None)

    # ── Queries ────────────────────────────────────────────────────────────────

    def idle(self, side: str) -> List[GridLevel]:
        return [lv for lv in self.levels if lv.side == side and lv.status == "idle"]

    @property
    def min_price(self) -> float:
        return min(lv.price for lv in self.levels)

    @property
    def max_price(self) -> float:
        return max(lv.price for lv in self.levels)

    @property
    def filled_count(self) -> int:
        return sum(1 for lv in self.levels if lv.status == "filled")

    @property
    def placed_count(self) -> int:
        return sum(1 for lv in self.levels if lv.status == "placed")

    @property
    def inventory(self) -> float:
        """Approximate net long from filled buy levels not yet matched by a sell."""
        bought = sum(lv.qty for lv in self.levels if lv.status == "filled" and lv.side == "buy")
        sold   = sum(lv.qty for lv in self.levels if lv.status == "filled" and lv.side == "sell")
        return max(0.0, bought - sold)

    def summary(self) -> dict:
        return {
            "levels":   len(self.levels),
            "placed":   self.placed_count,
            "filled":   self.filled_count,
            "idle":     len([lv for lv in self.levels if lv.status == "idle"]),
            "range":    f"{self.min_price:.4f} – {self.max_price:.4f}",
            "inventory": round(self.inventory, 6),
        }
