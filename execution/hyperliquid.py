"""
Hyperliquid live grid bot.

Uses the hybrid strategy parameters from configs/*.json to place and manage
limit orders on any Hyperliquid perpetual market.

Dry-run mode (default) simulates everything without sending real orders.
Pass dry_run=False only after thorough testing on testnet.
"""

from __future__ import annotations

import logging
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from indicators.calc import compute_all, compute_grid_levels
from execution.grid_manager import GridLevel, GridManager

log = logging.getLogger("hl-grid-bot")
console = Console()


# ── Price / size rounding helpers (Hyperliquid rules) ─────────────────────────

def _round_price(price: float) -> float:
    """Round to 5 significant figures (Hyperliquid price precision)."""
    if price == 0:
        return 0.0
    magnitude = math.floor(math.log10(abs(price)))
    factor = 10 ** (4 - magnitude)
    return round(price * factor) / factor


def _round_size(qty: float, sz_decimals: int) -> float:
    return round(qty, sz_decimals)


# ── Bot ───────────────────────────────────────────────────────────────────────

class HyperliquidBot:
    """
    Live grid bot for a single Hyperliquid perp market.

    Parameters
    ----------
    config : dict
        Loaded from configs/<ticker>_optimized.json.
        Required keys: ticker, capital, n_grids, atr_multiplier,
                       rsi_buy, rsi_sell, trend_threshold.
    private_key : str
        Ethereum private key (hex, with or without 0x prefix).
        Ignored in dry_run mode.
    mainnet : bool
        True = mainnet (real money). False = testnet (default).
    dry_run : bool
        True = log actions without sending orders (default).
    poll_interval : int
        Seconds between loop iterations.
    candle_lookback_days : int
        How many days of daily candles to fetch for indicator warmup.
    """

    def __init__(
        self,
        config: dict,
        private_key: str = "",
        mainnet: bool = False,
        dry_run: bool = True,
        poll_interval: int = 60,
        candle_lookback_days: int = 120,
    ) -> None:
        self.ticker    = config["ticker"]
        self.capital   = float(config["capital"])
        self.n_grids   = int(config["n_grids"])
        self.atr_mult  = float(config["atr_multiplier"])
        self.rsi_buy   = float(config.get("rsi_buy", 50))
        self.rsi_sell  = float(config.get("rsi_sell", 75))
        self.trend_thr = float(config.get("trend_threshold", 0.12))
        self.dry_run   = dry_run
        self.poll_interval        = poll_interval
        self.candle_lookback_days = candle_lookback_days

        self._grid: Optional[GridManager] = None
        self._df: Optional[pd.DataFrame] = None
        self._sz_decimals: int = 2
        self._spacing: float = 0.0
        self._iteration: int = 0
        self._start_time = datetime.now(timezone.utc)

        # Connect to Hyperliquid
        from hyperliquid.utils import constants
        from hyperliquid.info import Info

        api_url = constants.MAINNET_API_URL if mainnet else constants.TESTNET_API_URL
        self.info = Info(api_url, skip_ws=True)

        self.exchange = None
        self.wallet_address = "0x" + "0" * 40  # dummy for dry-run

        if not dry_run:
            import eth_account
            from hyperliquid.exchange import Exchange
            account = eth_account.Account.from_key(
                private_key if private_key.startswith("0x") else "0x" + private_key
            )
            self.wallet_address = account.address
            self.exchange = Exchange(account, api_url)

        env = "MAINNET" if mainnet else "TESTNET"
        mode = "DRY-RUN" if dry_run else "LIVE"
        console.print(Panel(
            f"ticker=[cyan]{self.ticker}[/]  capital=[green]${self.capital:,.2f}[/]  "
            f"n_grids=[yellow]{self.n_grids}[/]  atr_mult=[yellow]{self.atr_mult}[/]\n"
            f"rsi_buy=[yellow]{self.rsi_buy}[/]  rsi_sell=[yellow]{self.rsi_sell}[/]  "
            f"trend_thr=[yellow]{self.trend_thr}[/]\n"
            f"mode=[bold {'red' if not dry_run else 'green'}]{mode}[/]  env=[dim]{env}[/]",
            title="[bold cyan]Hyperliquid Grid Bot[/]",
            border_style="cyan",
        ))

    # ── Setup ──────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """Validate ticker, fetch candles, compute indicators, init grid."""
        mids = self.info.all_mids()
        if self.ticker not in mids:
            available = [k for k in sorted(mids) if not k.startswith("@")][:20]
            raise RuntimeError(
                f"'{self.ticker}' is not listed on Hyperliquid.\n"
                f"First 20 available perps: {available}\n"
                f"Tip: run the optimizer on a listed ticker (e.g. SOL, ETH, BTC)."
            )

        # Asset metadata (size precision)
        meta = self.info.meta()
        asset = next((a for a in meta["universe"] if a["name"] == self.ticker), None)
        if asset:
            self._sz_decimals = asset.get("szDecimals", 2)

        console.print(f"\n[bold]Setting up {self.ticker}[/] (szDecimals={self._sz_decimals})…")

        # Fetch candles and compute indicators
        self._refresh_indicators()
        current_price = float(mids[self.ticker])

        last = self._df.iloc[-1]
        self._spacing = float(last["atr_14"]) * self.atr_mult
        qty = _round_size((self.capital / self.n_grids) / current_price, self._sz_decimals)
        if qty <= 0:
            raise RuntimeError(
                f"Computed qty per level is 0. "
                f"Increase capital (current: ${self.capital}) or reduce n_grids ({self.n_grids})."
            )

        prices = compute_grid_levels(current_price, float(last["atr_14"]), self.n_grids, self.atr_mult)
        self._grid = GridManager(prices, qty, current_price)

        console.print(
            f"  Price:    [cyan]{current_price:.4f}[/]\n"
            f"  ATR:      {last['atr_14']:.4f}   spacing: {self._spacing:.4f}\n"
            f"  Qty/lvl:  {qty}\n"
            f"  Range:    {self._grid.min_price:.4f} – {self._grid.max_price:.4f}\n"
            f"  Levels:   {len(self._grid.levels)}"
        )

        if not self.dry_run:
            self.exchange.update_leverage(leverage=1, coin=self.ticker, is_cross=True)
            console.print("  Leverage set to 1×")

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Start the bot loop. Ctrl-C to stop gracefully."""
        console.print("\n[bold green]Bot started.[/] Press Ctrl-C to stop.\n")
        try:
            while True:
                try:
                    self._iterate()
                except Exception as exc:
                    log.error("Loop error: %s", exc, exc_info=True)
                    console.print(f"[red]Loop error:[/] {exc}")
                time.sleep(self.poll_interval)
        except KeyboardInterrupt:
            console.print("\n[yellow]Shutting down…[/]")
            self._log_state(final=True)

    def _iterate(self) -> None:
        self._iteration += 1
        self._refresh_indicators()

        mids = self.info.all_mids()
        price = float(mids[self.ticker])
        last  = self._df.iloc[-1]

        # Hybrid filter signals
        rsi        = float(last["rsi_14"])
        ema_spread = abs(float(last["ema_20"]) - float(last["ema_50"])) / price
        is_active  = ema_spread < self.trend_thr
        can_buy    = is_active and rsi < self.rsi_buy
        can_sell   = is_active and rsi > self.rsi_sell

        # Sync filled orders
        if not self.dry_run:
            self._sync_fills()

        # Extend grid if price outside range
        if price < self._grid.min_price:
            new = self._grid.extend_below(self._spacing)
            if new:
                console.print(f"  [dim]Extended grid below: +{len(new)} buy levels[/]")
        elif price > self._grid.max_price:
            new = self._grid.extend_above(self._spacing)
            if new:
                console.print(f"  [dim]Extended grid above: +{len(new)} sell levels[/]")

        # Place orders
        placed_buys = placed_sells = 0
        if can_buy:
            placed_buys = self._place_side("buy", price)
        if can_sell:
            placed_sells = self._place_side("sell", price)

        self._log_state(price, rsi, ema_spread, is_active, can_buy, can_sell,
                        placed_buys, placed_sells)

    # ── Indicator fetch ────────────────────────────────────────────────────────

    def _refresh_indicators(self) -> None:
        """Fetch Hyperliquid candles and recompute all indicators."""
        end_ms   = int(time.time() * 1000)
        start_ms = end_ms - self.candle_lookback_days * 24 * 3600 * 1000

        raw = self.info.candles_snapshot(self.ticker, "1d", start_ms, end_ms)
        if not raw:
            raise RuntimeError(f"No candles returned for {self.ticker}")

        df = pd.DataFrame([{
            "open":   float(c["o"]),
            "high":   float(c["h"]),
            "low":    float(c["l"]),
            "close":  float(c["c"]),
            "volume": float(c["v"]),
        } for c in raw], index=pd.to_datetime([c["t"] for c in raw], unit="ms"))

        df.index = df.index.tz_localize(None)
        self._df = compute_all(df.dropna())

        if len(self._df) < 5:
            raise RuntimeError(
                f"Only {len(self._df)} bars after indicator warmup. "
                f"Increase candle_lookback_days (currently {self.candle_lookback_days})."
            )

    # ── Order placement ────────────────────────────────────────────────────────

    def _place_side(self, side: str, current_price: float) -> int:
        """Place limit orders for all idle levels on the given side. Returns count placed."""
        placed = 0
        is_buy = side == "buy"

        for lv in self._grid.idle(side):
            # Skip levels that are on the wrong side of current price
            if is_buy  and lv.price >= current_price:
                continue
            if not is_buy and lv.price <= current_price:
                continue

            cloid = str(uuid.uuid4())[:8]
            px    = _round_price(lv.price)

            if self.dry_run:
                fake_oid = hash(cloid) % 10**9
                self._grid.mark_placed(lv.price, fake_oid, cloid)
                log.info("[DRY] place %s limit  qty=%s  px=%s  oid=%s", side, lv.qty, px, fake_oid)
            else:
                result = self.exchange.order(
                    self.ticker,
                    is_buy,
                    lv.qty,
                    px,
                    {"limit": {"tif": "Gtc"}},
                    reduce_only=False,
                    cloid=cloid,
                )
                if result.get("status") == "ok":
                    oid = result["response"]["data"]["statuses"][0].get("resting", {}).get("oid", 0)
                    self._grid.mark_placed(lv.price, oid, cloid)
                else:
                    log.warning("Order rejected: %s", result)
                    continue

            placed += 1

        return placed

    # ── Fill sync (live only) ──────────────────────────────────────────────────

    def _sync_fills(self) -> None:
        """Query open orders and detect fills."""
        open_orders = self.info.open_orders(self.wallet_address)
        open_oids   = {o["oid"] for o in open_orders if o.get("coin") == self.ticker}
        filled      = self._grid.sync_open_orders(open_oids)
        for lv in filled:
            log.info("FILL detected: %s %s @ %s", lv.side, lv.qty, lv.price)

    # ── Rich state display ────────────────────────────────────────────────────

    def _log_state(
        self,
        price: float = 0.0,
        rsi: float = 0.0,
        ema_spread: float = 0.0,
        is_active: bool = False,
        can_buy: bool = False,
        can_sell: bool = False,
        placed_buys: int = 0,
        placed_sells: int = 0,
        final: bool = False,
    ) -> None:
        ts      = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        runtime = datetime.now(timezone.utc) - self._start_time
        summary = self._grid.summary() if self._grid else {}

        t = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
        t.add_column("key",   style="dim",  min_width=18)
        t.add_column("value", style="bold", min_width=16)
        t.add_column("key2",  style="dim",  min_width=18)
        t.add_column("val2",  style="bold")

        t.add_row("Iteration",     str(self._iteration),
                  "Runtime",       str(runtime).split(".")[0])
        t.add_row("Price",         f"[cyan]{price:.4f}[/]",
                  "Inventory",     f"{summary.get('inventory', 0):.4f} {self.ticker}")
        t.add_row("RSI",           f"{'[green]' if can_buy else '[yellow]'}{rsi:.1f}[/]",
                  "EMA spread",    f"{'[green]' if is_active else '[red]'}{ema_spread:.4f}[/]")
        t.add_row("Grid active",   "[green]yes[/]" if is_active else "[red]no[/]",
                  "Can buy/sell",  f"{'[green]B[/]' if can_buy else '[dim]B[/]'} "
                                   f"{'[green]S[/]' if can_sell else '[dim]S[/]'}")
        t.add_row("Levels total",  str(summary.get("levels", 0)),
                  "Range",         summary.get("range", "–"))
        t.add_row("Placed",        str(summary.get("placed", 0)),
                  "Filled",        str(summary.get("filled", 0)))
        if placed_buys or placed_sells:
            t.add_row("Orders placed", f"[green]+{placed_buys}B  +{placed_sells}S[/]", "", "")

        title = f"[bold]{'FINAL ' if final else ''}{'[dim]DRY-RUN[/] ' if self.dry_run else ''}{self.ticker} grid  {ts}[/]"
        console.print(Panel(t, title=title, border_style="green" if not final else "yellow"))
