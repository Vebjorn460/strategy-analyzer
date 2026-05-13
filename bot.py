"""
Hyperliquid grid bot entry point.

Usage:
    # Dry-run (safe default — no real orders)
    python bot.py --config configs/crwv_optimized.json --dry-run

    # Testnet (paper trading with real API calls)
    python bot.py --config configs/sol_optimized.json --testnet

    # Mainnet (REAL MONEY — use only after testnet validation)
    python bot.py --config configs/sol_optimized.json --mainnet

Environment variables (set in .env or shell):
    HL_PRIVATE_KEY   Ethereum private key for signing orders

NOTE: CRWV is a NASDAQ stock and is NOT listed on Hyperliquid.
      Hyperliquid lists crypto perpetuals only (BTC, ETH, SOL, etc.).
      To use this bot, either:
        a) Run the optimizer on a listed ticker:
           python main.py --optimize --ticker SOL --period 3mo
        b) Wait for CRWV to be listed (unlikely — it is an equity).
      The optimized strategy parameters are directly transferable to any
      volatile perp with a similar ATR/price ratio.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler("bot.log"),
        logging.StreamHandler(sys.stdout),
    ],
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hyperliquid grid bot")
    p.add_argument("--config",  required=True, help="Path to optimized config JSON")
    p.add_argument("--ticker",  default=None,
                   help="Override ticker from config (e.g. SOL for CRWV-equivalent)")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",  dest="dry_run",  action="store_true", default=True,
                      help="Simulate orders without sending (default)")
    mode.add_argument("--testnet",  dest="testnet",  action="store_true",
                      help="Send real orders to Hyperliquid testnet")
    mode.add_argument("--mainnet",  dest="mainnet",  action="store_true",
                      help="Send real orders to Hyperliquid MAINNET (real money!)")

    p.add_argument("--poll", type=int, default=60,
                   help="Seconds between loop iterations (default: 60)")
    p.add_argument("--lookback", type=int, default=120,
                   help="Days of candles for indicator warmup (default: 120)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    try:
        with open(args.config) as f:
            config: dict = json.load(f)
    except FileNotFoundError:
        console.print(f"[red]Config not found: {args.config}[/]")
        console.print("Run the optimizer first:  python main.py --optimize --ticker <TICKER>")
        sys.exit(1)

    # Ticker override (e.g. substitute SOL for CRWV)
    if args.ticker:
        original = config["ticker"]
        config["ticker"] = args.ticker.upper()
        console.print(
            f"[yellow]⚠  Ticker override:[/] {original} → {config['ticker']}\n"
            f"[dim]   The strategy parameters were optimised on {original}. "
            f"Validate risk before live trading.[/]"
        )
    elif config["ticker"] not in _hl_listed():
        console.print(f"[yellow]⚠  {config['ticker']} is NOT listed on Hyperliquid.[/]")
        console.print(
            "   Options:\n"
            "   1. python main.py --optimize --ticker SOL --period 3mo  (run optimizer on SOL)\n"
            "   2. python bot.py --config configs/crwv_optimized.json --ticker SOL --dry-run\n"
            "      (use CRWV parameters on SOL as a substitute)"
        )
        if not args.dry_run:
            console.print("[red]Cannot run live with an unlisted ticker. Exiting.[/]")
            sys.exit(1)
        console.print("[dim]Continuing in dry-run mode for demonstration…[/]\n")

    # Resolve execution mode
    dry_run = not (args.testnet or args.mainnet)
    mainnet = args.mainnet

    # Private key (required for non-dry-run)
    private_key = os.getenv("HL_PRIVATE_KEY", "")
    if not dry_run and not private_key:
        console.print("[red]HL_PRIVATE_KEY not set. Add it to .env or export it.[/]")
        sys.exit(1)

    if mainnet and not dry_run:
        console.print(
            "[bold red]⚠  MAINNET MODE — real money at risk.[/]\n"
            "   Capital: ${:,.2f}  Ticker: {}".format(config["capital"], config["ticker"])
        )
        confirm = input("   Type 'yes' to confirm: ").strip().lower()
        if confirm != "yes":
            console.print("[yellow]Aborted.[/]")
            sys.exit(0)

    # Run bot
    from execution.hyperliquid import HyperliquidBot

    bot = HyperliquidBot(
        config=config,
        private_key=private_key,
        mainnet=mainnet,
        dry_run=dry_run,
        poll_interval=args.poll,
        candle_lookback_days=args.lookback,
    )

    try:
        bot.setup()
        bot.run()
    except RuntimeError as exc:
        console.print(f"\n[red]Setup failed:[/] {exc}")
        sys.exit(1)


def _hl_listed() -> set:
    """Quick check of listed Hyperliquid tickers (cached for startup)."""
    try:
        from hyperliquid.info import Info
        from hyperliquid.utils import constants
        info = Info(constants.MAINNET_API_URL, skip_ws=True)
        return set(info.all_mids().keys())
    except Exception:
        return set()


if __name__ == "__main__":
    main()
