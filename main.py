"""strategy-analyzer entry point.

Regular backtest:
    python main.py --tickers NVDA TSLA GLD --period 6mo --capital 1000 --grids 10
    python main.py --tickers NVDA AMD --strategies hybrid --sort sharpe

Parameter optimizer (walk-forward):
    python main.py --optimize --ticker CRWV --period 3mo --capital 1000
    python main.py --optimize --ticker NVDA --period 6mo --strategy momentum_grid
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from rich.console import Console

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grid strategy backtester & optimizer")

    # Mode
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--optimize", action="store_true",
                      help="Run walk-forward parameter optimizer instead of backtest")

    # Backtest args
    p.add_argument("--tickers", nargs="+", help="Tickers for regular backtest (e.g. NVDA TSLA)")
    p.add_argument("--strategies", nargs="+", default=None,
                   help="Filter to specific strategies (e.g. hybrid pure_grid)")
    p.add_argument("--sort", default="score",
                   choices=["score", "sharpe", "pnl", "drawdown", "win_rate", "trades"],
                   help="Column to sort rows by (default: score)")

    # Optimizer args
    p.add_argument("--ticker", help="Single ticker for --optimize mode")
    p.add_argument("--strategy", default="hybrid",
                   help="Strategy to optimise (default: hybrid)")
    p.add_argument("--top", type=int, default=5, help="Top-N combos to display (default: 5)")

    # Shared
    p.add_argument("--period", default="6mo", help="yfinance period string (default: 6mo)")
    p.add_argument("--interval", default="1d", help="yfinance interval (default: 1d)")
    p.add_argument("--capital", type=float, default=1000.0,
                   help="Starting capital per ticker (default: 1000)")
    p.add_argument("--grids", type=int, default=10,
                   help="Number of grid levels for backtest (default: 10)")

    return p.parse_args()


# ── Optimize mode ──────────────────────────────────────────────────────────────

def run_optimize(args: argparse.Namespace) -> None:
    from backtest.engine import optimize
    from output.report import print_optimization

    ticker = (args.ticker or "").upper()
    if not ticker:
        console.print("[red]--ticker is required in --optimize mode.[/]")
        sys.exit(1)

    console.rule("[bold cyan]strategy-analyzer — optimizer[/]")
    console.print(f"Ticker   : {ticker}")
    console.print(f"Strategy : {args.strategy}")
    console.print(f"Period   : {args.period}  |  Interval: {args.interval}")
    console.print(f"Capital  : ${args.capital:,.2f}  |  Top-N: {args.top}")
    console.rule()

    try:
        results, split_info = optimize(
            ticker=ticker,
            period=args.period,
            interval=args.interval,
            capital=args.capital,
            strategy_name=args.strategy,
        )
    except RuntimeError as exc:
        console.print(f"[red]Error: {exc}[/]")
        sys.exit(1)

    console.print()
    print_optimization(results, split_info, top_n=args.top)

    # Save config
    if results:
        _save_config(ticker, args.strategy, results[0], args.capital)


def _save_config(ticker: str, strategy: str, best, capital: float) -> None:
    from backtest.engine import OptimResult

    os.makedirs("configs", exist_ok=True)
    path = f"configs/{ticker.lower()}_optimized.json"

    config = {
        "ticker": ticker,
        "strategy": strategy,
        "capital": capital,
        **best.params,
        "walk_forward": {
            "oos_sharpe":   round(best.oos_sharpe, 4),
            "oos_pnl_pct":  round(best.oos_pnl, 4),
            "oos_drawdown": round(best.oos_drawdown, 4),
            "oos_trades":   best.oos_trades,
            "is_sharpe":    round(best.is_sharpe, 4),
            "score":        round(best.score, 4),
        },
    }

    with open(path, "w") as f:
        json.dump(config, f, indent=2)

    console.print(f"\n[bold green]Config saved →[/] [cyan]{path}[/]")
    console.print(json.dumps(config, indent=2))


# ── Regular backtest mode ──────────────────────────────────────────────────────

def run_backtest(args: argparse.Namespace) -> None:
    from data.fetcher import fetch_multiple
    from indicators.calc import compute_all
    from backtest.engine import run_all
    from output.report import print_results

    if not args.tickers:
        console.print("[red]--tickers is required for regular backtest mode.[/]")
        sys.exit(1)

    console.rule("[bold cyan]strategy-analyzer[/]")
    console.print(f"Tickers    : {args.tickers}")
    console.print(f"Period     : {args.period}  |  Interval: {args.interval}")
    console.print(f"Capital    : ${args.capital:,.2f}  |  Grids: {args.grids}")
    if args.strategies:
        console.print(f"Strategies : {args.strategies}")
    console.print(f"Sort by    : {args.sort}")
    console.rule()

    console.print("\n[bold]Fetching OHLCV data…[/]")
    fetch_results = fetch_multiple(args.tickers, period=args.period, interval=args.interval)

    enriched: dict = {}
    for ticker, result in fetch_results.items():
        if not result.success:
            console.print(f"  [red]✗[/] {ticker}: {result.error}")
            continue
        console.print(
            f"  [green]✓[/] {ticker}: {result.meta['rows']} rows "
            f"({result.meta['start']} → {result.meta['end']})"
        )
        enriched[ticker] = compute_all(result.df)

    if not enriched:
        console.print("[red]No valid tickers — exiting.[/]")
        sys.exit(1)

    console.print("\n[bold]Running backtests…[/]")
    results = run_all(enriched, capital=args.capital, n_grids=args.grids)

    console.print()
    print_results(results, strategy_filter=args.strategies, sort_by=args.sort)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    if args.optimize:
        run_optimize(args)
    else:
        run_backtest(args)


if __name__ == "__main__":
    main()
