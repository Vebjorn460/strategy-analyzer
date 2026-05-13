"""Rich-based report: comparison table, ticker ranking, and optimizer output."""

from __future__ import annotations

from typing import List, Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from strategies.base import StrategyResult

console = Console()

_STRATEGY_ORDER = ["pure_grid", "volatility_grid", "momentum_grid", "trend_filter_grid", "hybrid"]
_COLORS = {
    "pure_grid": "cyan", "volatility_grid": "magenta", "momentum_grid": "yellow",
    "trend_filter_grid": "blue", "hybrid": "green",
}
_SORT_KEY = {
    "score":    lambda r: _score(r),
    "sharpe":   lambda r: r.sharpe,
    "pnl":      lambda r: r.pnl_pct,
    "drawdown": lambda r: -r.max_drawdown,
    "win_rate": lambda r: r.win_rate,
    "trades":   lambda r: r.n_trades,
}


def _score(r: StrategyResult) -> float:
    return r.sharpe * max(1 - r.max_drawdown / 100, 0.01)


def _pnl(v: float) -> str:
    return f"[{'green' if v >= 0 else 'red'}]{v:+.2f}%[/]"


def _dd(v: float) -> str:
    c = "red" if v > 15 else "yellow" if v > 8 else "white"
    return f"[{c}]{v:.2f}%[/]"


def _sharpe(v: float) -> str:
    c = "green" if v >= 1.0 else "yellow" if v >= 0 else "red"
    return f"[{c}]{v:.2f}[/]"


# ── Regular backtest report ────────────────────────────────────────────────────

def print_results(
    results: List[StrategyResult],
    strategy_filter: Optional[List[str]] = None,
    sort_by: str = "score",
) -> None:
    if strategy_filter:
        results = [r for r in results if r.name in strategy_filter]

    sort_fn = _SORT_KEY.get(sort_by, _SORT_KEY["score"])
    tickers = sorted({r.ticker for r in results})

    for ticker in tickers:
        rows = sorted([r for r in results if r.ticker == ticker], key=sort_fn, reverse=True)
        best_score = max((_score(r) for r in rows), default=0)

        t = Table(
            title=f"[bold white]{ticker}[/]", box=box.ROUNDED,
            header_style="bold dim white", border_style="dim white",
        )
        t.add_column("Strategy", style="bold", min_width=20)
        t.add_column("P&L %",    justify="right", min_width=9)
        t.add_column("Trades",   justify="right")
        t.add_column("Sharpe",   justify="right")
        t.add_column("Max DD %", justify="right")
        t.add_column("Win Rate", justify="right")
        t.add_column("Score",    justify="right")

        for r in rows:
            color = _COLORS.get(r.name, "white")
            sc = _score(r)
            marker = " ★" if abs(sc - best_score) < 1e-9 and sc > 0 else ""
            t.add_row(
                f"[{color}]{r.name}{marker}[/]",
                _pnl(r.pnl_pct), str(r.n_trades), _sharpe(r.sharpe),
                _dd(r.max_drawdown), f"{r.win_rate:.2f}%", f"{sc:.3f}",
            )
        console.print(t)

    if strategy_filter and len(strategy_filter) == 1:
        _print_ticker_ranking(results, sort_by)
    else:
        console.rule("[bold]Recommendation[/]")
        _print_recommendation(results)


def _print_ticker_ranking(results: List[StrategyResult], sort_by: str) -> None:
    sort_fn = _SORT_KEY.get(sort_by, _SORT_KEY["score"])
    ranked = sorted(results, key=sort_fn, reverse=True)
    name = ranked[0].name if ranked else "?"

    console.rule(f"[bold]Ticker ranking — {name} — sorted by {sort_by}[/]")
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold dim white")
    t.add_column("Rank",     justify="right", style="dim")
    t.add_column("Ticker",   style="bold")
    t.add_column("P&L %",   justify="right")
    t.add_column("Trades",  justify="right")
    t.add_column("Sharpe",  justify="right")
    t.add_column("Max DD %", justify="right")
    t.add_column("Win Rate", justify="right")
    t.add_column("Score",   justify="right")

    for i, r in enumerate(ranked, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(i, f"#{i}")
        t.add_row(
            medal, r.ticker, _pnl(r.pnl_pct), str(r.n_trades),
            _sharpe(r.sharpe), _dd(r.max_drawdown),
            f"{r.win_rate:.2f}%", f"{_score(r):.3f}",
        )
    console.print(t)

    best = ranked[0]
    console.print(
        f"\n[bold green]Best ticker: {best.ticker}[/]  "
        f"Sharpe {best.sharpe:.2f} | P&L {best.pnl_pct:+.2f}% | DD {best.max_drawdown:.2f}%"
    )
    console.print("[dim]Suggested Hyperliquid parameters:[/]")
    for k, v in best.params.items():
        console.print(f"  {k}: [cyan]{v}[/]")


def _print_recommendation(results: List[StrategyResult]) -> None:
    if not results:
        console.print("[red]No results.[/]")
        return
    tickers = sorted({r.ticker for r in results})
    best_overall = None
    best_score = float("-inf")
    for ticker in tickers:
        rows = [r for r in results if r.ticker == ticker]
        best = max(rows, key=_score)
        sc = _score(best)
        console.print(
            f"  [bold]{ticker}[/]: best = [green]{best.name}[/]  "
            f"(P&L {best.pnl_pct:+.2f}% | Sharpe {best.sharpe:.2f} | DD {best.max_drawdown:.2f}%)"
        )
        if sc > best_score:
            best_score, best_overall = sc, best
    if best_overall:
        console.print(f"\n[bold green]Overall winner: {best_overall.name} on {best_overall.ticker}[/]")
        console.print("[dim]Suggested Hyperliquid parameters:[/]")
        for k, v in best_overall.params.items():
            console.print(f"  {k}: [cyan]{v}[/]")


# ── Optimizer report ───────────────────────────────────────────────────────────

def print_optimization(
    results,           # List[OptimResult]
    split_info: dict,
    top_n: int = 5,
) -> None:
    from backtest.engine import OptimResult  # local import to avoid circular

    ticker = split_info["ticker"]

    # Walk-forward summary panel
    console.print(Panel(
        f"[bold]{ticker}[/]  ·  period: {split_info['period']}"
        f"  ·  {split_info['total_bars']} bars after warmup\n"
        f"[cyan]In-sample (IS) :[/]  {split_info['is_bars']} bars  "
        f"({split_info['is_start']} → {split_info['is_end']})\n"
        f"[yellow]Out-of-sample (OOS):[/]  {split_info['oos_bars']} bars  "
        f"({split_info['oos_start']} → {split_info['oos_end']})",
        title="[bold]Walk-forward split[/]",
        border_style="dim white",
    ))

    # Warn when all OOS results are zero (fully filtered out)
    all_zero_oos = all(r.oos_trades == 0 and r.oos_sharpe == 0.0 for r in results)
    if all_zero_oos:
        console.print(Panel(
            "[yellow]All parameter combinations produced 0 OOS trades.[/]\n"
            "This means the strategy's filters (RSI thresholds / trend_threshold) "
            "blocked every bar in the OOS window.\n\n"
            "[bold]Likely cause:[/] the asset was strongly trending during the OOS period "
            "(high EMA spread and/or RSI never in oversold territory).\n\n"
            "[dim]Tip:[/] try [cyan]--strategy pure_grid[/] or [cyan]--strategy trend_filter_grid[/] "
            "which are active in trending markets, or widen the param grid manually.",
            title="[bold yellow]⚠  Zero OOS activity[/]",
            border_style="yellow",
        ))

    if not results:
        console.print("[red]No valid combinations found.[/]")
        return

    top = results[:top_n]

    # Params columns (dynamic from first result)
    param_keys = list(top[0].params.keys())

    t = Table(
        title=f"[bold white]Top {top_n} parameter combinations — {ticker}[/]",
        box=box.ROUNDED,
        header_style="bold dim white",
        border_style="dim white",
        min_width=120,
    )
    t.add_column("Rank",       justify="right", style="dim", min_width=4)
    for k in param_keys:
        t.add_column(k, justify="right", min_width=max(len(k), 6))
    t.add_column("IS Sharpe",   justify="right", min_width=9)
    t.add_column("OOS Sharpe",  justify="right", min_width=10)
    t.add_column("IS P&L",      justify="right", min_width=8)
    t.add_column("OOS P&L",     justify="right", min_width=8)
    t.add_column("OOS DD",      justify="right", min_width=8)
    t.add_column("OOS Trades",  justify="right", min_width=10)
    t.add_column("Score",       justify="right", min_width=7)

    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    for i, r in enumerate(top, 1):
        overfit_flag = "⚠" if r.is_sharpe - r.oos_sharpe > 1.0 else ""
        t.add_row(
            medals.get(i, f"#{i}"),
            *[str(r.params[k]) for k in param_keys],
            _sharpe(r.is_sharpe),
            _sharpe(r.oos_sharpe) + overfit_flag,
            _pnl(r.is_pnl),
            _pnl(r.oos_pnl),
            _dd(r.oos_drawdown),
            str(r.oos_trades),
            f"[bold]{r.score:.3f}[/]",
        )
    console.print(t)

    best = top[0]
    gap = best.is_sharpe - best.oos_sharpe
    if gap > 1.0:
        console.print(
            f"[yellow]⚠  IS→OOS Sharpe gap = {gap:.2f} on best combo — possible overfitting. "
            f"Consider #2 or #3.[/]"
        )

    console.print(
        f"\n[bold green]Best combo:[/] "
        + "  ".join(f"{k}=[cyan]{v}[/]" for k, v in best.params.items())
        + f"  →  OOS Sharpe [green]{best.oos_sharpe:.2f}[/] | OOS P&L {_pnl(best.oos_pnl)}"
    )
