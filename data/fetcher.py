"""OHLCV data fetching via yfinance."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

VALID_PERIODS = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}
VALID_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"}


@dataclass
class FetchResult:
    ticker: str
    df: pd.DataFrame
    success: bool
    error: Optional[str] = None
    meta: Dict = field(default_factory=dict)


def fetch_ohlcv(
    ticker: str,
    period: str = "6mo",
    interval: str = "1d",
) -> FetchResult:
    """Download OHLCV for a single ticker and return a clean DataFrame.

    Columns returned: open, high, low, close, volume (lowercase).
    Index: DatetimeIndex, tz-naive UTC.
    """
    if period not in VALID_PERIODS:
        return FetchResult(ticker=ticker, df=pd.DataFrame(), success=False,
                           error=f"Invalid period '{period}'. Valid: {sorted(VALID_PERIODS)}")
    if interval not in VALID_INTERVALS:
        return FetchResult(ticker=ticker, df=pd.DataFrame(), success=False,
                           error=f"Invalid interval '{interval}'. Valid: {sorted(VALID_INTERVALS)}")

    try:
        raw = yf.download(
            ticker,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )
    except Exception as exc:
        return FetchResult(ticker=ticker, df=pd.DataFrame(), success=False, error=str(exc))

    if raw.empty:
        return FetchResult(ticker=ticker, df=pd.DataFrame(), success=False,
                           error=f"No data returned for '{ticker}'")

    df = raw.copy()
    df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[["open", "high", "low", "close", "volume"]].dropna()

    meta = {
        "ticker": ticker,
        "period": period,
        "interval": interval,
        "rows": len(df),
        "start": str(df.index[0].date()),
        "end": str(df.index[-1].date()),
    }

    return FetchResult(ticker=ticker, df=df, success=True, meta=meta)


def fetch_multiple(
    tickers: List[str],
    period: str = "6mo",
    interval: str = "1d",
) -> Dict[str, FetchResult]:
    """Fetch OHLCV for a list of tickers. Returns {ticker: FetchResult}."""
    results: Dict[str, FetchResult] = {}
    for ticker in tickers:
        results[ticker] = fetch_ohlcv(ticker.upper(), period=period, interval=interval)
    return results
