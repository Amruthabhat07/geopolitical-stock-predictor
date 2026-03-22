from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import yfinance as yf

from src.config import CONFIG


def fetch_stock_history(
    ticker: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    start = start_date or CONFIG.default_start_date
    end = end_date or CONFIG.default_end_date
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        return df

    # yfinance can return MultiIndex columns like ('Close', 'AAPL').
    # Flatten to single-level price/volume column names for our feature pipeline.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index().rename(columns={"Date": "date"})
    df["ticker"] = ticker
    return df


def fetch_multiple_stocks(
    tickers: List[str],
    start_date: str | None = None,
    end_date: str | None = None,
) -> Dict[str, pd.DataFrame]:
    return {
        t: fetch_stock_history(t, start_date=start_date, end_date=end_date)
        for t in tickers
    }


def save_stock_history_to_csv(df: pd.DataFrame, ticker: str, out_dir: Path | None = None) -> Path:
    target_dir = out_dir or CONFIG.raw_stock_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{ticker}.csv"
    df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    # Simple manual test for one ticker
    test_ticker = CONFIG.tickers[0]
    history = fetch_stock_history(test_ticker)
    if not history.empty:
        path = save_stock_history_to_csv(history, test_ticker)
        print(f"Saved {len(history)} rows for {test_ticker} to {path}")
    else:
        print(f"No data returned for {test_ticker}")

