from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import CONFIG


def prepare_stock_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.sort_values(["ticker", "date"])
    price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
    if price_col not in df.columns:
        raise KeyError(f"Expected price column 'Adj Close' or 'Close'. Got columns: {df.columns.tolist()}")

    df["return_1d"] = df.groupby("ticker")[price_col].pct_change()
    df["return_3d"] = (
        df.groupby("ticker")[price_col].pct_change(3)
    )
    df["vol_5d"] = (
        df.groupby("ticker")["return_1d"].rolling(window=5).std().reset_index(level=0, drop=True)
    )
    return df


def merge_stock_and_sentiment(
    stock_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> pd.DataFrame:
    s_stock = prepare_stock_daily(stock_df)
    s_sent = sentiment_df.copy()
    s_sent["date"] = pd.to_datetime(s_sent["date"]).dt.date
    merged = pd.merge(
        s_stock,
        s_sent,
        how="left",
        on="date",
    )
    merged = merged.sort_values(["ticker", "date"])

    # Sentiment aggregations are only available on days where NewsAPI returned articles.
    # For "no news" days, we treat counts as 0.
    merged["sentiment_count"] = merged["sentiment_count"].fillna(0)
    merged["sentiment_pos_count"] = merged["sentiment_pos_count"].fillna(0)
    merged["sentiment_neg_count"] = merged["sentiment_neg_count"].fillna(0)
    merged["sentiment_neu_count"] = merged["sentiment_neu_count"].fillna(0)

    # For the sentiment mean score, forward-fill to carry the latest sentiment signal.
    merged["sentiment_mean_compound_ffill"] = (
        merged.groupby("ticker")["sentiment_mean_compound"].ffill()
    )
    merged["sentiment_mean_compound_ffill"] = merged["sentiment_mean_compound_ffill"].fillna(0)
    return merged


def add_supervised_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "date"]).copy()
    df["next_return_1d"] = df.groupby("ticker")["return_1d"].shift(-1)
    df["target_up"] = (df["next_return_1d"] > 0).astype(int)
    return df


def build_feature_matrix(
    merged_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    df = add_supervised_target(merged_df)
    feature_cols = [
        "return_1d",
        "return_3d",
        "vol_5d",
        "sentiment_mean_compound_ffill",
        "sentiment_count",
        "sentiment_pos_count",
        "sentiment_neg_count",
        "sentiment_neu_count",
    ]
    df = df.dropna(subset=feature_cols + ["target_up"])
    X = df[feature_cols]
    y = df["target_up"]
    return X, y


def save_features(X: pd.DataFrame, y: pd.Series, out_dir: Path | None = None) -> None:
    target_dir = out_dir or CONFIG.processed_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    X.to_csv(target_dir / "features_X.csv", index=False)
    y.to_csv(target_dir / "features_y.csv", index=False, header=True)


