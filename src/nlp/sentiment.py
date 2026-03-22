from __future__ import annotations

from typing import Literal

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


_analyzer = SentimentIntensityAnalyzer()


def compute_vader_sentiment(text: str) -> dict:
    return _analyzer.polarity_scores(text or "")


def add_sentiment_scores(
    df: pd.DataFrame,
    text_col: str = "combined_text",
    prefix: str = "vader_",
) -> pd.DataFrame:
    df = df.copy()

    scores = df[text_col].fillna("").astype(str).map(compute_vader_sentiment)
    df[f"{prefix}neg"] = scores.map(lambda s: s["neg"])
    df[f"{prefix}neu"] = scores.map(lambda s: s["neu"])
    df[f"{prefix}pos"] = scores.map(lambda s: s["pos"])
    df[f"{prefix}compound"] = scores.map(lambda s: s["compound"])
    return df


def daily_sentiment_aggregates(
    df: pd.DataFrame,
    date_col: str = "published_at",
    compound_col: str = "vader_compound",
) -> pd.DataFrame:
    """
    Aggregate article-level sentiment to daily level.
    """
    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col]).dt.date

    def sentiment_bucket(x: float) -> Literal["pos", "neg", "neu"]:
        if x >= 0.05:
            return "pos"
        if x <= -0.05:
            return "neg"
        return "neu"

    tmp["sentiment_bucket"] = tmp[compound_col].map(sentiment_bucket)

    grouped = tmp.groupby(date_col)
    agg = grouped[compound_col].mean().to_frame(name="sentiment_mean_compound")
    agg["sentiment_count"] = grouped.size()

    # Avoid DataFrameGroupBy.apply deprecation warnings by using vectorized masks.
    agg["sentiment_pos_count"] = tmp["sentiment_bucket"].eq("pos").groupby(tmp[date_col]).sum()
    agg["sentiment_neg_count"] = tmp["sentiment_bucket"].eq("neg").groupby(tmp[date_col]).sum()
    agg["sentiment_neu_count"] = tmp["sentiment_bucket"].eq("neu").groupby(tmp[date_col]).sum()

    agg = agg.reset_index().rename(columns={date_col: "date"})
    return agg

