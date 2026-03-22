from __future__ import annotations

import argparse
import datetime as dt

from src.config import CONFIG
from src.data_fetch.news import fetch_news, normalise_articles
from src.data_fetch.stocks import fetch_stock_history
from src.features.builder import (
    build_feature_matrix,
    merge_stock_and_sentiment,
    save_features,
)
from src.nlp.preprocess import combine_text_columns
from src.nlp.sentiment import add_sentiment_scores, daily_sentiment_aggregates
from src.models.train import train_baseline_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train baseline model from live APIs")
    p.add_argument("--ticker", default=CONFIG.tickers[0])
    p.add_argument("--query", default="Ukraine OR Russia OR NATO OR sanctions")
    # NewsAPI /v2/everything free tier is typically limited to a recent historical window.
    # Default to a recent range to ensure we can build enough training samples.
    p.add_argument("--start", default=(dt.date.today() - dt.timedelta(days=25)).isoformat())
    p.add_argument("--end", default=dt.date.today().isoformat())
    p.add_argument("--save-features", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    stock_df = fetch_stock_history(args.ticker, start_date=args.start, end_date=args.end)
    if stock_df.empty:
        raise RuntimeError(f"No stock data returned for ticker={args.ticker}")

    articles = fetch_news(args.query, from_date=args.start, to_date=args.end)
    news_df = normalise_articles(articles)
    if news_df.empty:
        raise RuntimeError("No news returned. Try a different query or widen dates.")

    news_df = combine_text_columns(news_df, cols=["title", "description", "content"])
    news_df = add_sentiment_scores(news_df)
    sentiment_daily = daily_sentiment_aggregates(news_df)

    merged = merge_stock_and_sentiment(stock_df, sentiment_daily)
    X, y = build_feature_matrix(merged)

    if args.save_features:
        save_features(X, y)

    model_path = train_baseline_model(X, y)
    print(f"Trained model saved to: {model_path}")


if __name__ == "__main__":
    main()

