import datetime as dt
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import CONFIG
from src.data_fetch.stocks import fetch_stock_history
from src.data_fetch.news import fetch_news, normalise_articles
from src.features.builder import merge_stock_and_sentiment, build_feature_matrix
from src.nlp.preprocess import combine_text_columns
from src.nlp.sentiment import add_sentiment_scores, daily_sentiment_aggregates
from src.models.inference import load_model, latest_row_to_features, predict_next_day_movement


st.set_page_config(page_title="Geopolitical Stock Predictor", layout="wide")
st.title("Geopolitical Stock Prediction MVP")


@st.cache_data(show_spinner=False)
def load_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    return fetch_stock_history(ticker, start_date=start, end_date=end)


@st.cache_data(show_spinner=False)
def load_news_data(query: str, start: str, end: str) -> pd.DataFrame:
    articles = fetch_news(query, from_date=start, to_date=end)
    df = normalise_articles(articles)
    if df.empty:
        return df
    df = df.assign(query=query)
    return df


@st.cache_resource(show_spinner=False)
def load_trained_model():
    return load_model()


def main() -> None:
    with st.sidebar:
        st.header("Configuration")
        ticker = st.selectbox("Ticker", options=CONFIG.tickers)
        today = dt.date.today()
        # NewsAPI's free tier for /v2/everything is typically limited to a recent window.
        # Use a recent default to avoid 426 errors.
        default_start = today - dt.timedelta(days=13)
        start_date, end_date = st.date_input(
            "Date range",
            value=(default_start, today),
        )
        st.caption("For NewsAPI /everything, keep the range recent (free tier may be capped).")
        geo_query = st.text_input(
            "Geopolitical query",
            value="Ukraine OR Russia OR NATO OR sanctions",
        )
        run_button = st.button("Run analysis")

    if not run_button:
        st.info("Choose a ticker and query, then click **Run analysis**.")
        return

    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    with st.spinner("Fetching stock data..."):
        stock_df = load_stock_data(ticker, start_str, end_str)
    if stock_df.empty:
        st.error("No stock data returned for this configuration.")
        return

    with st.spinner("Fetching news and computing sentiment..."):
        news_df = load_news_data(geo_query, start_str, end_str)
        if news_df.empty:
            st.warning("No news articles found for this query and date range.")
            sentiment_daily = pd.DataFrame(
                columns=[
                    "date",
                    "sentiment_mean_compound",
                    "sentiment_count",
                    "sentiment_pos_count",
                    "sentiment_neg_count",
                    "sentiment_neu_count",
                ]
            )
        else:
            news_df = combine_text_columns(
                news_df, cols=["title", "description", "content"]
            )
            news_df = add_sentiment_scores(news_df)
            sentiment_daily = daily_sentiment_aggregates(news_df)

    merged = merge_stock_and_sentiment(stock_df, sentiment_daily)
    X, y = build_feature_matrix(merged)

    col_price, col_sent = st.columns(2)
    with col_price:
        st.subheader("Price & Returns")
        price_col = "Adj Close" if "Adj Close" in stock_df.columns else "Close"
        st.line_chart(stock_df.set_index("date")[[price_col]])
    with col_sent:
        st.subheader("Daily Sentiment (compound)")
        if not sentiment_daily.empty:
            st.line_chart(sentiment_daily.set_index("date")[["sentiment_mean_compound"]])
        else:
            st.write("No sentiment data available.")

    st.subheader("Recent News")
    if not news_df.empty:
        st.dataframe(
            news_df[["published_at", "source", "title", "vader_compound", "url"]].tail(
                20
            )
        )
    else:
        st.write("No news articles to display.")

    st.subheader("Prediction")
    try:
        model = load_trained_model()
        latest_features_df = latest_row_to_features(merged)
        pred = predict_next_day_movement(model, latest_features_df)
        st.metric(
            label="Predicted next-day movement",
            value=pred["label"],
            delta=f"Prob UP: {pred['prob_up']:.2f}, DOWN: {pred['prob_down']:.2f}",
        )
    except FileNotFoundError:
        st.warning(
            "No trained model found. Run the training script (`python -m src.models.train`) first."
        )
    except ValueError as e:
        st.warning(str(e))


if __name__ == "__main__":
    main()

