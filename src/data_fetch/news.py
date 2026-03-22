from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

from src.config import CONFIG

NEWSAPI_ENDPOINT = "https://newsapi.org/v2/everything"
# NewsAPI free tier commonly caps /v2/everything historical access.
# We'll retry with shorter lookbacks when we hit 426.
_NEWSAPI_FALLBACK_LOOKBACKS = [29, 14, 10]


def _default_date_range() -> tuple[str, str]:
    start = CONFIG.default_start_date
    if CONFIG.default_end_date:
        end = CONFIG.default_end_date
    else:
        end = dt.date.today().isoformat()
    return start, end


def _parse_iso_date_only(value: str) -> dt.date:
    # Accept both "YYYY-MM-DD" and "YYYY-MM-DDTHH:MM:SSZ"
    return dt.date.fromisoformat(value.split("T")[0])


def fetch_news(
    query: str,
    from_date: str | None = None,
    to_date: str | None = None,
    language: str | None = None,
    page_size: int = 100,
) -> List[Dict[str, Any]]:
    if CONFIG.newsapi_key is None:
        raise RuntimeError("NEWSAPI_KEY is not set in config or environment.")

    start, end = _default_date_range()
    from_param = from_date or start
    to_param = to_date or end
    lang = language or CONFIG.news_language

    params = {
        "q": query,
        "from": from_param,
        "to": to_param,
        "language": lang,
        "pageSize": page_size,
        "sortBy": "publishedAt",
        "apiKey": CONFIG.newsapi_key,
    }

    try:
        resp = requests.get(NEWSAPI_ENDPOINT, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data.get("articles", [])
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else None

        if status == 426:
            # On the free tier, NewsAPI /everything has a limited historical window.
            # If the requested `from` is too old, retry with a shorter lookback.
            try:
                end_dt = _parse_iso_date_only(to_param)
                current_from_dt = _parse_iso_date_only(from_param)

                for lookback_days in _NEWSAPI_FALLBACK_LOOKBACKS:
                    fallback_from = (end_dt - dt.timedelta(days=lookback_days)).isoformat()
                    if current_from_dt >= dt.date.fromisoformat(fallback_from):
                        # Requested range is already within this lookback; no need to retry.
                        continue

                    params["from"] = fallback_from
                    resp2 = requests.get(NEWSAPI_ENDPOINT, params=params, timeout=30)
                    try:
                        resp2.raise_for_status()
                        return resp2.json().get("articles", [])
                    except requests.exceptions.HTTPError as e2:
                        if e2.response is not None and e2.response.status_code == 426:
                            # Still blocked by the historical/quota window, try the next shorter lookback.
                            continue
                        raise
            except Exception:
                # If fallback parsing/retry fails, fall through to the raised message below.
                pass

            raise RuntimeError(
                "NewsAPI returned 426 Upgrade Required. This commonly happens when your "
                "date range is older than allowed for the free /v2/everything endpoint "
                "(typically ~30 days). Use a shorter range in the dashboard or upgrade your plan."
            ) from e

        if status == 401:
            raise RuntimeError(
                "NewsAPI returned 401 Unauthorized. Check that NEWSAPI_KEY is correct "
                "and has no extra whitespace."
            ) from e

        raise


def normalise_articles(articles: List[Dict[str, Any]]) -> pd.DataFrame:
    if not articles:
        return pd.DataFrame(
            columns=[
                "published_at",
                "source",
                "title",
                "description",
                "content",
                "url",
                "query",
            ]
        )

    rows = []
    for art in articles:
        rows.append(
            {
                "published_at": art.get("publishedAt"),
                "source": (art.get("source") or {}).get("name"),
                "title": art.get("title"),
                "description": art.get("description"),
                "content": art.get("content"),
                "url": art.get("url"),
            }
        )
    return pd.DataFrame(rows)


def save_news_to_csv(df: pd.DataFrame, query: str, out_dir: Path | None = None) -> Path:
    target_dir = out_dir or CONFIG.raw_news_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_query = query.replace(" ", "_")
    out_path = target_dir / f"news_{safe_query}.csv"
    df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    # Simple manual test for geopolitical keyword
    keyword = "Ukraine OR Russia OR NATO OR sanctions"
    arts = fetch_news(keyword)
    df = normalise_articles(arts)
    if not df.empty:
        path = save_news_to_csv(df.assign(query=keyword), keyword)
        print(f"Saved {len(df)} articles to {path}")
    else:
        print("No articles returned.")

