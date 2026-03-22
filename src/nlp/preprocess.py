import re
from typing import Iterable

import pandas as pd


def clean_text(text: str | None) -> str:
    if text is None:
        return ""
    t = text.lower()
    t = re.sub(r"http[s]?://\\S+", " ", t)
    t = re.sub(r"[^a-z0-9\\s]+", " ", t)
    t = re.sub(r"\\s+", " ", t)
    return t.strip()


def combine_text_columns(df: pd.DataFrame, cols: Iterable[str], new_col: str = "combined_text") -> pd.DataFrame:
    df = df.copy()
    df[new_col] = (
        df[list(cols)]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .map(clean_text)
    )
    return df

