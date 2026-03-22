from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from src.config import CONFIG


FEATURE_COLUMNS = [
    "return_1d",
    "return_3d",
    "vol_5d",
    "sentiment_mean_compound_ffill",
    "sentiment_count",
    "sentiment_pos_count",
    "sentiment_neg_count",
    "sentiment_neu_count",
]


def load_model(models_dir: Path | None = None) -> Any:
    models_root = models_dir or (Path(__file__).resolve().parents[2] / "models")
    model_path = models_root / "baseline_logreg.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    return joblib.load(model_path)


def latest_row_to_features(df: pd.DataFrame) -> pd.DataFrame:
    # Some engineered features (like rolling volatility) can be NaN for the earliest days.
    # Pick the latest row that has all required feature values.
    df_sorted = df.sort_values("date")
    df_ok = df_sorted.dropna(subset=FEATURE_COLUMNS)
    if df_ok.empty:
        raise ValueError(
            "Not enough data to build features for prediction (rolling features contain NaNs). "
            "Increase the date range in the dashboard."
        )
    latest = df_ok.iloc[-1:]
    return latest[FEATURE_COLUMNS]


def predict_next_day_movement(model, X: pd.DataFrame) -> Dict[str, Any]:
    proba = model.predict_proba(X)[0]
    classes = getattr(model, "classes_", np.array([0, 1]))
    class_list = classes.tolist()

    # Handle case where training saw only one class (DummyClassifier) and predict_proba
    # only has a single probability entry.
    prob_down = float(proba[class_list.index(0)]) if 0 in class_list else 0.0
    prob_up = float(proba[class_list.index(1)]) if 1 in class_list else 0.0

    label = "UP" if prob_up >= prob_down else "DOWN"
    return {
        "label": label,
        "prob_up": prob_up,
        "prob_down": prob_down,
    }

