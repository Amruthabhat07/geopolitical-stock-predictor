from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.config import CONFIG


def load_features(processed_dir: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    target_dir = processed_dir or CONFIG.processed_dir
    X = pd.read_csv(target_dir / "features_X.csv")
    y = pd.read_csv(target_dir / "features_y.csv")["target_up"]
    return X, y


def train_baseline_model(X: pd.DataFrame, y: pd.Series, models_dir: Path | None = None) -> Path:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # If y only contains one class, LogisticRegression will fail.
    # For MVP usability, fall back to a dummy "most frequent" classifier.
    if y_train.nunique() < 2:
        model = DummyClassifier(strategy="most_frequent")
    else:
        model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred))

    models_root = models_dir or (Path(__file__).resolve().parents[2] / "models")
    models_root.mkdir(parents=True, exist_ok=True)
    out_path = models_root / "baseline_logreg.joblib"
    joblib.dump(model, out_path)
    print(f"Saved model to {out_path}")
    return out_path


if __name__ == "__main__":
    X, y = load_features()
    train_baseline_model(X, y)

