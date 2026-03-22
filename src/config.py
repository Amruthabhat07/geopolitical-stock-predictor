import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv   # ✅ ADD THIS

# ✅ Load .env file
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.json"
EXAMPLE_CONFIG_PATH = PROJECT_ROOT / "config" / "settings_example.json"


@dataclass
class AppConfig:
    newsapi_key: Optional[str]
    tickers: List[str]
    default_start_date: str
    default_end_date: Optional[str]
    news_language: str
    news_country_filters: List[str] = field(default_factory=list)
    data_dir: Path = field(default=PROJECT_ROOT / "data")
    raw_stock_dir: Path = field(default=PROJECT_ROOT / "data" / "raw" / "stocks")
    raw_news_dir: Path = field(default=PROJECT_ROOT / "data" / "raw" / "news")
    processed_dir: Path = field(default=PROJECT_ROOT / "data" / "processed")


def _load_json_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_config(config_path: Path | None = None) -> AppConfig:
    """
    Load application configuration.

    Priority:
    1. Environment variable NEWSAPI_KEY
    2. config/settings.json
    3. config/settings_example.json
    """
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH

    file_cfg = _load_json_config(cfg_path)
    if not file_cfg:
        file_cfg = _load_json_config(EXAMPLE_CONFIG_PATH)

    # ✅ Get from .env
    env_newsapi = os.getenv("NEWSAPI_KEY")

    raw_key = env_newsapi or file_cfg.get("NEWSAPI_KEY")

    # ✅ Clean whitespace safely
    newsapi_key = raw_key.strip() if isinstance(raw_key, str) else raw_key

    # 🚨 Optional: debug print (remove later)
    print("Loaded NEWSAPI_KEY:", newsapi_key)

    cfg = AppConfig(
        newsapi_key=newsapi_key,
        tickers=file_cfg.get("TICKERS", ["AAPL", "MSFT", "^GSPC"]),
        default_start_date=file_cfg.get("DEFAULT_START_DATE", "2020-01-01"),
        default_end_date=file_cfg.get("DEFAULT_END_DATE"),
        news_language=file_cfg.get("NEWS_LANGUAGE", "en"),
        news_country_filters=file_cfg.get("NEWS_COUNTRY_FILTERS", []),
    )

    # Ensure directories exist
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.raw_stock_dir.mkdir(parents=True, exist_ok=True)
    cfg.raw_news_dir.mkdir(parents=True, exist_ok=True)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)

    return cfg


CONFIG = load_config()