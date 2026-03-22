# Geopolitical Stock Prediction MVP

This project predicts next-day stock movement by combining:

- **Historical stock prices** (via `yfinance`)
- **Geopolitical news** (via NewsAPI)
- **News sentiment analysis** (VADER)
- **Machine learning** (scikit-learn)
- **Visualization** (Streamlit dashboard)

## 1. Setup

### 1.1 Create and activate a virtual environment (recommended)

On Windows (PowerShell):

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 1.2 Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Configuration

1. Create a `config` folder and copy `settings_example.json` to `settings.json`.
2. Add your **NewsAPI** key to `settings.json` (or set it via environment variables).

## 3. Running the project

### 3.1 Data & model pipeline (CLI scripts to be added)

You will be able to:

- Fetch stock data
- Fetch geopolitical news
- Compute sentiment & build features
- Train a baseline model

You can train the baseline model end-to-end from live APIs with:

```bash
python -m src.models.train_live --ticker AAPL --query "Ukraine OR Russia OR NATO OR sanctions" --save-features
```

This will:

- pull stock prices from `yfinance`
- pull geopolitical news from NewsAPI
- compute VADER sentiment (daily aggregates)
- train a scikit-learn baseline model and save it under `models/`

### 3.2 Streamlit dashboard

Once the pipeline is in place, run:

```bash
streamlit run src/dashboard/app.py
```

This will open a local dashboard to explore prices, sentiment, and predictions.

