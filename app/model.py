import os
import certifi
import numpy as np

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import pandas as pd
import yfinance as yf
import joblib
from pathlib import Path

DIRECTION_MODEL_PATH = Path("stock_direction_model.pkl")

RETURN_MODEL_PATH = Path("stock_return_model.pkl")

if not DIRECTION_MODEL_PATH.exists():
    raise FileNotFoundError(
        "stock_direction_model.pkl not found. Run train_model.py"
    )

if not RETURN_MODEL_PATH.exists():
    raise FileNotFoundError(
        "stock_return_model.pkl not found. Run train_model.py"
    )

direction_model = joblib.load(DIRECTION_MODEL_PATH)

return_model = joblib.load(RETURN_MODEL_PATH)
direction_model = joblib.load("stock_direction_model.pkl")
return_model = joblib.load("stock_return_model.pkl")

FEATURES = [
    "Return",
    "MA5",
    "MA20",
    "Volatility",
    "Volume_Change",
    "BERT_Sentiment"
]


def get_latest_stock_features(ticker: str):
    ticker = ticker.upper().strip()

    df = yf.download(
        ticker,
        period="3mo",
        interval="1d",
        progress=False,
        auto_adjust=True
    )

    if df.empty:
        raise ValueError(f"No stock data found for ticker: {ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["Return"] = df["Close"].pct_change()
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["Volatility"] = df["Return"].rolling(5).std()
    df["Volume_Change"] = df["Volume"].pct_change()

    # Placeholder; actual value is added in predict_stock_direction()
    df["BERT_Sentiment"] = 0

    df = df.replace([np.inf, -np.inf], np.nan)
    df.dropna(inplace=True)

    if df.empty:
        raise ValueError("Not enough data to calculate indicators")

    latest_row = df.iloc[-1]
    latest_features = df[FEATURES].iloc[-1:]

    return latest_features, latest_row


def predict_stock_direction(ticker: str, bert_sentiment_score: int):
    latest_features, latest_row = get_latest_stock_features(ticker)

    latest_features = latest_features.copy()
    latest_features["BERT_Sentiment"] = bert_sentiment_score

    prediction = direction_model.predict(latest_features)[0]
    probabilities = direction_model.predict_proba(latest_features)[0]

    predicted_return = return_model.predict(latest_features)[0]
    estimated_percent_move = round(float(predicted_return * 100), 2)    

    direction = "UP" if estimated_percent_move >= 0 else "DOWN"
    confidence = float(max(probabilities))

    return {
        "ticker": ticker.upper(),
        "latest_close": round(float(latest_row["Close"]), 2),
        "prediction": direction,
        "confidence": round(confidence, 2),
        "estimated_percent_move": estimated_percent_move,
        "estimated_price_move": round(float(latest_row["Close"] * predicted_return), 2),
        "estimated_target_price": round(float(latest_row["Close"] * (1 + predicted_return)), 2),
        "bert_sentiment_score": bert_sentiment_score,
        "features_used": {
            "return": round(float(latest_features["Return"].iloc[0]), 4),
            "ma5": round(float(latest_features["MA5"].iloc[0]), 2),
            "ma20": round(float(latest_features["MA20"].iloc[0]), 2),
            "volatility": round(float(latest_features["Volatility"].iloc[0]), 4),
            "volume_change": round(float(latest_features["Volume_Change"].iloc[0]), 4),
            "bert_sentiment": bert_sentiment_score
        },
    }