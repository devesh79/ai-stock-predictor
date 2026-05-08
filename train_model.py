import os
import certifi

# SSL Fix for Mac
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import pandas as pd
import numpy as np
import yfinance as yf
import requests
import joblib
from io import StringIO

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from datetime import datetime, timedelta

end_date = datetime.today()

start_date = end_date - timedelta(days=15 * 365)

# ---------------------------------------------------
# STEP 1: Download S&P 500 List
# ---------------------------------------------------

url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

headers = {
    "User-Agent": "Mozilla/5.0"
}

response = requests.get(url, headers=headers)

response.raise_for_status()

tables = pd.read_html(StringIO(response.text))

sp500 = tables[0]

# ---------------------------------------------------
# STEP 2: Filter Only Tech Stocks
# ---------------------------------------------------

tech_stocks = sp500[
    sp500["GICS Sector"] == "Information Technology"
]

stocks = tech_stocks["Symbol"].tolist()

# Yahoo Finance ticker fix
stocks = [ticker.replace(".", "-") for ticker in stocks]

print(f"\nTotal Tech Stocks Found: {len(stocks)}")

# ---------------------------------------------------
# STEP 3: Filter High Volume Stocks
# ---------------------------------------------------

selected_stocks = []

for ticker in stocks:

    try:

        stock = yf.Ticker(ticker)

        info = stock.info

        avg_volume = info.get("averageVolume", 0)

        # Keep only high volume stocks
        if avg_volume > 5_000_000:

            selected_stocks.append(ticker)

            print(f"Added: {ticker} | Avg Volume: {avg_volume}")

    except Exception as e:

        print(f"Skipping {ticker}: {e}")

print("\nFinal Selected Stocks:")
print(selected_stocks)

# ---------------------------------------------------
# STEP 4: Download Historical Data
# ---------------------------------------------------

all_data = []

for ticker in selected_stocks:

    try:

        print(f"\nDownloading: {ticker}")

        temp_df = yf.download(
            ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True
        )

        # Flatten multi-index columns if present
        if isinstance(temp_df.columns, pd.MultiIndex):
            temp_df.columns = temp_df.columns.get_level_values(0)

        # Skip empty downloads
        if temp_df.empty:
            print(f"No data for {ticker}")
            continue

        temp_df["Ticker"] = ticker

        all_data.append(temp_df)

    except Exception as e:

        print(f"Failed: {ticker} | {e}")

# Combine all stock data
stock_data = pd.concat(all_data)

print("\nCombined Dataset Shape:")
print(stock_data.shape)

# Feature engineering
stock_data["Return"] = stock_data.groupby("Ticker")["Close"].pct_change()
stock_data["MA5"] = stock_data.groupby("Ticker")["Close"].transform(lambda x: x.rolling(5).mean())
stock_data["MA20"] = stock_data.groupby("Ticker")["Close"].transform(lambda x: x.rolling(20).mean())
stock_data["Volatility"] = stock_data.groupby("Ticker")["Return"].transform(lambda x: x.rolling(5).std())
stock_data["Volume_Change"] = stock_data.groupby("Ticker")["Volume"].pct_change()

# During training we do not have live BERT news sentiment,
# so we use neutral sentiment = 0
stock_data["BERT_Sentiment"] = 0

stock_data["Tomorrow_Close"] = stock_data.groupby("Ticker")["Close"].shift(-1)

stock_data["Target"] = np.where(
    stock_data["Tomorrow_Close"] > stock_data["Close"],
    1,
    0
)

stock_data["Target_Return"] = (
    stock_data["Tomorrow_Close"] - stock_data["Close"]
) / stock_data["Close"]

stock_data = stock_data.replace([np.inf, -np.inf], np.nan)
stock_data.dropna(inplace=True)

stock_data = stock_data.reset_index(drop=True)

features = [
    "Return",
    "MA5",
    "MA20",
    "Volatility",
    "Volume_Change",
    "BERT_Sentiment"
]

X = stock_data[features]
y_direction = stock_data["Target"]
y_return = stock_data["Target_Return"]

X_train, X_test, y_direction_train, y_direction_test, y_return_train, y_return_test = train_test_split(
    X,
    y_direction,
    y_return,
    test_size=0.2,
    random_state=42
)

classifier = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

regressor = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

classifier.fit(X_train, y_direction_train)

regressor.fit(X_train, y_return_train)

joblib.dump(classifier, "stock_direction_model.pkl")
joblib.dump(regressor, "stock_return_model.pkl")

print("Saved direction and return models")