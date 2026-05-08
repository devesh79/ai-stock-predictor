import json
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import yfinance as yf
import joblib

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


HISTORY_FILE = Path("prediction_history.jsonl")

DIRECTION_MODEL_PATH = Path("stock_direction_model.pkl")
RETURN_MODEL_PATH = Path("stock_return_model.pkl")

FEATURES = [
    "Return",
    "MA5",
    "MA20",
    "Volatility",
    "Volume_Change",
    "BERT_Sentiment"
]


def get_actual_result(record):
    ticker = record.get("ticker")
    saved_at = record.get("saved_at")

    if not ticker or not saved_at:
        return None

    prediction_date = pd.to_datetime(saved_at).date()

    start_date = prediction_date - timedelta(days=7)
    end_date = prediction_date + timedelta(days=10)

    df = yf.download(
        ticker,
        start=str(start_date),
        end=str(end_date),
        progress=False,
        auto_adjust=True
    )

    if df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df["DateOnly"] = pd.to_datetime(df["Date"]).dt.date

    # Last trading day on or before prediction date
    past_days = df[df["DateOnly"] <= prediction_date]

    if past_days.empty:
        return None

    base_day = past_days.iloc[-1]
    base_day_date = base_day["DateOnly"]

    # Next trading day after base day
    future_days = df[df["DateOnly"] > base_day_date]

    if future_days.empty:
        return None

    result_day = future_days.iloc[0]

    today_close = float(base_day["Close"])
    next_close = float(result_day["Close"])

    actual_direction = "UP" if next_close > today_close else "DOWN"
    actual_percent_move = ((next_close - today_close) / today_close) * 100

    return {
        "actual_direction": actual_direction,
        "actual_percent_move": round(actual_percent_move, 2),
        "today_close": round(today_close, 2),
        "next_close": round(next_close, 2),
        "prediction_trading_day": str(base_day_date),
        "actual_result_day": str(result_day["DateOnly"])
    }

def update_history_with_actuals():
    if not HISTORY_FILE.exists():
        raise FileNotFoundError("prediction_history.jsonl not found")

    updated_records = []

    with open(HISTORY_FILE, "r") as file:
        for line in file:
            record = json.loads(line)

            if record.get("actual_direction") in [None, "", "Pending"]:
                actual = get_actual_result(record)

                if actual:
                    predicted_direction = record.get("prediction", {}).get("prediction")

                    record["actual_direction"] = actual["actual_direction"]
                    record["actual_percent_move"] = actual["actual_percent_move"]
                    record["today_close"] = actual["today_close"]
                    record["next_close"] = actual["next_close"]
                    record["was_correct"] = predicted_direction == actual["actual_direction"]

            updated_records.append(record)

    with open(HISTORY_FILE, "w") as file:
        for record in updated_records:
            file.write(json.dumps(record) + "\n")

    print("History updated with actual results.")


def build_training_data_from_history():
    rows = []

    with open(HISTORY_FILE, "r") as file:
        for line in file:
            record = json.loads(line)

            prediction = record.get("prediction", {})
            features = prediction.get("features_used", {})

            actual_direction = record.get("actual_direction")
            actual_percent_move = record.get("actual_percent_move")

            if actual_direction is None or actual_percent_move is None:
                continue

            rows.append({
                "Return": features.get("return"),
                "MA5": features.get("ma5"),
                "MA20": features.get("ma20"),
                "Volatility": features.get("volatility"),
                "Volume_Change": features.get("volume_change"),
                "BERT_Sentiment": features.get("bert_sentiment", 0),
                "Target": 1 if actual_direction == "UP" else 0,
                "Target_Return": actual_percent_move / 100
            })

    df = pd.DataFrame(rows)

    df = df.replace([np.inf, -np.inf], np.nan)
    df.dropna(inplace=True)

    return df


def train_models(df):
    if df.empty:
        raise Exception(
            "No completed history records found yet. Make predictions today and run this after next trading day."
        )

    if len(df) < 5:
        print("Warning: Very small history dataset. Model may not be reliable yet.")

    X = df[FEATURES]
    y_direction = df["Target"]
    y_return = df["Target_Return"]

    if len(df) < 10:
        X_train = X
        y_direction_train = y_direction
        y_return_train = y_return
        X_test = X
        y_direction_test = y_direction
    else:
        X_train, X_test, y_direction_train, y_direction_test, y_return_train, y_return_test = train_test_split(
            X,
            y_direction,
            y_return,
            test_size=0.2,
            random_state=42
        )

    direction_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42
    )

    return_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )

    direction_model.fit(X_train, y_direction_train)
    return_model.fit(X_train, y_return_train)

    predictions = direction_model.predict(X_test)
    accuracy = accuracy_score(y_direction_test, predictions)

    joblib.dump(direction_model, DIRECTION_MODEL_PATH)
    joblib.dump(return_model, RETURN_MODEL_PATH)

    print(f"Models trained from history.")
    print(f"History rows used: {len(df)}")
    print(f"Direction accuracy on history data: {accuracy:.2f}")
    print("Saved:")
    print(f"- {DIRECTION_MODEL_PATH}")
    print(f"- {RETURN_MODEL_PATH}")


def main():
    update_history_with_actuals()

    history_df = build_training_data_from_history()

    train_models(history_df)


if __name__ == "__main__":
    main()