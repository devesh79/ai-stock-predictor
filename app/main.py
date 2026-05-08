from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

import pandas as pd
import requests
from io import StringIO
from fastapi import Query

from app.model import predict_stock_direction
from app.web_content import get_stock_news_content
from app.hf_sentiment import get_hf_stock_sentiment
from app.history import save_prediction, load_history

app = FastAPI(title="GPT Stock Predictor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(url, headers=headers)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    sp500 = tables[0]

    tech_stocks = sp500[
    sp500["GICS Sector"] == "Information Technology"
    ]

    tickers = tech_stocks["Symbol"].tolist()

    tickers = [ticker.replace(".", "-") for ticker in tickers]

    return tickers


class StockRequest(BaseModel):
    ticker: str

@app.get("/history")
def history():
    return load_history()

@app.post("/predict")
def predict(request: StockRequest):
    try:
        web_content = get_stock_news_content(request.ticker)

        hf_sentiment = get_hf_stock_sentiment(web_content)

        prediction = predict_stock_direction(
            request.ticker,
            hf_sentiment["sentiment_score"]
        )

        result = {
            "ticker": request.ticker.upper(),
            "web_content_used": web_content,
            "news_sentiment": hf_sentiment,
            "prediction": prediction,
            "latest_close": prediction.get("latest_close")
        }

        save_prediction(result)

        return result

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/scan-sp500")
def scan_sp500(limit: int = Query(default=5)):
    try:
        tickers = get_sp500_tickers()

        results = []

        for ticker in tickers:
            try:
                web_content = get_stock_news_content(ticker)
                hf_sentiment = get_hf_stock_sentiment(web_content)

                prediction = predict_stock_direction(
                    ticker,
                    hf_sentiment["sentiment_score"]
                )

                estimated_move = prediction.get("estimated_percent_move", 0)

                prediction["reason"] = (
                    f"Model predicts {prediction['prediction']} with "
                    f"{round(prediction['confidence'] * 100)}% confidence and "
                    f"estimated move of {estimated_move}%."
                )

                history_record = {
                "source": "sp500_scanner",
                "ticker": ticker.upper(),
                "web_content_used": web_content,
                "bert_sentiment": hf_sentiment,
                "prediction": prediction,
                "today_close": prediction.get("latest_close")
                }

                save_prediction(history_record)

                results.append(prediction)

            except Exception as e:
                print(f"Skipping {ticker}: {e}")

        results = sorted(
            results,
            key=lambda x: abs(x.get("estimated_percent_move", 0)) * x.get("confidence", 0),
            reverse=True
        )

        return {
            "count": len(results[:limit]),
            "results": results[:limit]
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))