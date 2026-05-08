from transformers import pipeline
import torch

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="ProsusAI/finbert"
)


def get_hf_stock_sentiment(content: str):
    result = sentiment_pipeline(content[:512])[0]

    label = result["label"].lower()
    score = float(result["score"])

    if label == "positive":
        sentiment_score = 1
    elif label == "negative":
        sentiment_score = -1
    else:
        sentiment_score = 0

    return {
        "sentiment": label,
        "sentiment_score": sentiment_score,
        "confidence": round(score, 2)
    }