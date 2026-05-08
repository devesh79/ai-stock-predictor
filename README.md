# 🚀 AI Stock Market Predictor

## Overview
An end-to-end AI system that predicts stock direction and movement using:
- Technical indicators
- Financial news sentiment (FinBERT)
- Machine learning models
- Self-learning feedback loop

## Features
- 📈 Predicts UP/DOWN direction
- 📊 Estimates % move and target price
- 🧠 FinBERT sentiment analysis
- 🔍 S&P 500 scanner (Top 5 signals)
- 📋 Prediction history dashboard
- 🔁 Self-learning retraining pipeline

## Architecture
User Input → Market Data → Sentiment → ML Models → Prediction → History → Retraining

## Tech Stack
- Python (FastAPI)
- scikit-learn
- Transformers (FinBERT)
- yfinance
- Pandas, NumPy
- HTML + JavaScript

## Run
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_model.py
python -m uvicorn app.main:app --reload
```

Open index.html in browser

## Workflow
- Day 1: Predictions saved
- Day 2: Evaluate + retrain

## Disclaimer
Educational project only. Not financial advice.
