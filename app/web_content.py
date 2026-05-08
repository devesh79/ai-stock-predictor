import yfinance as yf


def get_stock_news_content(ticker: str, max_articles: int = 5) -> str:
    ticker = ticker.upper().strip()

    try:
        search = yf.Search(ticker, news_count=max_articles)
        news_items = search.news
    except Exception:
        news_items = []

    if not news_items:
        return f"No recent news found for {ticker}."

    content_parts = []

    for item in news_items[:max_articles]:
        title = item.get("title") or "No title available"
        publisher = item.get("publisher") or item.get("providerPublishTime") or "Unknown publisher"
        summary = item.get("summary") or item.get("description") or item.get("content") or ""
        link = item.get("link") or item.get("url") or ""

        article_text = f"Title: {title}\nPublisher: {publisher}"

        if summary:
            article_text += f"\nSummary: {summary}"

        if link:
            article_text += f"\nLink: {link}"

        content_parts.append(article_text)

    return "\n\n".join(content_parts)