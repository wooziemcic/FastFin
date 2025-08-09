# news_sources/google_rss.py
import feedparser
from urllib.parse import quote

def get_google_news(ticker: str, n: int = 3):
    """
    Fetch top Google News RSS items for a ticker.
    Returns list[dict]: [{'title','link','published'}]
    """
    query = quote(f'"{ticker}" stock')
    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)

    items = []
    for entry in feed.entries[:n]:
        items.append({
            "title": entry.get("title", "").strip(),
            "link": entry.get("link", "").strip(),
            "published": entry.get("published", "")
        })
    return items
