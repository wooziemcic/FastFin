# news_sources/bing_rss.py
import feedparser
from urllib.parse import quote

def get_bing_news(ticker: str, n: int = 3):
    """
    Fetch top Bing News RSS items for a ticker.
    Returns list[dict]: [{'title','link','published'}]
    """
    query = quote(f'"{ticker}" stock')
    url = f"https://www.bing.com/news/search?q={query}&format=RSS"
    feed = feedparser.parse(url)

    items = []
    for entry in feed.entries[:n]:
        items.append({
            "title": entry.get("title", "").strip(),
            "link": entry.get("link", "").strip(),
            "published": entry.get("published", "")
        })
    return items
