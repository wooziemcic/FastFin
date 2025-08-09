from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

def aggregate_sentiment(headlines: list[str]) -> dict:
    """
    Aggregate sentiment across multiple headlines.
    Returns: {'avg_compound': float, 'buy_hold_sell': str, 'details': list[dict]}
    """
    results = []
    for h in headlines:
        r = analyze_sentiment(h)
        r["text"] = h
        results.append(r)

    if not results:
        return {"avg_compound": 0.0, "buy_hold_sell": "Hold", "details": []}

    avg_compound = sum(r["compound"] for r in results) / len(results)

    if avg_compound >= 0.1:
        label = "Buy"
    elif avg_compound <= -0.1:
        label = "Sell"
    else:
        label = "Hold"

    return {"avg_compound": avg_compound, "buy_hold_sell": label, "details": results}


# Finance-focused lexicon tweaks (minimal, high-signal terms)
finance_words = {
    "record-breaking": 2.0,
    "surge": 2.0,
    "surges": 2.0,
    "plunge": -2.0,
    "plunges": -2.0,
    "investigation": -1.5,
    "probe": -1.5,
    "scandal": -2.0,
    "beat": 1.5,
    "miss": -1.5,
    "downgrade": -2.0,
    "downgrades": -2.0,
    "upgrade": 2.0,
    "upgrades": 2.0,
    "guidance raised": 1.8,
    "guidance cut": -1.8,
    "lawsuit": -1.5,
    "antitrust": -1.5
}
analyzer.lexicon.update(finance_words)

def analyze_sentiment(text: str) -> dict:
    """
    Analyze sentiment using VADER.
    Returns: dict with 'compound', 'buy_hold_sell', and raw scores
    """
    if not text or not text.strip():
        return {"compound": 0.0, "buy_hold_sell": "Hold", "scores": {}}
    
    scores = analyzer.polarity_scores(text)
    compound = scores['compound']

    if compound >= 0.1:
        label = "Buy"
    elif compound <= -0.1:
        label = "Sell"
    else:
        label = "Hold"

    return {
        "compound": compound,
        "buy_hold_sell": label,
        "scores": scores
    }


if __name__ == "__main__":
    sample_news = [
        "Apple stock surges after record-breaking earnings",
        "Apple announces $100B buyback; guidance raised",
        "Apple faces antitrust probe in EU over App Store fees"
    ]
    agg = aggregate_sentiment(sample_news)
    print("Aggregate:", agg["buy_hold_sell"], round(agg["avg_compound"], 4))
    for r in agg["details"]:
        print(" -", r["buy_hold_sell"], round(r["compound"], 4), ":", r["text"])

