# nlp/weights.py
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Tuple

# -------- Config (tunable) --------
HALF_LIFE_HOURS = 18  # recency half-life for headline weight
LABEL_THRESHOLDS = (-0.10, 0.10)  # (sell, buy) bounds on final score

# Topic impact multipliers (aligns with nlp/topics.py)
TOPIC_MULTIPLIERS: Dict[str, float] = {
    "earnings": 1.4,
    "guidance": 1.4,
    "analyst_rating": 1.2,
    "m&a": 1.2,
    "litigation": 1.3,
    "regulatory": 1.2,
    "product": 1.1,
    "outage_cyber": 1.2,
    "buyback_dividend": 1.1,
    "leadership": 1.0,
    "macro_sector": 0.9,          # usually less ticker-specific
    "press_release": 0.9,         # keep but don't over-weight
    "insider_transactions": 1.0,
    "price_action": 0.9,          # often descriptive, not causal
    "technicals": 0.9,
}

# Source quality tiers (substring match against publisher host/name)
# Tier 3 > Tier 2 > Tier 1 (weights below)
SOURCE_TIERS = {
    3: ("bloomberg", "wsj.com", "wsj", "ft.com", "reuters", "reuters.com", "apnews",
        "cnbc.com", "cnbc", "seekingalpha.com", "marketwatch.com", "financialtimes"),
    2: ("yahoo", "investors.com", "barrons", "fool.com", "zacks", "themotleyfool"),
    1: (),  # everything else
}
TIER_WEIGHTS = {3: 1.00, 2: 0.90, 1: 0.80}

# -------- Helpers --------
def _parse_utc(iso_utc: str) -> datetime:
    try:
        return datetime.strptime(iso_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(tz=timezone.utc)

def recency_weight(published_at_iso: str, now: datetime | None = None, half_life_hours: float = HALF_LIFE_HOURS) -> float:
    now = now or datetime.now(tz=timezone.utc)
    dt = _parse_utc(published_at_iso)
    hours = max(0.0, (now - dt).total_seconds() / 3600.0)
    # Exponential decay: 0.5 weight every half-life
    return 0.5 ** (hours / max(1e-6, half_life_hours))

def source_tier(publisher: str) -> int:
    p = (publisher or "").lower()
    for tier, keys in SOURCE_TIERS.items():
        for k in keys:
            if k and k in p:
                return tier
    return 1

def source_weight(publisher: str) -> float:
    return TIER_WEIGHTS.get(source_tier(publisher), 0.8)

def topic_weight(topics: list[str]) -> float:
    if not topics:
        return 1.0
    w = 1.0
    for t in topics:
        w *= TOPIC_MULTIPLIERS.get(t, 1.0)
    # cap to avoid runaway multiplication if many tags hit
    return min(w, 1.6)

def relevance_weight(relevance_score: float) -> float:
    # Map 0..1 -> 0.5..1.0 (nothing irrelevant should sneak here; Step 2 filters)
    r = max(0.0, min(1.0, float(relevance_score)))
    return 0.5 + 0.5 * r

def label_from_score(s: float) -> str:
    lo, hi = LABEL_THRESHOLDS
    if s >= hi:
        return "Buy"
    if s <= lo:
        return "Sell"
    return "Hold"