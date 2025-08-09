# nlp/aggregate.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple
from statistics import mean
from datetime import datetime, timezone

from .weights import (
    recency_weight, source_weight, topic_weight, relevance_weight,
    label_from_score, HALF_LIFE_HOURS
)

@dataclass
class ItemScore:
    title: str
    publisher: str
    published_at: str
    link: str
    topics: List[str]
    relevance: float
    polarity: float
    provider: str
    w_recency: float
    w_source: float
    w_topic: float
    w_relevance: float
    weight: float
    weighted_score: float

def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)

def score_items(items: List[Dict], sent_engine) -> List[ItemScore]:
    """
    Compute sentiment polarity and weights for each item.
    Items are dicts produced by Step 2+3 (relevance + topics).
    """
    out: List[ItemScore] = []
    for it in items:
        title = it.get("display_title", "")
        res = sent_engine.score(title)
        w_r = recency_weight(it.get("published_at", ""))
        w_s = source_weight(it.get("publisher", "") or it.get("source", ""))
        w_t = topic_weight(it.get("topics", []))
        w_rel = relevance_weight(it.get("relevance_score", 0.6))
        weight = w_r * w_s * w_t * w_rel
        out.append(ItemScore(
            title=title,
            publisher=it.get("publisher", "") or it.get("source", ""),
            published_at=it.get("published_at", ""),
            link=it.get("url", ""),
            topics=it.get("topics", []),
            relevance=float(it.get("relevance_score", 0.6)),
            polarity=float(res.polarity),
            provider=res.provider,
            w_recency=w_r, w_source=w_s, w_topic=w_t, w_relevance=w_rel,
            weight=weight,
            weighted_score=weight * float(res.polarity)
        ))
    return out

def _effective_weight_mass(scored: List[ItemScore]) -> float:
    return sum(x.weight for x in scored)

def _agreement_ratio(scored: List[ItemScore], final_label: str) -> float:
    # proportion of weight whose unweighted polarity points in the same direction as final_label
    if not scored:
        return 0.0
    if final_label == "Buy":
        agree = sum(x.weight for x in scored if x.polarity >= 0.10)
    elif final_label == "Sell":
        agree = sum(x.weight for x in scored if x.polarity <= -0.10)
    else:
        # Hold: count near-zero polarities as agreement
        agree = sum(x.weight for x in scored if -0.10 < x.polarity < 0.10)
    return agree / max(1e-9, _effective_weight_mass(scored))

def _freshness_factor(scored: List[ItemScore]) -> float:
    # 1.0 if most weight is < 24h old; decays towards ~0.2 beyond that
    if not scored:
        return 0.0
    from .weights import _parse_utc  # internal helper
    now = _now_utc()
    ages = []
    for x in scored:
        dt = _parse_utc(x.published_at)
        hours = max(0.0, (now - dt).total_seconds() / 3600.0)
        ages.append(hours)
    # weight by the weights; use weighted average age
    wsum = _effective_weight_mass(scored)
    wavg_hours = sum(h * s.weight for h, s in zip(ages, scored)) / max(1e-9, wsum)
    # map hours -> [0.2..1.0]
    return max(0.2, min(1.0, 1.0 - (wavg_hours / (2 * HALF_LIFE_HOURS))))

def aggregate(scored: List[ItemScore]) -> Dict:
    if not scored:
        return {
            "final_score": 0.0, "final_label": "Hold", "confidence": 0.0,
            "n_items": 0, "explain": {}, "scored_items": []
        }

    # Weighted mean of polarity
    wsum = _effective_weight_mass(scored)
    final_score = sum(x.weighted_score for x in scored) / max(1e-9, wsum)

    final_label = label_from_score(final_score)

    # Confidence components
    n = len(scored)
    n_component = min(1.0, n / 25.0)  # saturate by 25 items
    agree_component = _agreement_ratio(scored, final_label)
    mass_component = min(1.0, wsum / max(1e-6, n))  # more effective weight vs count
    fresh_component = _freshness_factor(scored)

    confidence = 100.0 * (
        0.35 * n_component +
        0.35 * agree_component +
        0.20 * mass_component +
        0.10 * fresh_component
    )

    # Build a compact explanation
    top_pos = sorted(scored, key=lambda x: x.polarity, reverse=True)[:1]
    top_neg = sorted(scored, key=lambda x: x.polarity)[:1]
    topic_mix: Dict[str, float] = {}
    for x in scored:
        for t in (x.topics or []):
            topic_mix[t] = topic_mix.get(t, 0.0) + x.weight
    # normalize topic mix to 1.0
    mix_sum = sum(topic_mix.values()) or 1.0
    topic_mix = {k: v / mix_sum for k, v in topic_mix.items()}
    tier_info = {
        "tier1_or_2_share": sum(x.weight for x in scored if x.w_source >= 0.90) / max(1e-9, wsum)
    }

    return {
        "final_score": final_score,
        "final_label": final_label,
        "confidence": round(confidence, 1),
        "n_items": n,
        "explain": {
            "top_positive": [asdict(x) for x in top_pos],
            "top_negative": [asdict(x) for x in top_neg],
            "topic_mix": topic_mix,
            "tier_info": tier_info,
            "effective_weight_mass": wsum,
        },
        "scored_items": [asdict(x) for x in scored],
    }
