# nlp/topics.py
from __future__ import annotations
import re
from typing import Dict, List, Tuple

# Each topic has a list of regexes. Keep them precise and finance-y.
# You can tune or extend these over time.
TOPIC_PATTERNS: Dict[str, List[re.Pattern]] = {
    "earnings": [
        re.compile(r"\b(Q[1-4]|quarter(?:ly)?)\s+(results|earnings|report)\b", re.I),
        re.compile(r"\b(earnings|results)\s+(call|preview|outlook|report)\b", re.I),
        re.compile(r"\bEPS\b", re.I),
        re.compile(r"\b(revenue|sales)\b", re.I),
        re.compile(r"\b(beat|beats|miss|misses)\b", re.I),
        re.compile(r"\b(ahead of|before|pre-?)\s+earnings\b", re.I),
    ],
    "guidance": [
        re.compile(r"\bguidance\s+(raised|lifted|hiked|updated|cut|lowered|slashed)\b", re.I),
        re.compile(r"\b(outlook|forecast)\s+(raised|cut|lowered|trimmed|revised)\b", re.I),
        re.compile(r"\bprelim(?:inary)?\s+(results|outlook)\b", re.I),
    ],
    "analyst_rating": [
        # Guarded below to avoid clickbait like "Sell this stock"
        re.compile(r"\b(upgrade|downgrade|reiterate[sd]?|initiates?\s+coverage)\b", re.I),
        re.compile(r"\b(price\s+target|pt)\b", re.I),
        re.compile(r"\b(overweight|underweight|outperform|underperform|equal[-\s]?weight)\b", re.I),
        re.compile(r"\b(rating|recommendation)\b", re.I),
    ],
    "m&a": [
        re.compile(r"\b(acquires?|acquisition|merger|to\s+buy|to\s+merge|takeover|buyout)\b", re.I),
        re.compile(r"\b(spin[-\s]?off|divestiture|asset\s+sale)\b", re.I),
    ],
    "litigation": [
        re.compile(r"\b(lawsuit|sues?|sued|class[-\s]?action|settlement|patent\s+dispute)\b", re.I),
        re.compile(r"\b(antitrust|cartel|monopoly)\b", re.I),
    ],
    "regulatory": [
        re.compile(r"\b(SEC|FTC|DoJ|CMA|EU\s*Commission|CFTC|regulator|regulatory)\b", re.I),
        re.compile(r"\b(probe|investigation|inquiry|charges?|fines?)\b", re.I),
    ],
    "product": [
        re.compile(r"\b(launches?|unveils?|introduces?)\b", re.I),
        re.compile(r"\b(product|platform|service|feature|device|chip|model)\b", re.I),
    ],
    "outage_cyber": [
        re.compile(r"\b(outage|downtime|service\s+disruption)\b", re.I),
        re.compile(r"\b(cyber(?:security)?|breach|ransomware|hack(ed|ing)?)\b", re.I),
    ],
    "buyback_dividend": [
        re.compile(r"\b(share\s*repurchase|buyback|authorization)\b", re.I),
        re.compile(r"\b(dividend|payout|distribution)\b", re.I),
    ],
    "leadership": [
        re.compile(r"\b(CEO|CFO|COO|chief\s+\w+)\b", re.I),
        re.compile(r"\b(resigns?|steps\s+down|appoints?|names?)\b", re.I),
    ],
    "macro_sector": [
        re.compile(r"\b(sector|industry|market|macro|inflation|rates|yields?)\b", re.I),
        re.compile(r"\b(OPEC|Fed|FOMC|ECB|BOE|PBoC)\b", re.I),
    ],
    "press_release": [
        re.compile(r"\bpress\s+release\b", re.I),
    ],

    # Added to improve coverage on your real headlines
    "insider_transactions": [
        re.compile(r"\b(insider|director|officer)\s+(buys?|purchases?|sells?|sold)\b", re.I),
        re.compile(r"\bform\s+4\b", re.I),
    ],
    "price_action": [
        re.compile(r"\b(stock|shares?)\s+(jump|jumps|soar|soars|surge|surges|rise|rises|pop|pops|climb|climbs|"
                   r"fall|falls|drop|drops|slump|slumps|slide|slides|tumble|tumbles)\b", re.I),
        re.compile(r"\b(up|down)\s+\d+(\.\d+)?%\b", re.I),
        re.compile(r"\b(is|are)\s+up\s+today\b", re.I),
    ],
    "technicals": [
        re.compile(r"\bgolden\s+cross\b", re.I),
        re.compile(r"\bdeath\s+cross\b", re.I),
        re.compile(r"\bRSI\b", re.I),
        re.compile(r"\bMACD\b", re.I),
        re.compile(r"\b(support|resistance)\b", re.I),
    ],
}

# Guard: require true analyst context (avoid "Sell the stock" style clickbait)
_ANALYST_CONTEXT = re.compile(
    r"\b(upgrade|downgrade|reiterate[sd]?|initiates?\s+coverage|price\s+target|pt|rating|recommendation|"
    r"overweight|underweight|outperform|underperform|equal[-\s]?weight)\b",
    re.I
)

def _is_true_analyst_rating(text: str) -> bool:
    return bool(_ANALYST_CONTEXT.search(text or ""))

def tag_topics(text: str) -> Tuple[List[str], Dict[str, List[str]]]:
    """
    Returns (topics, evidence) where evidence maps topic -> matched phrases.
    """
    topics: List[str] = []
    evidence: Dict[str, List[str]] = {}
    t = text or ""
    for topic, pats in TOPIC_PATTERNS.items():
        hits: List[str] = []
        for p in pats:
            m = p.search(t)
            if m:
                # capture a short snippet as evidence
                span = m.group(0)
                hits.append(span)
        if hits:
            # apply guard for analyst_rating to reduce false positives
            if topic == "analyst_rating" and not _is_true_analyst_rating(t):
                continue
            topics.append(topic)
            evidence[topic] = hits
    # Light post-filter: if 'macro_sector' appears but company/ticker was strong,
    # you'll later weight it down in the weighting stage; we keep the tag here.
    return topics, evidence

def enrich_with_topics(items: List[Dict]) -> List[Dict]:
    """
    Mutates/enriches each dict-like item with 'topics' and 'topic_evidence'.
    Input is the output from enrich_with_relevance (dicts).
    """
    out: List[Dict] = []
    for it in items:
        topics, ev = tag_topics(it.get("display_title", ""))
        row = dict(it)
        row["topics"] = topics
        row["topic_evidence"] = ev
        out.append(row)
    return out
