# nlp/relevance.py
from __future__ import annotations
import re
from dataclasses import asdict
from typing import Dict, List, Tuple
from datetime import datetime, timezone
from urllib.parse import urlparse

from .ingest import NewsItem

# Common suffixes to strip from company names for aliasing
_CORP_SUFFIXES = (
    r"\binc\b\.?", r"\bincorporated\b", r"\bcorp\b\.?", r"\bcorporation\b",
    r"\bco\b\.?", r"\bcompany\b", r"\bplc\b", r"\bltd\b\.?", r"\blimited\b",
    r"\bnv\b", r"\bs\.?a\.?\b", r"\bag\b", r"\bse\b", r"\bspa\b",
)

# Contexts that often indicate non-financial usage or unrelated topics
_NEG_CONTEXT = re.compile(
    r"\b(NBA|NFL|MLS|UEFA|Oscars|Grammys|TikTok trend|celebrity|actor|actress|"
    r"movie review|music video|festival)\b",
    flags=re.IGNORECASE
)

_WS = re.compile(r"\s+")

def _normalize_name(name: str) -> str:
    name = name or ""
    name = name.lower().strip()
    name = _WS.sub(" ", name)
    # strip corp suffixes
    for suf in _CORP_SUFFIXES:
        name = re.sub(suf, "", name, flags=re.IGNORECASE)
    return name.strip(" ,.-")

def _make_aliases(company_name: str, ticker: str) -> List[str]:
    """
    Build a small alias set: primary name (normalized), name without punctuation,
    first token if multiword (e.g., 'Johnson' for Johnson & Johnson),
    and the ticker itself.
    """
    nm = _normalize_name(company_name)
    aliases = {nm}

    # simple punctuation-less version (e.g., "johnson & johnson" -> "johnson johnson")
    aliases.add(re.sub(r"[&/]", " ", nm))
    aliases.add(re.sub(r"[^\w\s]", " ", nm))

    # first token heuristic (helps 'Johnson & Johnson' -> 'johnson')
    toks = nm.split()
    if toks:
        aliases.add(toks[0])

    # add ticker (exact, uppercase)
    aliases.add(ticker.upper())

    # prune very short aliases (<=2 chars) except ticker
    aliases = {a for a in aliases if (len(a) > 2 or a == ticker.upper())}

    return sorted({a.strip() for a in aliases if a.strip()})

def _contains_alias(text: str, aliases: List[str]) -> Tuple[bool, int]:
    """
    Check if text contains any alias. Returns (found, strength):
    strength favors exact multiword matches > single token > ticker-only.
    """
    t = text.lower()
    best = 0
    for a in aliases:
        if a.isupper():  # ticker
            # require exact ticker with word boundaries or parentheses
            if re.search(rf"(\(|\b){re.escape(a)}(\)|\b)", text):
                best = max(best, 3)
        else:
            # multiword exact phrase
            if " " in a and re.search(rf"\b{re.escape(a)}\b", t):
                best = max(best, 4)
            # single token
            elif re.search(rf"\b{re.escape(a)}\b", t):
                best = max(best, 2)
    return (best > 0, best)

def _publisher_tier(publisher: str) -> int:
    host = (publisher or "").lower()
    # light heuristic; can externalize into config later
    tier1 = ("bloomberg", "wsj.com", "wsj", "ft.com", "reuters", "reuters.com",
             "cnbc.com", "cnbc", "seekingalpha.com", "marketwatch.com")
    host_only = host.split(":")[0].split("/")[-1]
    if any(h in host for h in tier1) or host_only in tier1:
        return 2
    return 1

def score_relevance(item: NewsItem, company_name: str, ticker: str) -> Dict:
    """
    Returns a dict with:
      - relevance_score (0..1)
      - entities: {"aliases_hit": [...], "ticker_hit": bool}
      - flags: {"neg_context": bool}
    """
    display = item.display_title or ""
    aliases = _make_aliases(company_name, ticker)
    found, strength = _contains_alias(display, aliases)

    ticker_hit = bool(re.search(rf"(\(|\b){re.escape(ticker.upper())}(\)|\b)", display))
    neg_ctx = bool(_NEG_CONTEXT.search(display))

    base = 0.0
    if found:
        base += 0.5
        base += 0.1 * (strength - 1)  # boost for stronger matches
    if ticker_hit:
        base += 0.3
    # publisher tier gives small boost
    base += 0.05 * (_publisher_tier(item.publisher))

    if neg_ctx:
        base -= 0.3

    # clamp 0..1
    rel = max(0.0, min(1.0, base))

    return {
        "relevance_score": rel,
        "entities": {
            "aliases_hit": [a for a in aliases if re.search(rf"\b{re.escape(a.lower())}\b", display.lower())],
            "ticker_hit": ticker_hit,
        },
        "flags": {"neg_context": neg_ctx},
    }

def enrich_with_relevance(
    items: List[NewsItem],
    company_name: str,
    ticker: str,
    threshold: float = 0.50
) -> List[Dict]:
    """
    Adds relevance metadata and filters by threshold.
    Returns list of dicts that include original fields + relevance fields.
    """
    enriched: List[Dict] = []
    for it in items:
        meta = score_relevance(it, company_name, ticker)
        row = asdict(it)
        row.update(meta)
        enriched.append(row)

    # sort newest first, then relevance
    enriched.sort(key=lambda x: (x["published_at"], x["relevance_score"]), reverse=True)
    return [e for e in enriched if e["relevance_score"] >= threshold]
