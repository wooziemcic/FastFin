# nlp/ingest.py
from __future__ import annotations
import re, html, hashlib
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import List, Dict
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode

from news_sources.google_rss import get_google_news
from news_sources.bing_rss import get_bing_news
from utils.caching import load_cache, save_cache

# ---------- Public datatypes ----------
@dataclass
class NewsItem:
    ticker: str
    display_title: str
    norm_title: str
    url: str
    publisher: str
    published_at: str   # ISO 8601 UTC (e.g., "2025-08-09T12:31:00Z")
    source: str         # "Google News" | "Bing News" | etc.
    sig: str            # 64-bit simhash as hex

# ---------- Helpers ----------
_ws_re = re.compile(r"\s+")
_source_suffix_re = re.compile(r"\s+[-–—]\s+[^|]+$")  # " ... — Bloomberg"
_quotes_re = re.compile(r"[“”]")

def _clean_title(t: str) -> str:
    # keep a human version
    t = html.unescape(t or "").strip()
    # sometimes feeds add site at the end: "Title — Reuters"
    t = _source_suffix_re.sub("", t)
    # normalize whitespace and quotes
    t = _ws_re.sub(" ", t)
    t = _quotes_re.sub('"', t)
    return t

def _normalize_for_hash(t: str) -> str:
    # lowercase, strip punctuation-ish, collapse numbers to a token to reduce tiny changes
    t = t.lower()
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\d+", " <num> ", t)
    t = _ws_re.sub(" ", t).strip()
    return t

def _canonicalize_url(u: str) -> str:
    if not u:
        return ""
    try:
        pr = urlparse(u)
        # drop tracking parameters (utm_*, fbclid, etc.)
        qs = [(k, v) for k, v in parse_qsl(pr.query, keep_blank_values=True)
              if not (k.startswith("utm_") or k in {"fbclid", "gclid", "ocid"})]
        pr = pr._replace(query=urlencode(qs))
        # normalize scheme/host lower
        pr = pr._replace(scheme=pr.scheme.lower(), netloc=pr.netloc.lower())
        return urlunparse(pr)
    except Exception:
        return u

def _parse_time(s: str) -> datetime:
    # feedparser often gives RFC822-like strings; be lenient and fallback to now
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return datetime.now(tz=timezone.utc)

# Simple 64-bit simhash for near-duplicate detection (no extra deps)
def _simhash(text: str) -> int:
    tokens = text.split()
    if not tokens:
        return 0
    v = [0]*64
    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        for i in range(64):
            v[i] += 1 if (h >> i) & 1 else -1
    out = 0
    for i in range(64):
        if v[i] > 0:
            out |= (1 << i)
    return out

def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()

# ---------- Ingest ----------
def _collect_from_sources(ticker: str, per_source: int) -> List[Dict]:
    sources = [
        ("Google News", get_google_news),
        ("Bing News", get_bing_news),
        # Add more here later: Yahoo, curated RSS, etc.
    ]
    items: List[Dict] = []
    for name, fn in sources:
        try:
            for raw in fn(ticker, n=per_source):
                raw = dict(raw)
                raw["_source_name"] = name
                items.append(raw)
        except Exception:
            continue
    return items

def _normalize_item(ticker: str, raw: Dict) -> NewsItem:
    display_title = _clean_title(raw.get("title", ""))
    norm_title = _normalize_for_hash(display_title)
    url = _canonicalize_url(raw.get("link", ""))
    # Some feeds include publisher in title; we'll also try hostname
    publisher = ""
    if "source" in raw:  # unused now, placeholder
        publisher = str(raw.get("source") or "").strip()
    if not publisher:
        try:
            host = urlparse(url).netloc
            publisher = host.split(":")[0]
        except Exception:
            publisher = ""
    dt = _parse_time(raw.get("published") or raw.get("updated") or "")
    sig_int = _simhash(norm_title)
    return NewsItem(
        ticker=ticker,
        display_title=display_title,
        norm_title=norm_title,
        url=url,
        publisher=publisher,
        published_at=dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        source=str(raw.get("_source_name", "")),
        sig=f"{sig_int:016x}",
    )

def _deduplicate(items: List[NewsItem], max_distance: int = 4) -> List[NewsItem]:
    # remove near-duplicates based on simhash Hamming distance
    kept: List[NewsItem] = []
    sigs: List[int] = []
    for it in items:
        si = int(it.sig, 16)
        duplicate = any(_hamming(si, sj) <= max_distance for sj in sigs)
        if not duplicate:
            kept.append(it)
            sigs.append(si)
    return kept

def fetch_news_bundle(
    ticker: str,
    per_source: int = 5,
    cache_ttl_minutes: int = 5
) -> List[NewsItem]:
    """
    Returns a clean, deduped, cached list of NewsItem for this ticker.
    """
    cache_key = f"newsbundle:{ticker}:{per_source}"
    cached = load_cache(cache_key, ttl_seconds=cache_ttl_minutes * 60)
    if cached is not None:
        return [NewsItem(**obj) for obj in cached]

    raws = _collect_from_sources(ticker, per_source=per_source)
    normalized = [_normalize_item(ticker, r) for r in raws if r.get("title")]
    # sort newest first before dedup (keeping the first seen)
    normalized.sort(key=lambda x: x.published_at, reverse=True)
    deduped = _deduplicate(normalized, max_distance=4)

    payload = [asdict(x) for x in deduped]
    save_cache(cache_key, payload)
    return deduped
