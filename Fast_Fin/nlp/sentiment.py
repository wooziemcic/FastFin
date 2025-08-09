# nlp/sentiment.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import hashlib

from utils.caching import load_cache, save_cache
from utils.risk_calculator import analyze_sentiment as vader_analyze  # fallback

# Optional / lazy FinBERT imports
_HAS_TRANSFORMERS = True
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
except Exception:
    _HAS_TRANSFORMERS = False

# Choose a FinBERT checkpoint (both are common; pick one you prefer)
_FINBERT_MODEL_ID = "ProsusAI/finbert"  # alternative: "yiyanghkust/finbert-tone"

@dataclass
class SentimentResult:
    polarity: float           # -1..+1
    label: str                # "Buy" | "Hold" | "Sell"
    provider: str             # "finbert" | "vader"
    raw: Dict                 # raw details (scores, probs, etc.)

def _label_from_polarity(p: float) -> str:
    if p >= 0.10:
        return "Buy"
    if p <= -0.10:
        return "Sell"
    return "Hold"

class SentimentEngine:
    def __init__(self, use_finbert: bool = True, cache_ttl_minutes: int = 30):
        self.use_finbert = use_finbert and _HAS_TRANSFORMERS
        self.cache_ttl = cache_ttl_minutes * 60
        self._tokenizer = None
        self._model = None
        if self.use_finbert:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(_FINBERT_MODEL_ID)
                self._model = AutoModelForSequenceClassification.from_pretrained(_FINBERT_MODEL_ID)
                self._model.eval()
            except Exception:
                # if model load fails, fallback silently
                self.use_finbert = False

    def _cache_key(self, text: str) -> str:
        h = hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()
        provider = "finbert" if self.use_finbert else "vader"
        return f"sent:{provider}:{h}"

    @torch.no_grad()
    def _finbert_score(self, text: str) -> Optional[SentimentResult]:
        if not self._model or not self._tokenizer:
            return None
        # FinBERT labels vary by checkpoint; commonly: 0=negative,1=neutral,2=positive
        inputs = self._tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
        outputs = self._model(**inputs)
        logits = outputs.logits.squeeze(0)
        probs = torch.softmax(logits, dim=-1).tolist()

        # map probs -> polarity in [-1,1]
        # assume order [negative, neutral, positive]
        neg, neu, pos = probs[0], probs[1], probs[2]
        polarity = pos - neg  # centered, ignores neutral mass (keeps sign strength tight)
        # light scaling so extremes get closer to +/-1 when confident
        # (already bounded as pos,neg ∈ [0,1])
        label = _label_from_polarity(polarity)
        return SentimentResult(
            polarity=float(polarity),
            label=label,
            provider="finbert",
            raw={"probs": {"neg": neg, "neu": neu, "pos": pos}}
        )

    def _vader_score(self, text: str) -> SentimentResult:
        v = vader_analyze(text or "")
        compound = float(v.get("compound", 0.0))  # already -1..+1
        label = v.get("buy_hold_sell") or _label_from_polarity(compound)
        return SentimentResult(
            polarity=compound,
            label=label,
            provider="vader",
            raw=v
        )

    def score(self, text: str) -> SentimentResult:
        if not text or not text.strip():
            return SentimentResult(0.0, "Hold", "none", {"error": "empty"})

        key = self._cache_key(text)
        cached = load_cache(key, ttl_seconds=self.cache_ttl)
        if cached is not None:
            return SentimentResult(
                polarity=float(cached["polarity"]),
                label=cached["label"],
                provider=cached["provider"],
                raw=cached.get("raw", {})
            )

        if self.use_finbert:
            try:
                res = self._finbert_score(text)
                if res is None:
                    res = self._vader_score(text)
            except Exception:
                res = self._vader_score(text)
        else:
            res = self._vader_score(text)

        save_cache(key, {"polarity": res.polarity, "label": res.label, "provider": res.provider, "raw": res.raw})
        return res
