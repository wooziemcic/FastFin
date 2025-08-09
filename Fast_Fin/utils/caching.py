from __future__ import annotations
import json, os, time, hashlib
from pathlib import Path
from typing import Any

CACHE_DIR = Path("data/.cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _key_to_filename(key: str) -> Path:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"

def load_cache(key: str, ttl_seconds: int) -> Any | None:
    p = _key_to_filename(key)
    if not p.exists():
        return None
    try:
        age = time.time() - p.stat().st_mtime
        if age > ttl_seconds:
            return None
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def save_cache(key: str, data: Any) -> None:
    p = _key_to_filename(key)
    try:
        with p.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception:
        pass
