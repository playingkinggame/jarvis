"""Tiny TTL caches shared by the realtime tools.

Weather and quotes change quickly (60 s); search results and news are cached for
ten minutes so repeated chat questions do not burn provider quota.
"""

from __future__ import annotations

from typing import Any

from cachetools import TTLCache

_TTLS = {"weather": 60, "quote": 60, "search": 600, "news": 600, "crypto": 60, "fx": 600, "page": 300}
_CACHES: dict[str, TTLCache[str, Any]] = {name: TTLCache(maxsize=128, ttl=ttl) for name, ttl in _TTLS.items()}


def get(kind: str, key: str) -> Any | None:
    """Return a cached value when it has not expired."""
    return _CACHES.get(kind, TTLCache(maxsize=0, ttl=0)).get(key)


def put(kind: str, key: str, value: Any) -> None:
    """Store a value under ``key`` using that category's TTL."""
    cache = _CACHES.get(kind)
    if cache is not None:
        cache[key] = value


def clear() -> None:
    """Drop everything (used by tests and manual refreshes)."""
    for cache in _CACHES.values():
        cache.clear()
