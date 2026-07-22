"""Redis-backed cache for model metadata and explanation results (Requirement 12.4-12.5).

Fails open (returns None / no-ops) if Redis is unavailable.
"""

from __future__ import annotations

import json
import logging

from app.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_TTL = 3600


class Cache:
    def __init__(self, client):
        self.client = client

    def get_json(self, key: str):
        try:
            value = self.client.get(key)
            return json.loads(value) if value else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cache get failed (%s)", exc)
            return None

    def set_json(self, key: str, value, ttl: int = DEFAULT_TTL) -> None:
        try:
            self.client.set(key, json.dumps(value), ex=ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cache set failed (%s)", exc)


def _make_client():
    import redis

    return redis.Redis.from_url(get_settings().redis_url)


_cache: Cache | None = None


def get_cache() -> Cache:
    global _cache
    if _cache is None:
        _cache = Cache(_make_client())
    return _cache


def set_cache(cache: Cache | None) -> None:
    global _cache
    _cache = cache
