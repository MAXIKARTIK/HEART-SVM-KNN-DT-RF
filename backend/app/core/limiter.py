"""Redis fixed-window rate limiting (Requirement 12).

Per-key (default 60/min) and per-IP (default 30/min, SPA proxy path) limits. Exceeding a
window returns HTTP 429 until the one-minute window resets. Fails open if Redis is
unreachable so a Redis outage degrades to "no limiting" rather than an outage.
"""

from __future__ import annotations

import logging

from app.core.config import get_settings

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60


class RateLimiter:
    def __init__(self, client):
        self.client = client

    def allow(self, identity: str, limit: int, window: int = WINDOW_SECONDS) -> bool:
        """Increment the window counter; return True if the request is within ``limit``."""
        key = f"ratelimit:{identity}"
        try:
            count = self.client.incr(key)
            if count == 1:
                self.client.expire(key, window)
            return count <= limit
        except Exception as exc:  # noqa: BLE001 - fail open on Redis errors
            logger.warning("Rate limiter unavailable (%s); allowing request", exc)
            return True


def _make_client():
    import redis

    return redis.Redis.from_url(get_settings().redis_url)


_rate_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter(_make_client())
    return _rate_limiter


def set_rate_limiter(limiter: RateLimiter | None) -> None:
    """Override the singleton (used in tests with fakeredis)."""
    global _rate_limiter
    _rate_limiter = limiter
