"""Shared API dependencies: auth + rate limiting composition."""

from __future__ import annotations

from fastapi import Depends, HTTPException, status

from app.core.config import get_settings
from app.core.limiter import get_rate_limiter
from app.core.security import hash_key, require_api_key


def enforce_key_rate_limit(api_key: str = Depends(require_api_key)) -> str:
    """Require a valid API key AND enforce the per-key request-rate limit (Requirement 12)."""
    settings = get_settings()
    limiter = get_rate_limiter()
    identity = f"key:{hash_key(api_key)}"
    if not limiter.allow(identity, settings.rate_limit_per_key_per_min):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded; retry after the window resets",
        )
    return api_key
