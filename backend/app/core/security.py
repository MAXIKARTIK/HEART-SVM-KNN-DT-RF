"""API-key authentication (Requirement 11).

Keys are stored hashed (never plaintext). On startup one key is seeded from the ``API_KEY``
env var; the table supports multiple keys for future rotation. A missing/invalid
``X-API-Key`` on a protected endpoint yields HTTP 401.
"""

from __future__ import annotations

import hashlib

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import ApiKey
from app.db.session import get_db

API_KEY_HEADER = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def hash_key(raw_key: str) -> str:
    """Deterministic SHA-256 hash used for storage and lookup."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def seed_api_key(db: Session) -> None:
    """Seed the configured API key (hashed) if it is not already present. Idempotent."""
    settings = get_settings()
    hashed = hash_key(settings.api_key)
    existing = db.execute(select(ApiKey).where(ApiKey.key_hash == hashed)).scalar_one_or_none()
    if existing is None:
        db.add(ApiKey(key_hash=hashed, label="seed", active=True))
        db.commit()


def is_valid_api_key(db: Session, presented: str | None) -> bool:
    if not presented:
        return False
    hashed = hash_key(presented)
    row = db.execute(
        select(ApiKey).where(ApiKey.key_hash == hashed, ApiKey.active.is_(True))
    ).scalar_one_or_none()
    return row is not None


def require_api_key(
    presented: str | None = Security(api_key_header),
    db: Session = Depends(get_db),
) -> str:
    """FastAPI dependency enforcing a valid X-API-Key on protected endpoints."""
    if not is_valid_api_key(db, presented):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
        )
    return presented  # type: ignore[return-value]
