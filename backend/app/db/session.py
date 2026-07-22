"""Database engine/session wiring (Postgres at runtime, SQLite in tests)."""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.db.models import Base


def make_engine(url: str | None = None) -> Engine:
    """Create an engine for the given URL (defaults to the configured DATABASE_URL)."""
    settings = get_settings()
    url = url or settings.database_url
    connect_args: dict = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True, future=True)


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


def create_all(target_engine: Engine | None = None) -> None:
    """Create all tables (used in tests; production uses Alembic migrations)."""
    Base.metadata.create_all(target_engine or engine)


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
