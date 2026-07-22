"""FastAPI application factory (Requirements 7, 11.3, 18)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.metrics import MetricsMiddleware
from app.core.security import seed_api_key
from app.db.session import SessionLocal, create_all

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure tables exist (idempotent; production also uses Alembic) and seed the API key.
    try:
        create_all()
    except Exception:  # noqa: BLE001
        logger.exception("create_all failed at startup")
    db = SessionLocal()
    try:
        seed_api_key(db)
    except Exception:  # noqa: BLE001
        logger.exception("API key seeding failed at startup")
    finally:
        db.close()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging()

    app = FastAPI(
        title="Heart Disease MLOps Platform",
        version="0.1.0",
        description="Educational heart-disease prediction API. Not a medical device.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.cors_origin],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(MetricsMiddleware)
    app.include_router(api_router, prefix="/api/v1")
    return app


app = create_app()
