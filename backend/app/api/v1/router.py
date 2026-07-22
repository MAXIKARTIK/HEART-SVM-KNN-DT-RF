"""Aggregate all v1 routers under the /api/v1 prefix (Requirement 7.1)."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import batch, explain, health, metrics, models, predict, predictions

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(models.router)
api_router.include_router(predict.router)
api_router.include_router(predictions.router)
api_router.include_router(batch.router)
api_router.include_router(explain.router)
api_router.include_router(metrics.router)
