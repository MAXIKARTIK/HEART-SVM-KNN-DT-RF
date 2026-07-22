"""Prometheus metrics endpoint (Requirement 18.1) - public scrape target."""

from __future__ import annotations

from fastapi import APIRouter, Response

from app.core.metrics import render_latest

router = APIRouter()


@router.get("/metrics", tags=["observability"])
def metrics() -> Response:
    body, content_type = render_latest()
    return Response(content=body, media_type=content_type)
