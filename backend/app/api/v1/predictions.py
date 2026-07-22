"""Prediction-log listing endpoint (Requirement 10.5-10.9) - newest-first, limit-capped."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import enforce_key_rate_limit
from app.db.models import Prediction
from app.db.session import get_db
from app.schemas.responses import PredictionLogEntry

router = APIRouter()

DEFAULT_LIMIT = 50
MAX_LIMIT = 200


@router.get(
    "/predictions",
    response_model=list[PredictionLogEntry],
    dependencies=[Depends(enforce_key_rate_limit)],
    tags=["predictions"],
)
def list_predictions(
    limit: int = Query(default=DEFAULT_LIMIT, ge=1),
    db: Session = Depends(get_db),
) -> list[PredictionLogEntry]:
    capped = min(limit, MAX_LIMIT)  # clamp to 200 (Requirement 10.9)
    rows = (
        db.execute(
            select(Prediction)
            .order_by(Prediction.created_at.desc(), Prediction.id.desc())
            .limit(capped)
        )
        .scalars()
        .all()
    )
    return [
        PredictionLogEntry(
            id=row.id,
            created_at=row.created_at,
            model_name=row.model_name,
            prediction=row.prediction,
            probability=row.probability,
            latency_ms=row.latency_ms,
            source=row.source,
            input=row.input,
        )
        for row in rows
    ]
