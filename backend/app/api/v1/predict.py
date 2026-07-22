"""Single-prediction endpoint with logging (Requirements 9, 10.2, 17.1, 18.3)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import enforce_key_rate_limit
from app.core.config import get_settings
from app.core.logging import get_logger, log_event
from app.core.metrics import record_prediction
from app.db.models import Prediction
from app.db.session import get_db
from app.ml.inference import get_inference_service
from app.schemas.heart import HeartInput
from app.schemas.responses import PredictResponse

router = APIRouter()
logger = get_logger(__name__)


@router.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(enforce_key_rate_limit)],
    tags=["predict"],
)
def predict(payload: HeartInput, db: Session = Depends(get_db)) -> PredictResponse:
    settings = get_settings()
    service = get_inference_service()

    requested = payload.model.value if payload.model else None
    model_name = service.resolve_model(requested)

    start = time.perf_counter()
    label, probability = service.predict(payload.raw_features(), model_name)
    latency_ms = (time.perf_counter() - start) * 1000.0

    row = Prediction(
        model_name=model_name,
        input=payload.raw_features(),
        prediction=label,
        probability=probability,
        latency_ms=latency_ms,
        source="api",
    )
    db.add(row)
    db.commit()

    record_prediction(model_name)
    log_event(
        logger,
        "prediction",
        model=model_name,
        prediction=label,
        probability=probability,
        latency_ms=latency_ms,
    )

    return PredictResponse(
        prediction=label,
        probability=probability,
        model=model_name,
        disclaimer=settings.disclaimer_text,
    )
