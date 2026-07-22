"""Guardrailed educational explanation endpoint (Requirement 16), with result caching (12.5)."""

from __future__ import annotations

import hashlib
import json

from fastapi import APIRouter, Depends

from app.api.deps import enforce_key_rate_limit
from app.core.cache import get_cache
from app.core.logging import get_logger, log_event
from app.rag.explain import get_explain_service
from app.schemas.heart import ExplainRequest
from app.schemas.responses import ExplainResponse

router = APIRouter()
logger = get_logger(__name__)


def _cache_key(payload: ExplainRequest) -> str:
    material = json.dumps(
        {
            "features": payload.features.raw_features(),
            "prediction": payload.prediction,
            "question": payload.question,
        },
        sort_keys=True,
    )
    return "explain:" + hashlib.sha256(material.encode("utf-8")).hexdigest()


@router.post(
    "/explain",
    response_model=ExplainResponse,
    dependencies=[Depends(enforce_key_rate_limit)],
    tags=["explain"],
)
def explain(payload: ExplainRequest) -> ExplainResponse:
    cache = get_cache()
    key = _cache_key(payload)
    cached = cache.get_json(key)
    if cached is not None:
        return ExplainResponse(**cached)

    service = get_explain_service()
    result = service.explain(payload.features.raw_features(), payload.prediction, payload.question)
    log_event(logger, "explanation", status=result["status"], has_question=bool(payload.question))

    if result["status"] == "ok":
        cache.set_json(key, result)
    return ExplainResponse(**result)
