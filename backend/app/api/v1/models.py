"""Model-catalog endpoint (Requirement 7.3) - public, no API key.

Prefers the trained metrics recorded in ``artifacts/schema.json`` and falls back to the
locked C5 metrics when the schema is not present.
"""

from __future__ import annotations

import json

from fastapi import APIRouter

from app.ml.config import DEFAULT_MODEL, LOCKED_METRICS, MODEL_IDS
from app.ml.train import SCHEMA_PATH
from app.schemas.responses import ModelInfo, ModelsResponse

router = APIRouter()


def get_model_catalog() -> ModelsResponse:
    metrics_by_model: dict[str, dict] = {}
    production_flags: dict[str, bool] = {}

    if SCHEMA_PATH.exists():
        try:
            schema = json.loads(SCHEMA_PATH.read_text())
            for name, info in schema.get("models", {}).items():
                metrics_by_model[name] = info.get("metrics", {})
                production_flags[name] = bool(info.get("production", False))
        except (OSError, ValueError):
            metrics_by_model = {}

    models = []
    for name in MODEL_IDS:
        metrics = metrics_by_model.get(name) or LOCKED_METRICS[name]
        production = production_flags.get(name, name == DEFAULT_MODEL)
        models.append(ModelInfo(id=name, metrics=metrics, production=production))

    return ModelsResponse(default=DEFAULT_MODEL, models=models)


@router.get("/models", response_model=ModelsResponse, tags=["models"])
def list_models() -> ModelsResponse:
    return get_model_catalog()
