"""Response schemas (Requirements 7, 9, 13, 16)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    model: str
    disclaimer: str


class ModelInfo(BaseModel):
    id: str
    metrics: dict
    production: bool = False


class ModelsResponse(BaseModel):
    default: str
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    status: str
    live: bool
    ready: bool


class BatchJobResponse(BaseModel):
    id: str
    status: str
    n_rows: int
    created_at: datetime
    results: list[dict] | None = None
    error: str | None = None
    disclaimer: str


class BatchAcceptedResponse(BaseModel):
    id: str
    status: str
    disclaimer: str


class Citation(BaseModel):
    source: str
    snippet: str


class ExplainResponse(BaseModel):
    status: str  # "ok" | "refused" | "unavailable"
    explanation: str
    citations: list[Citation] = []
    disclaimer: str


class PredictionLogEntry(BaseModel):
    id: int
    created_at: datetime
    model_name: str
    prediction: int
    probability: float
    latency_ms: float
    source: str
    input: dict
