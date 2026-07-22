"""Inference service: loads serving pipelines and caches them with a TTL (Req 4.6, 6, 14.6).

The service is decoupled from MLflow via a pluggable ``ModelLoader`` so it can be driven by
the MLflow registry in production, by local joblib artifacts for offline runs, or by injected
pipelines in tests. Within the cache TTL a pipeline is reused; after the TTL it is reloaded,
which is how a newly promoted Production version is hot-swapped in without a restart.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.core.config import get_settings
from app.ml.config import DEFAULT_MODEL, MODEL_IDS, RAW_FEATURES


class UnknownModelError(ValueError):
    """Raised when an unsupported model identifier is requested."""


class ModelLoader(Protocol):
    def load(self, model_name: str) -> tuple[str, Pipeline]:
        """Return ``(version, fitted_pipeline)`` for the given model id."""
        ...


@dataclass
class _CacheEntry:
    pipeline: Pipeline
    version: str
    loaded_at: float


class DictModelLoader:
    """Loader backed by an in-memory dict of fitted pipelines (tests / local dev)."""

    def __init__(self, pipelines: dict[str, Pipeline], version: str = "local"):
        self._pipelines = pipelines
        self.version = version

    def load(self, model_name: str) -> tuple[str, Pipeline]:
        if model_name not in self._pipelines:
            raise UnknownModelError(f"No pipeline available for {model_name!r}")
        return self.version, self._pipelines[model_name]


class InferenceService:
    """Produces predictions from cached serving pipelines with a configurable TTL."""

    def __init__(
        self,
        loader: ModelLoader,
        ttl_seconds: int | None = None,
        default_model: str = DEFAULT_MODEL,
    ):
        self._loader = loader
        self._ttl = (
            ttl_seconds if ttl_seconds is not None else get_settings().model_cache_ttl_seconds
        )
        self._default_model = default_model
        self._cache: dict[str, _CacheEntry] = {}

    def _now(self) -> float:
        return time.monotonic()

    def get_pipeline(self, model_name: str) -> Pipeline:
        entry = self._cache.get(model_name)
        if entry is not None and (self._now() - entry.loaded_at) < self._ttl:
            return entry.pipeline
        # TTL expired (or first load): reload, picking up any newly promoted version.
        version, pipeline = self._loader.load(model_name)
        self._cache[model_name] = _CacheEntry(pipeline, version, self._now())
        return pipeline

    def resolve_model(self, model_name: str | None) -> str:
        name = model_name or self._default_model
        if name not in MODEL_IDS:
            raise UnknownModelError(f"Unsupported model id: {name!r}")
        return name

    def predict(self, features: dict, model_name: str | None = None) -> tuple[int, float]:
        """Return ``(label, probability_of_class_1)`` for one raw feature dict."""
        name = self.resolve_model(model_name)
        pipeline = self.get_pipeline(name)
        frame = pd.DataFrame([{k: features[k] for k in RAW_FEATURES}], columns=RAW_FEATURES)
        label = int(pipeline.predict(frame)[0])
        proba = pipeline.predict_proba(frame)[0]
        classes = list(pipeline.classes_)
        class1_index = classes.index(1) if 1 in classes else int(np.argmax(classes))
        return label, float(proba[class1_index])

    def current_version(self, model_name: str) -> str | None:
        entry = self._cache.get(model_name)
        return entry.version if entry else None


class LocalArtifactLoader:
    """Loader backed by joblib artifacts saved by the training pipeline (offline runs)."""

    def __init__(self, models_dir=None):
        from app.ml.train import MODELS_DIR

        self.models_dir = models_dir or MODELS_DIR

    def load(self, model_name: str) -> tuple[str, Pipeline]:
        path = self.models_dir / f"{model_name}.joblib"
        if not path.exists():
            raise UnknownModelError(f"No serialized artifact for {model_name!r} at {path}")
        import joblib

        version = str(int(path.stat().st_mtime))
        return version, joblib.load(path)


class MLflowModelLoader:
    """Loader backed by the MLflow model registry (production). Guarded import."""

    def __init__(self, prod_stage: str | None = None):
        self.prod_stage = prod_stage or get_settings().model_prod_stage

    def load(self, model_name: str) -> tuple[str, Pipeline]:
        import mlflow
        from mlflow.tracking import MlflowClient

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = MlflowClient()
        registered = f"heart-{model_name}"
        # Prefer the Production-staged version; fall back to the latest version.
        versions = client.get_latest_versions(
            registered, stages=[self.prod_stage]
        ) or client.get_latest_versions(registered)
        if not versions:
            raise UnknownModelError(f"No registered MLflow model {registered!r}")
        version = versions[0]
        pipeline = mlflow.sklearn.load_model(f"models:/{registered}/{version.version}")
        return str(version.version), pipeline


def _default_loader() -> ModelLoader:
    settings = get_settings()
    # Prefer MLflow when it is importable and a non-local tracking URI is configured.
    try:
        import mlflow  # noqa: F401

        if settings.mlflow_tracking_uri and not settings.mlflow_tracking_uri.startswith(
            ("http://localhost", "http://127.0.0.1")
        ):
            return MLflowModelLoader()
    except Exception:  # noqa: BLE001
        pass
    return LocalArtifactLoader()


_service: InferenceService | None = None


def get_inference_service() -> InferenceService:
    global _service
    if _service is None:
        _service = InferenceService(_default_loader())
    return _service


def set_inference_service(service: InferenceService | None) -> None:
    """Override the singleton (used in tests and after retraining)."""
    global _service
    _service = service
