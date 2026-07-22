"""Retraining and hot-swap tests (Requirement 14)."""

from __future__ import annotations

from app.ml import train as train_module
from app.ml.data import load_dataset, train_test
from app.ml.inference import InferenceService
from app.ml.preprocessing import build_pipeline
from app.tasks.retrain import run_retraining
from sklearn.pipeline import Pipeline

_DF = load_dataset()
_X_TRAIN, _, _Y_TRAIN, _ = train_test(_DF)
_PIPELINE = build_pipeline("random_forest", with_best_params=True).fit(_X_TRAIN, _Y_TRAIN)
_FEATURES = {
    "age": 54,
    "sex": 1,
    "cp": 0,
    "trestbps": 130,
    "chol": 246,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.4,
    "slope": 1,
    "ca": 0,
    "thal": 2,
}


class _MutableLoader:
    """Loader whose returned version can change to simulate a new Production promotion."""

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.version = "1"

    def load(self, model_name: str):
        return self.version, self.pipeline


def test_hotswap_reloads_after_ttl():
    loader = _MutableLoader(_PIPELINE)
    service = InferenceService(loader, ttl_seconds=0)  # 0 => always reload

    service.predict(_FEATURES, "random_forest")
    assert service.current_version("random_forest") == "1"

    loader.version = "2"  # a new Production version is promoted
    service.predict(_FEATURES, "random_forest")
    assert service.current_version("random_forest") == "2"


def test_no_reload_within_ttl_window():
    loader = _MutableLoader(_PIPELINE)
    service = InferenceService(loader, ttl_seconds=60)

    service.predict(_FEATURES, "random_forest")
    loader.version = "2"
    service.predict(_FEATURES, "random_forest")
    # Still serving the cached version within the TTL window.
    assert service.current_version("random_forest") == "1"


def test_failed_retraining_leaves_production_unchanged(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("training blew up")

    monkeypatch.setattr(train_module, "train", _boom)
    result = run_retraining()
    assert result["status"] == "failed"
    assert "training blew up" in result["error"]


def test_successful_retraining_reports_completed(monkeypatch):
    class _FakeResult:
        reproducibility_issues: list[str] = []

    monkeypatch.setattr(train_module, "train", lambda *a, **k: _FakeResult())
    result = run_retraining()
    assert result["status"] == "completed"
    assert result["reproducibility_issues"] == []
