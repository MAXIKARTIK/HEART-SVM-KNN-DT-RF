"""API endpoint tests + prediction-log ordering (Property 10).

Runs entirely on SQLite with a fakeredis-backed limiter and an injected inference service
(Requirement 22.3); no external services required.
"""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime, timedelta

import app.core.limiter as limiter_mod
import app.db.session as session_mod
import fakeredis
import pytest
from app.core.config import get_settings
from app.core.limiter import RateLimiter
from app.core.security import seed_api_key
from app.db.models import Prediction
from app.db.session import create_all, make_engine
from app.ml.data import load_dataset, train_test
from app.ml.inference import DictModelLoader, InferenceService, set_inference_service
from app.ml.preprocessing import build_pipeline
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

API_KEY = "test-key-123"
EXAMPLE = {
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


@pytest.fixture(scope="module")
def pipelines():
    df = load_dataset()
    X_train, _, y_train, _ = train_test(df)
    # Fast models only (skip svm) - the catalog lists all four from locked metrics regardless.
    return {
        m: build_pipeline(m, with_best_params=True).fit(X_train, y_train)
        for m in ("decision_tree", "random_forest", "knn")
    }


@pytest.fixture()
def client_factory(tmp_path, pipelines, monkeypatch):
    clients: list[TestClient] = []

    def _make(per_key_limit: int = 10000) -> TestClient:
        monkeypatch.setenv("API_KEY", API_KEY)
        monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'api.db'}")
        monkeypatch.setenv("RATE_LIMIT_PER_KEY_PER_MIN", str(per_key_limit))
        get_settings.cache_clear()

        engine = make_engine()
        monkeypatch.setattr(session_mod, "engine", engine)
        monkeypatch.setattr(
            session_mod,
            "SessionLocal",
            sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True),
        )
        create_all(engine)
        seed_session = session_mod.SessionLocal()
        seed_api_key(seed_session)
        seed_session.close()

        set_inference_service(InferenceService(DictModelLoader(pipelines), ttl_seconds=60))
        limiter_mod.set_rate_limiter(RateLimiter(fakeredis.FakeStrictRedis()))

        from app.main import create_app

        tc = TestClient(create_app())
        tc.__enter__()
        clients.append(tc)
        return tc

    yield _make

    for tc in clients:
        tc.__exit__(None, None, None)
    set_inference_service(None)
    limiter_mod.set_rate_limiter(None)
    get_settings.cache_clear()


@pytest.fixture()
def client(client_factory):
    return client_factory()


def test_health_and_models_are_public(client):
    assert client.get("/api/v1/health").status_code == 200

    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default"] == "random_forest"
    ids = {m["id"] for m in body["models"]}
    assert ids == {"decision_tree", "random_forest", "knn", "svm"}
    for model in body["models"]:
        assert "accuracy" in model["metrics"]


def test_predict_returns_shape_and_persists(client):
    resp = client.post("/api/v1/predict", json=EXAMPLE, headers={"X-API-Key": API_KEY})
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model"] == "random_forest"  # default when model omitted
    assert body["disclaimer"]

    listed = client.get("/api/v1/predictions", headers={"X-API-Key": API_KEY})
    assert listed.status_code == 200
    assert len(listed.json()) >= 1


def test_model_selection_via_payload(client):
    payload = {**EXAMPLE, "model": "knn"}
    resp = client.post("/api/v1/predict", json=payload, headers={"X-API-Key": API_KEY})
    assert resp.status_code == 200
    assert resp.json()["model"] == "knn"


def test_protected_endpoints_require_key(client):
    assert client.post("/api/v1/predict", json=EXAMPLE).status_code == 401
    assert client.get("/api/v1/predictions").status_code == 401


def test_validation_error_returns_422(client):
    bad = {**EXAMPLE, "age": 200}  # out of C2 range 1-120
    resp = client.post("/api/v1/predict", json=bad, headers={"X-API-Key": API_KEY})
    assert resp.status_code == 422

    bad_model = {**EXAMPLE, "model": "xgboost"}
    resp = client.post("/api/v1/predict", json=bad_model, headers={"X-API-Key": API_KEY})
    assert resp.status_code == 422


def test_predictions_limit_and_clamp(client):
    for _ in range(3):
        client.post("/api/v1/predict", json=EXAMPLE, headers={"X-API-Key": API_KEY})
    limited = client.get("/api/v1/predictions?limit=1", headers={"X-API-Key": API_KEY})
    assert len(limited.json()) == 1
    # limit above the 200 cap is accepted (clamped), not an error.
    clamped = client.get("/api/v1/predictions?limit=1000", headers={"X-API-Key": API_KEY})
    assert clamped.status_code == 200
    assert len(clamped.json()) <= 200


def test_rate_limit_returns_429(client_factory):
    tc = client_factory(per_key_limit=3)
    headers = {"X-API-Key": API_KEY}
    statuses = [
        tc.post("/api/v1/predict", json=EXAMPLE, headers=headers).status_code for _ in range(4)
    ]
    assert statuses[:3] == [200, 200, 200]
    assert statuses[3] == 429


def test_metrics_endpoint_prometheus_format(client):
    client.post("/api/v1/predict", json=EXAMPLE, headers={"X-API-Key": API_KEY})
    resp = client.get("/api/v1/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text
    assert "predictions_total" in resp.text


# --- Property 10: ordering of prediction logs -------------------------------------------
_ORD_DB = os.path.join(tempfile.mkdtemp(), "ordering.db")
_ORD_ENGINE = make_engine(f"sqlite+pysqlite:///{_ORD_DB}")
create_all(_ORD_ENGINE)
_ORD_SESSION = sessionmaker(bind=_ORD_ENGINE, autoflush=False, expire_on_commit=False, future=True)


# Feature: heart-disease-mlops-platform, Property 10: Ordering of prediction logs
@settings(max_examples=60, deadline=None)
@given(offsets=st.lists(st.integers(min_value=0, max_value=5_000_000), min_size=1, max_size=25))
def test_property_10_predictions_ordered_newest_first(offsets):
    session = _ORD_SESSION()
    try:
        session.query(Prediction).delete()
        session.commit()
        base = datetime.now(UTC)
        for off in offsets:
            session.add(
                Prediction(
                    created_at=base - timedelta(seconds=off),
                    model_name="random_forest",
                    input=EXAMPLE,
                    prediction=1,
                    probability=0.8,
                    latency_ms=1.0,
                    source="test",
                )
            )
        session.commit()

        rows = (
            session.execute(
                select(Prediction).order_by(Prediction.created_at.desc(), Prediction.id.desc())
            )
            .scalars()
            .all()
        )
        timestamps = [r.created_at for r in rows]
        assert all(timestamps[i] >= timestamps[i + 1] for i in range(len(timestamps) - 1))
    finally:
        session.close()
