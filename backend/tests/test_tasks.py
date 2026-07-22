"""Batch (Celery) tests in eager mode (Requirement 13)."""

from __future__ import annotations

import app.core.limiter as limiter_mod
import app.db.session as session_mod
import fakeredis
import pytest
from app.core.config import get_settings
from app.core.limiter import RateLimiter
from app.core.security import seed_api_key
from app.db.session import create_all, make_engine
from app.ml.data import load_dataset, train_test
from app.ml.inference import DictModelLoader, InferenceService, set_inference_service
from app.ml.preprocessing import build_pipeline
from app.tasks.celery_app import celery_app
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

API_KEY = "test-key-123"
HEADER = {"X-API-Key": API_KEY}
CSV_HEADER = "age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal"
GOOD_ROW = "54,1,0,130,246,0,1,150,0,1.4,1,0,2"


@pytest.fixture(scope="module", autouse=True)
def _eager():
    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True
    yield
    celery_app.conf.task_always_eager = False


@pytest.fixture(scope="module")
def pipelines():
    df = load_dataset()
    X_train, _, y_train, _ = train_test(df)
    pipeline = build_pipeline("random_forest", with_best_params=True).fit(X_train, y_train)
    return {"random_forest": pipeline}


@pytest.fixture()
def client(tmp_path, pipelines, monkeypatch):
    monkeypatch.setenv("API_KEY", API_KEY)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'batch.db'}")
    monkeypatch.setenv("BATCH_MAX_ROWS", "10")
    monkeypatch.setenv("BATCH_MAX_UPLOAD_BYTES", "2048")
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

    with TestClient(create_app()) as tc:
        yield tc

    set_inference_service(None)
    limiter_mod.set_rate_limiter(None)
    get_settings.cache_clear()


def _upload(client, csv_text):
    return client.post(
        "/api/v1/batch",
        files={"file": ("input.csv", csv_text, "text/csv")},
        headers=HEADER,
    )


def test_valid_csv_scores_and_completes(client):
    csv_text = "\n".join([CSV_HEADER, GOOD_ROW, GOOD_ROW])
    resp = _upload(client, csv_text)
    assert resp.status_code == 200
    job_id = resp.json()["id"]

    # Eager execution means the job is already terminal.
    result = client.get(f"/api/v1/batch/{job_id}", headers=HEADER)
    assert result.status_code == 200
    body = result.json()
    assert body["status"] == "completed"
    assert len(body["results"]) == 2
    for entry in body["results"]:
        assert entry["prediction"] in (0, 1)
        assert 0.0 <= entry["probability"] <= 1.0
    assert body["disclaimer"]


def test_oversized_upload_rejected_413(client):
    big = "\n".join([CSV_HEADER] + [GOOD_ROW] * 200)  # > 2048 bytes
    resp = _upload(client, big)
    assert resp.status_code == 413


def test_too_many_rows_rejected_422(client):
    many = "\n".join([CSV_HEADER] + [GOOD_ROW] * 11)  # > BATCH_MAX_ROWS=10
    resp = _upload(client, many)
    assert resp.status_code == 422


def test_malformed_csv_marks_job_failed(client):
    resp = _upload(client, "not,a,valid\nheart,csv,row")
    assert resp.status_code == 200
    job_id = resp.json()["id"]
    body = client.get(f"/api/v1/batch/{job_id}", headers=HEADER).json()
    assert body["status"] == "failed"
    assert body["error"]
