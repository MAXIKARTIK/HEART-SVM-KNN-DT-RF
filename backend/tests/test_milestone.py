"""End-to-end Local Milestone harness (Requirement 21, 26).

In-process (TestClient + eager Celery + mocked NIM) exercise of the full path: a default
Random-Forest prediction and a model-selected prediction (both logged), a batch CSV job to
completion, and a guardrailed explanation -- asserting the Disclaimer on every
prediction/batch/explanation response.
"""

from __future__ import annotations

import app.core.cache as cache_mod
import app.core.limiter as limiter_mod
import app.db.session as session_mod
import fakeredis
import pytest
from app.core.cache import Cache
from app.core.config import Settings, get_settings
from app.core.limiter import RateLimiter
from app.core.security import seed_api_key
from app.db.session import create_all, make_engine
from app.ml.data import load_dataset, train_test
from app.ml.inference import DictModelLoader, InferenceService, set_inference_service
from app.ml.preprocessing import build_pipeline
from app.rag.explain import ExplainService, set_explain_service
from app.tasks.celery_app import celery_app
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

API_KEY = "milestone-key"
HEADER = {"X-API-Key": API_KEY}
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
CSV = "age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal\n" + "\n".join(
    ["54,1,0,130,246,0,1,150,0,1.4,1,0,2"] * 3
)


@pytest.fixture(scope="module", autouse=True)
def _eager():
    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = True
    yield
    celery_app.conf.task_always_eager = False


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", API_KEY)
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'milestone.db'}")
    get_settings.cache_clear()

    engine = make_engine()
    monkeypatch.setattr(session_mod, "engine", engine)
    monkeypatch.setattr(
        session_mod,
        "SessionLocal",
        sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True),
    )
    create_all(engine)
    seed = session_mod.SessionLocal()
    seed_api_key(seed)
    seed.close()

    df = load_dataset()
    X_train, _, y_train, _ = train_test(df)
    pipelines = {
        m: build_pipeline(m, with_best_params=True).fit(X_train, y_train)
        for m in ("random_forest", "knn")
    }
    set_inference_service(InferenceService(DictModelLoader(pipelines), ttl_seconds=60))
    set_explain_service(
        ExplainService(
            llm=lambda prompt: "Educational overview.", settings=Settings(nim_api_key="x")
        )
    )
    limiter_mod.set_rate_limiter(RateLimiter(fakeredis.FakeStrictRedis()))
    cache_mod.set_cache(Cache(fakeredis.FakeStrictRedis()))

    from app.main import create_app

    with TestClient(create_app()) as tc:
        yield tc

    set_inference_service(None)
    set_explain_service(None)
    limiter_mod.set_rate_limiter(None)
    cache_mod.set_cache(None)
    get_settings.cache_clear()


def test_local_milestone_end_to_end(client):
    # 1) Default (Random Forest) prediction, logged, with disclaimer.
    default = client.post("/api/v1/predict", json=EXAMPLE, headers=HEADER)
    assert default.status_code == 200
    assert default.json()["model"] == "random_forest"
    assert default.json()["disclaimer"]

    # 2) Model-selected prediction.
    selected = client.post("/api/v1/predict", json={**EXAMPLE, "model": "knn"}, headers=HEADER)
    assert selected.status_code == 200
    assert selected.json()["model"] == "knn"
    assert selected.json()["disclaimer"]

    # Both predictions are persisted.
    logs = client.get("/api/v1/predictions", headers=HEADER)
    assert logs.status_code == 200
    assert len(logs.json()) >= 2

    # 3) Batch CSV job completes end-to-end (eager) with a disclaimer.
    submit = client.post(
        "/api/v1/batch", files={"file": ("in.csv", CSV, "text/csv")}, headers=HEADER
    )
    assert submit.status_code == 200
    job_id = submit.json()["id"]
    job = client.get(f"/api/v1/batch/{job_id}", headers=HEADER).json()
    assert job["status"] == "completed"
    assert len(job["results"]) == 3
    assert job["disclaimer"]

    # 4) Guardrailed explanation with a disclaimer and citations.
    explain = client.post(
        "/api/v1/explain",
        json={"features": EXAMPLE, "prediction": default.json()["prediction"]},
        headers=HEADER,
    )
    assert explain.status_code == 200
    body = explain.json()
    assert body["status"] == "ok"
    assert body["disclaimer"]
    assert body["citations"]

    # 5) A diagnosis-style question is refused (still with a disclaimer).
    refused = client.post(
        "/api/v1/explain",
        json={"features": EXAMPLE, "prediction": 1, "question": "Do I have heart disease?"},
        headers=HEADER,
    )
    assert refused.json()["status"] == "refused"
    assert refused.json()["disclaimer"]
