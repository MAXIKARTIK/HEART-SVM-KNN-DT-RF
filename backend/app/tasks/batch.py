"""Asynchronous batch scoring task (Requirement 13)."""

from __future__ import annotations

import io
import logging

import pandas as pd

from app.core.logging import get_logger, log_event
from app.db import session as db_session
from app.db.models import BatchJob
from app.ml.config import RAW_FEATURES
from app.ml.inference import get_inference_service
from app.schemas.heart import HeartInput
from app.tasks.celery_app import celery_app

logger = get_logger(__name__)


def _fail(db, job: BatchJob, message: str) -> None:
    job.status = "failed"
    job.error = message[:1000]
    db.commit()
    logging.getLogger(__name__).warning("Batch job %s failed: %s", job.id, message)


@celery_app.task(name="batch.score")
def score_batch(job_id: str, csv_text: str, model_name: str | None = None) -> str:
    """Parse, validate, and score an uploaded CSV, updating the batch_jobs row."""
    db = db_session.SessionLocal()
    try:
        job = db.get(BatchJob, job_id)
        if job is None:
            return "missing"
        job.status = "running"
        db.commit()

        try:
            frame = pd.read_csv(io.StringIO(csv_text))
        except Exception as exc:  # noqa: BLE001
            _fail(db, job, f"malformed CSV: {exc}")
            return "failed"

        service = get_inference_service()
        resolved = service.resolve_model(model_name)
        results: list[dict] = []
        for idx, record in frame.iterrows():
            try:
                validated = HeartInput(**{key: record[key] for key in RAW_FEATURES})
            except Exception as exc:  # noqa: BLE001 - malformed/invalid row
                _fail(db, job, f"row {int(idx)} failed validation: {exc}")
                return "failed"
            label, probability = service.predict(validated.raw_features(), resolved)
            results.append({"row": int(idx), "prediction": label, "probability": probability})

        job.status = "completed"
        job.result = {"model": resolved, "results": results}
        job.result_ref = f"inline:{job.id}"
        db.commit()
        log_event(logger, "batch_completed", job_id=job.id, n_rows=len(results), model=resolved)
        return "completed"
    finally:
        db.close()
