"""Batch prediction endpoints (Requirement 13)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import enforce_key_rate_limit
from app.core.config import get_settings
from app.db.models import BatchJob
from app.db.session import get_db
from app.schemas.responses import BatchAcceptedResponse, BatchJobResponse
from app.tasks.batch import score_batch

router = APIRouter()


@router.post(
    "/batch",
    response_model=BatchAcceptedResponse,
    dependencies=[Depends(enforce_key_rate_limit)],
    tags=["batch"],
)
def submit_batch(
    file: UploadFile = File(...),
    model: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> BatchAcceptedResponse:
    settings = get_settings()
    content = file.file.read()

    # Size guard (Requirement 13.7): reject > BATCH_MAX_UPLOAD_BYTES with 413, no job.
    if len(content) > settings.batch_max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"CSV exceeds max upload size of {settings.batch_max_upload_bytes} bytes",
        )

    text = content.decode("utf-8", errors="replace")
    non_empty = [line for line in text.splitlines() if line.strip()]
    n_rows = max(len(non_empty) - 1, 0)  # minus header

    # Row guard (Requirement 13.8): reject > BATCH_MAX_ROWS with 422, no job.
    if n_rows > settings.batch_max_rows:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"CSV exceeds max of {settings.batch_max_rows} rows",
        )

    job = BatchJob(status="pending", n_rows=n_rows)
    db.add(job)
    db.commit()
    db.refresh(job)

    score_batch.delay(job.id, text, model)

    return BatchAcceptedResponse(id=job.id, status="pending", disclaimer=settings.disclaimer_text)


@router.get(
    "/batch/{job_id}",
    response_model=BatchJobResponse,
    dependencies=[Depends(enforce_key_rate_limit)],
    tags=["batch"],
)
def get_batch(job_id: str, db: Session = Depends(get_db)) -> BatchJobResponse:
    job = db.get(BatchJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Batch job not found")
    settings = get_settings()
    results = job.result.get("results") if job.result else None
    return BatchJobResponse(
        id=job.id,
        status=job.status,
        n_rows=job.n_rows,
        created_at=job.created_at,
        results=results,
        error=job.error,
        disclaimer=settings.disclaimer_text,
    )
