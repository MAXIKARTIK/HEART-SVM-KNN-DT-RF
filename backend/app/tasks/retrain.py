"""Scheduled retraining task (Requirement 14).

Celery Beat fires ``retrain.run`` on RETRAIN_CRON (default Sun 03:00 UTC). A successful run
registers new versions and promotes Production; the inference service then hot-swaps the new
Production version within one cache-TTL window (no restart). If the run fails, promotion never
happens, so the currently served Production model is left unchanged (Requirement 14.4).
"""

from __future__ import annotations

from app.core.logging import get_logger
from app.ml import train as train_module
from app.tasks.celery_app import celery_app

logger = get_logger(__name__)


@celery_app.task(name="retrain.run")
def run_retraining() -> dict:
    try:
        result = train_module.train(do_plots=True, do_mlflow=True, save=True)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Retraining failed; Production model left unchanged")
        return {"status": "failed", "error": str(exc)}

    return {
        "status": "completed",
        "reproducibility_issues": result.reproducibility_issues,
    }
