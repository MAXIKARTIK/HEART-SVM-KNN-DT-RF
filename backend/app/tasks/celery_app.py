"""Celery application (Redis broker/result backend) + Beat schedule (Requirements 13.2, 14)."""

from __future__ import annotations

from celery import Celery
from celery.schedules import crontab

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "heart",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.tasks.batch", "app.tasks.retrain"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


def _retrain_schedule() -> crontab:
    """Parse RETRAIN_CRON (minute hour day-of-month month day-of-week) into a crontab."""
    minute, hour, dom, month, dow = settings.retrain_cron.split()
    return crontab(minute=minute, hour=hour, day_of_month=dom, month_of_year=month, day_of_week=dow)


celery_app.conf.beat_schedule = {
    "scheduled-retrain": {
        "task": "retrain.run",
        "schedule": _retrain_schedule(),
    }
}
