"""Persistence-layer tests: portable JSON round-trip and Alembic migrations (Req 10, 22.3)."""

from __future__ import annotations

import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from app.db.models import Prediction
from app.db.session import create_all, make_engine
from sqlalchemy import inspect
from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_portable_json_roundtrip_on_sqlite(tmp_path):
    engine = make_engine(f"sqlite+pysqlite:///{tmp_path / 'rt.db'}")
    create_all(engine)
    session = Session(bind=engine)

    payload = {"age": 54, "sex": 1, "cp": 0, "oldpeak": 1.4, "thal": 2}
    row = Prediction(
        model_name="random_forest",
        input=payload,
        prediction=1,
        probability=0.87,
        latency_ms=3.2,
        source="api",
    )
    session.add(row)
    session.commit()
    session.expire_all()

    fetched = session.query(Prediction).first()
    assert fetched.input == payload
    assert isinstance(fetched.input, dict)
    session.close()


def test_alembic_migrations_apply_cleanly(tmp_path):
    db_file = tmp_path / "migrated.db"
    url = f"sqlite+pysqlite:///{db_file}"

    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    os.environ["ALEMBIC_DATABASE_URL"] = url
    try:
        command.upgrade(cfg, "head")
    finally:
        os.environ.pop("ALEMBIC_DATABASE_URL", None)

    engine = make_engine(url)
    tables = set(inspect(engine).get_table_names())
    assert {"predictions", "batch_jobs", "api_keys"} <= tables
