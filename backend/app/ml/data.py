"""Dataset loading, validation, and splitting for ``heart.csv`` (C1, C3.3)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from app.ml.config import (
    CSV_COLUMN_ORDER,
    DATASET_COLUMNS,
    DATASET_ROWS,
    RAW_FEATURES,
    SPLIT_RANDOM_STATE,
    TEST_SIZE,
)

_CANDIDATES = [
    "data/heart.csv",
    "../data/heart.csv",
    "../heart.csv",
    "heart.csv",
]


def dataset_path() -> Path:
    """Locate ``heart.csv`` from an env override or common repo locations."""
    env = os.getenv("HEART_CSV_PATH")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[3]
    for rel in _CANDIDATES:
        candidate = repo_root / rel
        if candidate.exists():
            return candidate
    # Fall back to CWD-relative candidates (useful in tests / containers).
    for rel in _CANDIDATES:
        candidate = Path(rel)
        if candidate.exists():
            return candidate
    raise FileNotFoundError("heart.csv not found; set HEART_CSV_PATH")


def load_dataset(path: str | Path | None = None, validate: bool = True) -> pd.DataFrame:
    """Load the dataset and assert the locked C1 facts (303 rows, 14 cols, 0 nulls)."""
    csv = Path(path) if path else dataset_path()
    df = pd.read_csv(csv)
    if validate:
        if df.shape[0] != DATASET_ROWS:
            raise ValueError(f"Expected {DATASET_ROWS} rows, got {df.shape[0]}")
        if df.shape[1] != DATASET_COLUMNS:
            raise ValueError(f"Expected {DATASET_COLUMNS} columns, got {df.shape[1]}")
        if int(df.isnull().sum().sum()) != 0:
            raise ValueError("Dataset contains null values")
        missing = [c for c in CSV_COLUMN_ORDER if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing expected columns: {missing}")
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split into the 13 raw-feature matrix and the target vector."""
    return df[RAW_FEATURES].copy(), df["target"].copy()


def train_test(df: pd.DataFrame):
    """Stratified 80/20 split with the locked settings (C3.3): 242 train / 61 test."""
    X, y = split_xy(df)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_RANDOM_STATE, stratify=y)
