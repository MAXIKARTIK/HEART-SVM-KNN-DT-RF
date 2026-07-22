"""Shared pytest fixtures.

Database tests use SQLite (Requirement 22.3); the ML fixtures fit the real preprocessing
on the locked training split so property tests validate genuine behavior.
"""

from __future__ import annotations

import pytest
from app.ml.data import load_dataset, train_test
from app.ml.preprocessing import build_preprocessor


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def split(dataset):
    X_train, X_test, y_train, y_test = train_test(dataset)
    return {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}


@pytest.fixture(scope="session")
def train_frame(split):
    return split["X_train"]


@pytest.fixture(scope="session")
def fitted_preprocessor(train_frame):
    """Preprocessing-only pipeline (offset -> Box-Cox -> encoder) fit on TRAIN."""
    return build_preprocessor().fit(train_frame)
