"""Shared Hypothesis strategies generating valid raw HeartInput rows (honoring C2).

Generation deliberately includes boundary values (oldpeak == 0, age in {1, 120}, each
categorical extreme) so property tests exercise edge cases (Requirement 22.2).
"""

from __future__ import annotations

import pandas as pd
from app.ml.config import RAW_FEATURES
from hypothesis import strategies as st

# Reasonable clinical bounds for the "positive integer" continuous fields so Box-Cox
# stays finite; categorical/enumerated fields use their exact C2 domains.
_FIELD_STRATEGIES = {
    "age": st.integers(min_value=1, max_value=120),
    "sex": st.sampled_from([0, 1]),
    "cp": st.sampled_from([0, 1, 2, 3]),
    "trestbps": st.integers(min_value=80, max_value=220),
    "chol": st.integers(min_value=100, max_value=600),
    "fbs": st.sampled_from([0, 1]),
    "restecg": st.sampled_from([0, 1, 2]),
    "thalach": st.integers(min_value=60, max_value=220),
    "exang": st.sampled_from([0, 1]),
    "oldpeak": st.floats(min_value=0.0, max_value=6.5, allow_nan=False, allow_infinity=False),
    "slope": st.sampled_from([0, 1, 2]),
    "ca": st.sampled_from([0, 1, 2, 3, 4]),
    "thal": st.sampled_from([0, 1, 2, 3]),
}


def heart_row() -> st.SearchStrategy[dict]:
    """A strategy producing a single valid raw-feature dict."""
    return st.fixed_dictionaries(_FIELD_STRATEGIES)


def heart_rows(min_size: int = 1, max_size: int = 8) -> st.SearchStrategy[list[dict]]:
    """A strategy producing a list of valid raw-feature dicts."""
    return st.lists(heart_row(), min_size=min_size, max_size=max_size)


def rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    """Build a DataFrame with columns in the canonical RAW_FEATURES order."""
    return pd.DataFrame(rows, columns=RAW_FEATURES)
