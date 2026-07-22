"""Preprocessing transformers baked into every serving pipeline.

The serialized artifact is the full sklearn ``Pipeline`` (preprocessing + classifier),
never the notebook's ``best_svm.pkl`` which lacks one-hot encoding and Box-Cox
(Requirement 5.5). Implementing preprocessing as fitted transformers guarantees the
exact same transformation at train and serve time -- no train/serve skew (Requirement 5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.ml.config import (
    BEST_PARAMS,
    CONTINUOUS_FEATURES,
    FEATURE_ORDER_18,
    OLDPEAK_OFFSET,
    ONEHOT_CATEGORIES,
    ONEHOT_FEATURES,
    PASSTHROUGH_FEATURES,
    RAW_FEATURES,
    SCALER_MODELS,
)


def _as_frame(X) -> pd.DataFrame:
    """Coerce input to a DataFrame with the 13 raw feature columns (in RAW_FEATURES order)."""
    if isinstance(X, pd.DataFrame):
        return X
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return pd.DataFrame(arr, columns=RAW_FEATURES)


class OldpeakOffset(BaseEstimator, TransformerMixin):
    """Add a small offset to ``oldpeak`` so Box-Cox's strict-positivity holds (C3.4)."""

    def __init__(self, offset: float = OLDPEAK_OFFSET):
        self.offset = offset

    def fit(self, X, y=None):  # noqa: ARG002
        return self

    def transform(self, X) -> pd.DataFrame:
        X = _as_frame(X).copy()
        X["oldpeak"] = X["oldpeak"].astype(float) + self.offset
        return X


class BoxCoxTransformer(BaseEstimator, TransformerMixin):
    """Learn one Box-Cox lambda per continuous feature on training data, then freeze it.

    ``fit`` computes lambdas from the training data only (Requirement 2.6); ``transform``
    always applies those frozen lambdas (Requirement 2.7). The lambdas are stored as
    fitted state so they persist when the pipeline is serialized (Requirement 2.8).
    """

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X, y=None):  # noqa: ARG002
        X = _as_frame(X)
        self.columns_ = list(self.columns) if self.columns else list(CONTINUOUS_FEATURES)
        self.lambdas_: dict[str, float] = {}
        for col in self.columns_:
            values = X[col].to_numpy(dtype=float)
            _, lmbda = stats.boxcox(values)  # lambda learned from TRAIN only
            self.lambdas_[col] = float(lmbda)
        return self

    def transform(self, X) -> pd.DataFrame:
        X = _as_frame(X).copy()
        for col in self.columns_:
            X[col] = special.boxcox(X[col].to_numpy(dtype=float), self.lambdas_[col])
        return X


class FeatureEncoder(BaseEstimator, TransformerMixin):
    """One-hot encode cp/restecg/thal with explicit categories + drop-first (C3.1).

    Uses EXPLICIT categories so single-row inference produces the same columns as encoding
    the full training set (Requirement 2.2) -- something ``pd.get_dummies`` on one row would
    not do. Emits exactly the 18-column processed-feature order (C3.2, Requirement 2.4).
    """

    def fit(self, X, y=None):  # noqa: ARG002
        X = _as_frame(X)
        categories = [ONEHOT_CATEGORIES[c] for c in ONEHOT_FEATURES]
        self.ohe_ = OneHotEncoder(
            categories=categories,
            drop="first",
            sparse_output=False,
            handle_unknown="error",
            dtype=float,
        )
        self.ohe_.fit(X[ONEHOT_FEATURES])
        # drop-first keeps categories[1:] for each feature -> cp_1.. restecg_1.. thal_1..
        self.onehot_names_: list[str] = []
        for feat in ONEHOT_FEATURES:
            for category in ONEHOT_CATEGORIES[feat][1:]:
                self.onehot_names_.append(f"{feat}_{category}")
        return self

    def transform(self, X) -> pd.DataFrame:
        X = _as_frame(X)
        encoded = self.ohe_.transform(X[ONEHOT_FEATURES])
        encoded_df = pd.DataFrame(encoded, columns=self.onehot_names_).reset_index(drop=True)
        passthrough = X[PASSTHROUGH_FEATURES].reset_index(drop=True).astype(float)
        combined = pd.concat([passthrough, encoded_df], axis=1)
        return combined[FEATURE_ORDER_18]


def make_classifier(model_name: str, params: dict | None = None):
    """Instantiate the classifier for a model id with the notebook's fixed random_state."""
    params = dict(params or {})
    if model_name == "decision_tree":
        return DecisionTreeClassifier(random_state=0, **params)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=0, **params)
    if model_name == "knn":
        return KNeighborsClassifier(**params)
    if model_name == "svm":
        return SVC(probability=True, random_state=0, **params)
    raise ValueError(f"Unsupported model id: {model_name!r}")


def build_preprocessor() -> Pipeline:
    """Preprocessing-only pipeline (offset -> Box-Cox -> encoder), no classifier."""
    return Pipeline(
        [
            ("oldpeak_offset", OldpeakOffset()),
            ("boxcox", BoxCoxTransformer()),
            ("encoder", FeatureEncoder()),
        ]
    )


def build_pipeline(
    model_name: str,
    params: dict | None = None,
    with_best_params: bool = False,
) -> Pipeline:
    """Compose the full serving pipeline for a model.

    Order: OldpeakOffset -> BoxCoxTransformer -> FeatureEncoder -> [StandardScaler for
    knn/svm only] -> classifier (Requirement 2.9, 5.1-5.3; C3.6).
    """
    if with_best_params and params is None:
        params = BEST_PARAMS[model_name]
    steps: list = [
        ("oldpeak_offset", OldpeakOffset()),
        ("boxcox", BoxCoxTransformer()),
        ("encoder", FeatureEncoder()),
    ]
    if model_name in SCALER_MODELS:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", make_classifier(model_name, params)))
    return Pipeline(steps)
