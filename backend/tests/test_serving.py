"""Serving-pipeline parity (Property 3) and artifact-structure smoke tests (Requirement 5)."""

from __future__ import annotations

import io

import joblib
import numpy as np
from app.ml.data import load_dataset, train_test
from app.ml.preprocessing import build_pipeline
from hypothesis import HealthCheck, given, settings
from sklearn.pipeline import Pipeline

from tests.strategies import heart_rows, rows_to_frame

_DF = load_dataset()
_X_TRAIN, _X_TEST, _Y_TRAIN, _Y_TEST = train_test(_DF)

# Full serving pipelines fit once with the locked best params: one without a scaler
# (random_forest) and one with a scaler (svm) so parity covers the StandardScaler path.
_RF = build_pipeline("random_forest", with_best_params=True).fit(_X_TRAIN, _Y_TRAIN)
_SVM = build_pipeline("svm", with_best_params=True).fit(_X_TRAIN, _Y_TRAIN)

_PROP_SETTINGS = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


# Feature: heart-disease-mlops-platform, Property 3: Train/serve parity
@_PROP_SETTINGS
@given(rows=heart_rows(min_size=2, max_size=8))
def test_property_3_train_serve_parity(rows):
    frame = rows_to_frame(rows)
    for pipeline in (_RF, _SVM):
        # Features the classifier receives, computed batch (train-time) and per-row (serve-time).
        preprocessing = pipeline[:-1]
        batch = np.asarray(preprocessing.transform(frame))
        for i, row in enumerate(rows):
            single = np.asarray(preprocessing.transform(rows_to_frame([row])))[0]
            np.testing.assert_allclose(single, batch[i], rtol=1e-9, atol=1e-9)


def test_serving_artifact_is_full_pipeline():
    """The serialized artifact is a full Pipeline with encoder + Box-Cox (not best_svm.pkl)."""
    buffer = io.BytesIO()
    joblib.dump(_SVM, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)

    assert isinstance(restored, Pipeline)
    step_names = set(restored.named_steps)
    assert {"oldpeak_offset", "boxcox", "encoder", "scaler", "clf"} <= step_names
    # random_forest must NOT carry a scaler (C3.6).
    assert "scaler" not in _RF.named_steps
    assert {"oldpeak_offset", "boxcox", "encoder", "clf"} <= set(_RF.named_steps)
