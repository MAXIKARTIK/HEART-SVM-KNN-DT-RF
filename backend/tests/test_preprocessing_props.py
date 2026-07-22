"""Property-based tests for preprocessing (Hypothesis, >=100 examples each).

Covers design properties P1, P2, P5, P7. Each test is tagged with its design property.
"""

from __future__ import annotations

import io

import joblib
import numpy as np
from app.ml.config import (
    CONTINUOUS_FEATURES,
    FEATURE_ORDER_18,
    OLDPEAK_OFFSET,
    ONEHOT_FEATURES,
)
from app.ml.data import load_dataset, train_test
from app.ml.preprocessing import BoxCoxTransformer, OldpeakOffset, build_preprocessor
from hypothesis import HealthCheck, example, given, settings
from scipy import special

from tests.strategies import heart_rows, rows_to_frame

# Module-level fixtures fit once on the locked training split (avoids per-example refit).
_DF = load_dataset()
_XTRAIN = train_test(_DF)[0]
_PRE = build_preprocessor().fit(_XTRAIN)

_OFFSET = OldpeakOffset()
_BOXCOX = BoxCoxTransformer().fit(_OFFSET.transform(_XTRAIN))
_LAMBDAS = dict(_BOXCOX.lambdas_)

_UNCHANGED = ["sex", "fbs", "exang", "slope", "ca"]
_PROP_SETTINGS = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


# Feature: heart-disease-mlops-platform, Property 1: Encoding shape and order
@_PROP_SETTINGS
@given(rows=heart_rows())
def test_property_1_encoding_shape_and_order(rows):
    frame = rows_to_frame(rows)
    out = _PRE.transform(frame)

    # Exactly the 18 C3.2 columns, in order.
    assert list(out.columns) == FEATURE_ORDER_18

    for i, row in enumerate(rows):
        # Passthrough binary/numeric features are left unchanged.
        for col in _UNCHANGED:
            assert out.iloc[i][col] == float(row[col])
        # cp/restecg/thal are one-hot, drop-first (category 0 has no column).
        for feat in ONEHOT_FEATURES:
            value = row[feat]
            for col in [c for c in FEATURE_ORDER_18 if c.startswith(f"{feat}_")]:
                category = int(col.split("_")[1])
                expected = 1.0 if value == category else 0.0
                assert out.iloc[i][col] == expected


# Feature: heart-disease-mlops-platform, Property 2: Single-row vs batch encoding parity
@_PROP_SETTINGS
@given(rows=heart_rows(min_size=2, max_size=8))
def test_property_2_single_row_vs_batch_parity(rows):
    batch = _PRE.transform(rows_to_frame(rows)).to_numpy()
    for i, row in enumerate(rows):
        single = _PRE.transform(rows_to_frame([row])).to_numpy()[0]
        np.testing.assert_allclose(single, batch[i], rtol=1e-9, atol=1e-9)


# Feature: heart-disease-mlops-platform, Property 5: No NaN or infinity after preprocessing
@_PROP_SETTINGS
@example(
    rows=[
        {
            "age": 54,
            "sex": 1,
            "cp": 0,
            "trestbps": 130,
            "chol": 246,
            "fbs": 0,
            "restecg": 1,
            "thalach": 150,
            "exang": 0,
            "oldpeak": 0.0,
            "slope": 1,
            "ca": 0,
            "thal": 2,
        }
    ]
)
@given(rows=heart_rows())
def test_property_5_no_nan_or_inf(rows):
    out = _PRE.transform(rows_to_frame(rows)).to_numpy(dtype=float)
    assert np.isfinite(out).all()


# Feature: heart-disease-mlops-platform, Property 7: Box-Cox lambdas fit on train only, frozen
@_PROP_SETTINGS
@given(rows=heart_rows())
def test_property_7_boxcox_lambdas_frozen_and_persisted(rows):
    offsetted = _OFFSET.transform(rows_to_frame(rows))
    out = _BOXCOX.transform(offsetted)

    # lambdas_ are unchanged by transform and match the values learned on TRAIN.
    assert _BOXCOX.lambdas_ == _LAMBDAS
    for col in CONTINUOUS_FEATURES:
        expected = special.boxcox(offsetted[col].to_numpy(dtype=float), _LAMBDAS[col])
        np.testing.assert_allclose(out[col].to_numpy(dtype=float), expected, rtol=1e-9)

    # Lambdas (and thus transform output) survive serialize/deserialize.
    buffer = io.BytesIO()
    joblib.dump(_BOXCOX, buffer)
    buffer.seek(0)
    restored_transformer = joblib.load(buffer)
    assert restored_transformer.lambdas_ == _LAMBDAS
    restored = restored_transformer.transform(offsetted)
    np.testing.assert_allclose(restored.to_numpy(dtype=float), out.to_numpy(dtype=float))


def test_oldpeak_offset_applied():
    """The +0.001 offset is applied to oldpeak before Box-Cox (Requirement 2.5, C3.4)."""
    row = rows_to_frame(
        [
            {
                "age": 54,
                "sex": 1,
                "cp": 0,
                "trestbps": 130,
                "chol": 246,
                "fbs": 0,
                "restecg": 1,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 0.0,
                "slope": 1,
                "ca": 0,
                "thal": 2,
            }
        ]
    )
    shifted = OldpeakOffset().transform(row)
    assert shifted.iloc[0]["oldpeak"] == OLDPEAK_OFFSET
