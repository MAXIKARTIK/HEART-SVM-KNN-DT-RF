"""Inference-service property tests P4 (determinism), P6 (probability), P8 (model selection)."""

from __future__ import annotations

import pandas as pd
import pytest
from app.ml.config import DEFAULT_MODEL, MODEL_IDS
from app.ml.data import load_dataset, train_test
from app.ml.inference import DictModelLoader, InferenceService, UnknownModelError
from app.ml.preprocessing import build_pipeline
from hypothesis import HealthCheck, given, settings

from tests.strategies import heart_row

_DF = load_dataset()
_X_TRAIN, _X_TEST, _Y_TRAIN, _Y_TEST = train_test(_DF)
_PIPELINES = {
    m: build_pipeline(m, with_best_params=True).fit(_X_TRAIN, _Y_TRAIN) for m in MODEL_IDS
}
_SERVICE = InferenceService(DictModelLoader(_PIPELINES), ttl_seconds=60)

_PROP_SETTINGS = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


# Feature: heart-disease-mlops-platform, Property 4: Determinism
@_PROP_SETTINGS
@given(features=heart_row())
def test_property_4_determinism(features):
    for model in MODEL_IDS:
        first = _SERVICE.predict(features, model)
        second = _SERVICE.predict(features, model)
        assert first == second


# Feature: heart-disease-mlops-platform, Property 6: Probability bounds and semantics
@_PROP_SETTINGS
@given(features=heart_row())
def test_property_6_probability_bounds_and_semantics(features):
    frame = pd.DataFrame([features])[list(_X_TRAIN.columns)]
    for model in MODEL_IDS:
        label, probability = _SERVICE.predict(features, model)
        assert label in (0, 1)
        assert 0.0 <= probability <= 1.0
        # probability is P(class 1); it must match predict_proba's class-1 column.
        proba = _PIPELINES[model].predict_proba(frame)[0]
        classes = list(_PIPELINES[model].classes_)
        assert probability == pytest.approx(proba[classes.index(1)], abs=1e-9)


# Feature: heart-disease-mlops-platform, Property 8: Model selection policy
@_PROP_SETTINGS
@given(features=heart_row())
def test_property_8_model_selection_policy(features):
    # Omitted model is served by random_forest.
    assert _SERVICE.resolve_model(None) == DEFAULT_MODEL
    label_default, prob_default = _SERVICE.predict(features, None)
    label_rf, prob_rf = _SERVICE.predict(features, DEFAULT_MODEL)
    assert (label_default, prob_default) == (label_rf, prob_rf)

    # Unsupported model id is rejected with a validation error and no inference.
    with pytest.raises(UnknownModelError):
        _SERVICE.resolve_model("not_a_model")
    with pytest.raises(UnknownModelError):
        _SERVICE.predict(features, "gradient_boosting")


def test_unknown_model_raises_before_inference():
    with pytest.raises(UnknownModelError):
        _SERVICE.predict({"age": 50}, "xgboost")
