"""Reproducibility check (Property 11) - slow, opt-in.

Runs the full training pipeline once and asserts each reproduced model's test accuracy and
class-1 recall are within +/-0.03 of the locked C5 values (Requirements 3.10, 3.11).
Excluded from the fast CI lane via the ``slow`` marker.
"""

from __future__ import annotations

import pytest
from app.ml.config import LOCKED_METRICS, METRIC_TOLERANCE, MODEL_IDS
from app.ml.train import train


# Feature: heart-disease-mlops-platform, Property 11: Retraining reproducibility
@pytest.mark.slow
def test_property_11_reproducibility_within_tolerance():
    result = train(do_plots=False, do_mlflow=False, save=False)

    assert set(result.models) == set(MODEL_IDS)
    for name, res in result.models.items():
        locked = LOCKED_METRICS[name]
        for key in ("accuracy", "recall_1"):
            delta = abs(res.metrics[key] - locked[key])
            assert delta <= METRIC_TOLERANCE, (
                f"{name}.{key}={res.metrics[key]:.3f} deviates {delta:.3f} "
                f"from locked {locked[key]:.3f} (tol {METRIC_TOLERANCE})"
            )
    assert result.reproducibility_issues == []
