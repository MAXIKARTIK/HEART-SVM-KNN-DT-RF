"""Request schema: HeartInput with C2 validation ranges (Requirement 8)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.ml.config import RAW_FEATURES


class ModelName(StrEnum):
    decision_tree = "decision_tree"
    random_forest = "random_forest"
    knn = "knn"
    svm = "svm"


class HeartInput(BaseModel):
    """The 13 raw input fields with the exact C2 types/ranges, plus an optional model id."""

    # `model` is a legitimate field name here; disable Pydantic's protected-namespace warning.
    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "age": 54,
                "sex": 1,
                "cp": 0,
                "trestbps": 130,
                "chol": 246,
                "fbs": 0,
                "restecg": 1,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 1.4,
                "slope": 1,
                "ca": 0,
                "thal": 2,
                "model": "random_forest",
            }
        },
    )

    age: int = Field(ge=1, le=120, description="Age in years (1-120).")
    sex: Literal[0, 1]
    cp: Literal[0, 1, 2, 3]
    trestbps: int = Field(gt=0, description="Resting blood pressure (positive).")
    chol: int = Field(gt=0, description="Serum cholesterol (positive).")
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: int = Field(gt=0, description="Max heart rate achieved (positive).")
    exang: Literal[0, 1]
    oldpeak: float = Field(ge=0, description="ST depression (>= 0).")
    slope: Literal[0, 1, 2]
    ca: Literal[0, 1, 2, 3, 4]
    thal: Literal[0, 1, 2, 3]
    model: ModelName | None = Field(default=None, description="Optional model id; default RF.")

    def raw_features(self) -> dict:
        """Return the 13 raw features (excluding the model selector), in canonical order."""
        data = self.model_dump()
        return {key: data[key] for key in RAW_FEATURES}


class ExplainRequest(BaseModel):
    """Explain request: features + the prediction to explain + an optional free-text question."""

    model_config = ConfigDict(protected_namespaces=())

    features: HeartInput
    prediction: int = Field(ge=0, le=1)
    question: str | None = Field(default=None, max_length=1000)
