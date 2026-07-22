"""Locked ML specification (Constraints C1-C6).

These values are verified ground truth from the source notebook and MUST be encoded
exactly. Nothing here may drift without re-verifying against `heart.csv`.
"""

from __future__ import annotations

# --- C1: dataset facts -------------------------------------------------------
DATASET_ROWS = 303
DATASET_COLUMNS = 14
CSV_COLUMN_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

# --- Raw features (13, excluding target) -------------------------------------
RAW_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# Continuous features that receive a Box-Cox transform (C3.5).
CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Categorical features one-hot encoded with drop_first (C3.1).
ONEHOT_FEATURES = ["cp", "restecg", "thal"]

# Explicit categories so single-row inference matches training (C3.1).
ONEHOT_CATEGORIES = {
    "cp": [0, 1, 2, 3],
    "restecg": [0, 1, 2],
    "thal": [0, 1, 2, 3],
}

# Columns left unchanged by the encoder (C3.1).
PASSTHROUGH_FEATURES = [
    "age",
    "sex",
    "trestbps",
    "chol",
    "fbs",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
]

# --- C3.2: final 18-column processed-feature order ---------------------------
FEATURE_ORDER_18 = [
    "age",
    "sex",
    "trestbps",
    "chol",
    "fbs",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "cp_1",
    "cp_2",
    "cp_3",
    "restecg_1",
    "restecg_2",
    "thal_1",
    "thal_2",
    "thal_3",
]

# --- C3.4: oldpeak offset before Box-Cox -------------------------------------
OLDPEAK_OFFSET = 0.001

# --- C3.3: train/test split --------------------------------------------------
TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 0
EXPECTED_TRAIN_ROWS = 242
EXPECTED_TEST_ROWS = 61

# --- C4: hyperparameter tuning helper ----------------------------------------
KFOLD_SPLITS = 3
KFOLD_RANDOM_STATE = 0
GRID_SCORING = "recall"

# --- C6: model selection -----------------------------------------------------
MODEL_IDS = ["decision_tree", "random_forest", "knn", "svm"]
DEFAULT_MODEL = "random_forest"
SCALER_MODELS = ["knn", "svm"]  # StandardScaler only inside these pipelines (C3.6)

# --- C5: grids, verified best params, and locked test metrics ----------------
# Grids are expressed relative to each estimator (pipeline steps use the `clf__` prefix
# applied in build_pipeline / training).
MODEL_GRIDS = {
    "decision_tree": {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3],
        "min_samples_split": [2, 3, 4],
        "min_samples_leaf": [1, 2],
    },
    "random_forest": {
        "n_estimators": [10, 30, 50, 70, 100],
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3, 4],
        "min_samples_split": [2, 3, 4, 5],
        "min_samples_leaf": [1, 2, 3],
        "bootstrap": [True, False],
    },
    "knn": {
        "n_neighbors": list(range(1, 12)),  # 1..11
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "svm": {
        "C": [0.0011, 0.005, 0.01, 0.05, 0.1, 1, 10, 20],
        "kernel": ["linear", "rbf", "poly"],
        "gamma": ["scale", "auto", 0.1, 0.5, 1, 5],
        "degree": [2, 3, 4],
    },
}

# Verified best params (C5).
BEST_PARAMS = {
    "decision_tree": {
        "criterion": "entropy",
        "max_depth": 2,
        "min_samples_leaf": 1,
        "min_samples_split": 2,
    },
    "random_forest": {
        "bootstrap": True,
        "criterion": "gini",
        "max_depth": 2,
        "min_samples_leaf": 3,
        "min_samples_split": 2,
        "n_estimators": 30,
    },
    "knn": {"n_neighbors": 9, "p": 1, "weights": "uniform"},
    "svm": {"C": 0.0011, "degree": 2, "gamma": "scale", "kernel": "linear"},
}

# Locked test-set metrics (C5). Used for the reproducibility guard (Requirement 3.10).
LOCKED_METRICS = {
    "decision_tree": {"accuracy": 0.79, "precision_1": 0.78, "recall_1": 0.85, "f1_1": 0.81},
    "random_forest": {"accuracy": 0.84, "precision_1": 0.83, "recall_1": 0.88, "f1_1": 0.85},
    "knn": {"accuracy": 0.84, "precision_1": 0.85, "recall_1": 0.85, "f1_1": 0.85},
    "svm": {
        "accuracy": 0.79,
        "precision_1": 0.73,
        "recall_1": 0.97,
        "f1_1": 0.83,
        "recall_0": 0.57,
    },
}

# Reproducibility tolerance (Requirement 3.10): absolute deviation allowed on
# accuracy and class-1 recall vs the locked values above.
METRIC_TOLERANCE = 0.03

# C2 validation ranges, expressed for reuse by schemas and generators.
# Each entry: (kind, spec). kind in {"range", "enum", "positive"}.
C2_RANGES = {
    "age": ("range", (1, 120)),
    "sex": ("enum", (0, 1)),
    "cp": ("enum", (0, 1, 2, 3)),
    "trestbps": ("positive", None),
    "chol": ("positive", None),
    "fbs": ("enum", (0, 1)),
    "restecg": ("enum", (0, 1, 2)),
    "thalach": ("positive", None),
    "exang": ("enum", (0, 1)),
    "oldpeak": ("nonneg_float", None),
    "slope": ("enum", (0, 1, 2)),
    "ca": ("enum", (0, 1, 2, 3, 4)),
    "thal": ("enum", (0, 1, 2, 3)),
}
