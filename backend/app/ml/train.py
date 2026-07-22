"""Reproducible training pipeline (Requirements 3, 4, 5).

Loads and validates ``heart.csv``, performs the locked stratified split, tunes each of the
four models with GridSearchCV (recall-scored, 3-fold), evaluates test metrics, serializes
the full serving pipelines, writes the serving schema, and (when available) logs runs to
MLflow with a Production promotion for Random Forest. MLflow and matplotlib are optional
and guarded so the core training runs without them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from app.ml.config import (
    DEFAULT_MODEL,
    FEATURE_ORDER_18,
    GRID_SCORING,
    KFOLD_RANDOM_STATE,
    KFOLD_SPLITS,
    LOCKED_METRICS,
    METRIC_TOLERANCE,
    MODEL_GRIDS,
    MODEL_IDS,
    OLDPEAK_OFFSET,
    ONEHOT_CATEGORIES,
    RAW_FEATURES,
    SCALER_MODELS,
)
from app.ml.data import load_dataset, train_test
from app.ml.preprocessing import build_pipeline

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
SCHEMA_PATH = ARTIFACTS_DIR / "schema.json"
PLOTS_DIR = ARTIFACTS_DIR / "plots"


@dataclass
class ModelResult:
    model_name: str
    best_params: dict
    metrics: dict
    issues: list[str] = field(default_factory=list)


@dataclass
class TrainResult:
    models: dict[str, ModelResult]
    estimators: dict
    schema_path: Path | None = None

    @property
    def reproducibility_issues(self) -> list[str]:
        out: list[str] = []
        for result in self.models.values():
            out.extend(result.issues)
        return out


def _kfold() -> StratifiedKFold:
    return StratifiedKFold(n_splits=KFOLD_SPLITS, shuffle=True, random_state=KFOLD_RANDOM_STATE)


def tune(model_name: str, X_train, y_train):
    """Tune one model via GridSearchCV (recall-scored, stratified 3-fold). Returns
    ``(best_estimator, best_params)`` where the estimator is a full serving pipeline."""
    pipeline = build_pipeline(model_name)
    grid = {f"clf__{key}": values for key, values in MODEL_GRIDS[model_name].items()}
    search = GridSearchCV(pipeline, grid, scoring=GRID_SCORING, n_jobs=-1, cv=_kfold())
    search.fit(X_train, y_train)
    best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best_params


def evaluate(estimator, X_test, y_test) -> dict:
    """Test-set accuracy and per-class precision/recall/F1 (Requirement 3.9)."""
    y_pred = estimator.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_0": float(precision[0]),
        "recall_0": float(recall[0]),
        "f1_0": float(f1[0]),
        "precision_1": float(precision[1]),
        "recall_1": float(recall[1]),
        "f1_1": float(f1[1]),
    }


def check_reproducibility(model_name: str, metrics: dict) -> list[str]:
    """Flag deviations > METRIC_TOLERANCE on accuracy or class-1 recall (Requirement 3.10)."""
    issues: list[str] = []
    locked = LOCKED_METRICS[model_name]
    for key in ("accuracy", "recall_1"):
        delta = abs(metrics[key] - locked[key])
        if delta > METRIC_TOLERANCE:
            issues.append(
                f"{model_name}.{key} deviated by {delta:.3f} "
                f"(got {metrics[key]:.3f}, expected {locked[key]:.3f}, tol {METRIC_TOLERANCE})"
            )
    return issues


def _boxcox_lambdas(estimator) -> dict:
    try:
        return {k: float(v) for k, v in estimator.named_steps["boxcox"].lambdas_.items()}
    except Exception:  # noqa: BLE001
        return {}


def write_schema(result: TrainResult, path: Path = SCHEMA_PATH) -> Path:
    """Write the serving schema documenting the exact serving contract (Requirement 5)."""
    prod_estimator = result.estimators.get(DEFAULT_MODEL)
    schema = {
        "feature_order_18": FEATURE_ORDER_18,
        "raw_features_13": RAW_FEATURES,
        "oldpeak_offset": OLDPEAK_OFFSET,
        "onehot_categories": ONEHOT_CATEGORIES,
        "onehot_drop": "first",
        "scaler_models": SCALER_MODELS,
        "boxcox_lambdas": _boxcox_lambdas(prod_estimator) if prod_estimator else {},
        "default_model": DEFAULT_MODEL,
        "models": {
            name: {
                "production": name == DEFAULT_MODEL,
                "best_params": res.best_params,
                "metrics": res.metrics,
            }
            for name, res in result.models.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2))
    return path


def save_estimators(estimators: dict, models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Serialize each full serving pipeline (preprocessing + classifier) with joblib."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, estimator in estimators.items():
        dest = models_dir / f"{name}.joblib"
        joblib.dump(estimator, dest)
        paths[name] = dest
    return paths


def generate_plots(estimators, X_test, y_test, plots_dir: Path = PLOTS_DIR) -> list[Path]:
    """Confusion matrix, ROC curve, and recall comparison (Requirement 4.2). Guarded."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
    except Exception:  # noqa: BLE001
        logger.warning("matplotlib/mlflow plotting unavailable; skipping plots")
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    prod = estimators[DEFAULT_MODEL]
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_estimator(prod, X_test, y_test, ax=ax)
    ax.set_title(f"Confusion Matrix ({DEFAULT_MODEL})")
    cm_path = plots_dir / "confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight")
    plt.close(fig)
    paths.append(cm_path)

    fig, ax = plt.subplots()
    for name, estimator in estimators.items():
        RocCurveDisplay.from_estimator(estimator, X_test, y_test, ax=ax, name=name)
    ax.set_title("ROC Curves")
    roc_path = plots_dir / "roc_curve.png"
    fig.savefig(roc_path, bbox_inches="tight")
    plt.close(fig)
    paths.append(roc_path)

    from sklearn.metrics import recall_score

    fig, ax = plt.subplots()
    names = list(estimators)
    recalls = [
        recall_score(y_test, est.predict(X_test), pos_label=1) for est in estimators.values()
    ]
    ax.bar(names, recalls, color="#c0392b")
    ax.set_ylabel("Class-1 recall")
    ax.set_title("Recall comparison (disease class)")
    recall_path = plots_dir / "recall_comparison.png"
    fig.savefig(recall_path, bbox_inches="tight")
    plt.close(fig)
    paths.append(recall_path)

    return paths


def log_to_mlflow(result: TrainResult, plot_paths: list[Path]) -> None:
    """Log params/metrics/plots and register versions, promoting RF to Production. Guarded."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        from app.core.config import get_settings
    except Exception:  # noqa: BLE001
        logger.warning("mlflow unavailable; skipping experiment tracking/registration")
        return

    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("heart-disease")
    client = MlflowClient()

    for name, res in result.models.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(res.best_params)
            mlflow.log_metrics(res.metrics)
            for plot in plot_paths:
                mlflow.log_artifact(str(plot), artifact_path="plots")
            model_info = mlflow.sklearn.log_model(result.estimators[name], artifact_path="model")
            registered = mlflow.register_model(model_info.model_uri, f"heart-{name}")
            if name == DEFAULT_MODEL:
                client.transition_model_version_stage(
                    name=f"heart-{name}",
                    version=registered.version,
                    stage=settings.model_prod_stage,
                )


def train(
    csv_path: str | None = None,
    do_plots: bool = True,
    do_mlflow: bool = True,
    save: bool = True,
) -> TrainResult:
    """Full training pipeline. Returns a TrainResult with per-model metrics and issues."""
    df = load_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test(df)

    models: dict[str, ModelResult] = {}
    estimators: dict = {}
    for model_name in MODEL_IDS:
        estimator, best_params = tune(model_name, X_train, y_train)
        metrics = evaluate(estimator, X_test, y_test)
        issues = check_reproducibility(model_name, metrics)
        estimators[model_name] = estimator
        models[model_name] = ModelResult(model_name, best_params, metrics, issues)
        logger.info("Trained %s: %s (issues=%s)", model_name, metrics, issues)

    result = TrainResult(models=models, estimators=estimators)

    if save:
        save_estimators(estimators)
        result.schema_path = write_schema(result)
    plot_paths = generate_plots(estimators, X_test, y_test) if do_plots else []
    if do_mlflow:
        log_to_mlflow(result, plot_paths)

    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    result = train()
    if result.reproducibility_issues:
        logger.error("Reproducibility issues: %s", result.reproducibility_issues)
        return 1
    logger.info("Training complete; all models within tolerance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
