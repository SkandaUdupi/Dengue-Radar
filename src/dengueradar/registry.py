"""Pluggable, reproducible model catalog, training, evaluation, and registry.

Adding a new candidate model requires only adding an entry to `MODEL_CATALOG`
and running `python scripts/train_and_evaluate.py` (or triggering retrain via API).
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from . import config
from .data_manager import DEFAULT_PANEL_PATH, get_dataset_info, load_panel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"
RISK_LABELS = {0: "Low", 1: "Medium", 2: "High"}


class PersistenceBaselineClassifier(BaseEstimator, ClassifierMixin):
    """Rule-based baseline: predicts 2-week risk directly from current cases."""

    def __init__(self, medium_from: int = config.MEDIUM_FROM, high_from: int = config.HIGH_FROM):
        self.medium_from = medium_from
        self.high_from = high_from
        self.classes_ = np.array([0, 1, 2])

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PersistenceBaselineClassifier":
        self.classes_ = np.array([0, 1, 2])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cases = pd.Series(X["cases"]).fillna(0).to_numpy()
        preds = np.where(
            cases >= self.high_from,
            2,
            np.where(cases >= self.medium_from, 1, 0),
        )
        return preds.astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        preds = self.predict(X)
        probs = np.full((len(preds), 3), 0.05, dtype=float)
        for i, c in enumerate(preds):
            probs[i, c] = 0.90
        return probs


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    family: str
    description: str
    builder: Callable[[], Any]


def _build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def _build_hist_gradient_boosting() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.06,
                    max_depth=6,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _build_extra_trees() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=300,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _build_persistence_baseline() -> PersistenceBaselineClassifier:
    return PersistenceBaselineClassifier()


MODEL_CATALOG: dict[str, ModelSpec] = {
    "random_forest": ModelSpec(
        model_id="random_forest",
        display_name="Random Forest (Balanced)",
        family="Bagged Trees",
        description="300 balanced decision trees with min_samples_leaf=5; handles non-linear case and weather lags.",
        builder=_build_random_forest,
    ),
    "hist_gradient_boosting": ModelSpec(
        model_id="hist_gradient_boosting",
        display_name="HistGradientBoosting (Balanced)",
        family="Gradient Boosting",
        description="Histogram-based gradient boosted trees with native missing-value support and balanced class weights.",
        builder=_build_hist_gradient_boosting,
    ),
    "extra_trees": ModelSpec(
        model_id="extra_trees",
        display_name="Extra Trees (Balanced)",
        family="Randomized Trees",
        description="Extremely randomized trees with median imputation for fast ensemble variance reduction.",
        builder=_build_extra_trees,
    ),
    "persistence_baseline": ModelSpec(
        model_id="persistence_baseline",
        display_name="Persistence Baseline",
        family="Rule Baseline",
        description="Predicts future 2-week risk directly from current week case counts (0 / 1-9 / >=10).",
        builder=_build_persistence_baseline,
    ),
}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=["Low", "Medium", "High"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    per_class_recall = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    per_class_precision = precision_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "high_recall": round(float(per_class_recall[2]), 4),
        "high_precision": round(float(per_class_precision[2]), 4),
        "high_f1": round(float(per_class_f1[2]), 4),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in ["Low", "Medium", "High"]
        },
        "confusion_matrix": cm,
    }


def extract_feature_importances(model: Any, features: list[str]) -> list[dict[str, Any]]:
    estimator = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        return []
    pairs = sorted(
        zip(features, [float(v) for v in importances]),
        key=lambda x: x[1],
        reverse=True,
    )
    return [{"feature": feat, "importance": round(val, 4)} for feat, val in pairs]


def _run_time_series_cv(
    spec: ModelSpec,
    train_df: pd.DataFrame,
    features: list[str],
    n_splits: int = 4,
    gap: int = 2,
) -> list[float]:
    weeks = sorted(train_df["week_start"].unique())
    if len(weeks) < (n_splits + 2):
        return []
    cv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    scores: list[float] = []
    for fit_idx, check_idx in cv.split(weeks):
        fit_weeks = [weeks[i] for i in fit_idx]
        check_weeks = [weeks[i] for i in check_idx]
        fit = train_df[train_df["week_start"].isin(fit_weeks)]
        check = train_df[train_df["week_start"].isin(check_weeks)]
        if fit.empty or check.empty:
            continue
        model = spec.builder()
        model.fit(fit[features], fit["risk_next2w"])
        pred = model.predict(check[features])
        scores.append(round(float(f1_score(check["risk_next2w"], pred, average="macro", zero_division=0)), 4))
    return scores


def load_registry(registry_path: Path = REGISTRY_PATH) -> dict[str, Any]:
    if registry_path.exists():
        return json.loads(registry_path.read_text(encoding="utf-8"))
    return {
        "active_model": "random_forest",
        "updated_at": None,
        "dataset": None,
        "features": list(config.FEATURES),
        "models": {},
    }


def save_registry(registry: dict[str, Any], registry_path: Path = REGISTRY_PATH) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def train_and_register_models(
    model_ids: list[str] | None = None,
    panel_path: Path = DEFAULT_PANEL_PATH,
    models_dir: Path = MODELS_DIR,
    registry_path: Path = REGISTRY_PATH,
) -> dict[str, Any]:
    """Reproducibly train, cross-validate, evaluate, and register selected models."""
    panel = load_panel(panel_path)
    features = list(config.FEATURES)
    train_df = panel[panel["split"] == "train"].copy()
    val_df = panel[panel["split"] == "validate"].copy()
    test_df = panel[panel["split"] == "test"].copy()

    if train_df.empty:
        raise ValueError("Dataset contains no 'train' split rows.")

    selected = model_ids or list(MODEL_CATALOG.keys())
    unknown = [m for m in selected if m not in MODEL_CATALOG]
    if unknown:
        raise ValueError(f"Unknown model_id(s): {unknown}. Available: {list(MODEL_CATALOG.keys())}")

    models_dir.mkdir(parents=True, exist_ok=True)
    registry = load_registry(registry_path)
    dataset_info = get_dataset_info(panel, panel_path)

    for model_id in selected:
        spec = MODEL_CATALOG[model_id]
        cv_scores = _run_time_series_cv(spec, train_df, features)
        model = spec.builder()
        model.fit(train_df[features], train_df["risk_next2w"])

        val_metrics = (
            evaluate_predictions(val_df["risk_next2w"].to_numpy(), model.predict(val_df[features]))
            if not val_df.empty
            else None
        )
        test_metrics = (
            evaluate_predictions(test_df["risk_next2w"].to_numpy(), model.predict(test_df[features]))
            if not test_df.empty
            else None
        )

        artifact_name = f"{model_id}.joblib"
        artifact_path = models_dir / artifact_name
        joblib.dump(model, artifact_path)

        registry["models"][model_id] = {
            "model_id": model_id,
            "display_name": spec.display_name,
            "family": spec.family,
            "description": spec.description,
            "artifact": artifact_name,
            "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "dataset_fingerprint": dataset_info["fingerprint"],
            "cv_macro_f1": cv_scores,
            "cv_macro_f1_mean": round(float(np.mean(cv_scores)), 4) if cv_scores else None,
            "validation": val_metrics,
            "test": test_metrics,
            "feature_importances": extract_feature_importances(model, features),
        }

    # Pick best non-baseline model by test macro_f1 if active_model isn't set/present
    if registry.get("active_model") not in registry["models"]:
        candidates = [
            m for mid, m in registry["models"].items()
            if mid != "persistence_baseline" and m.get("test")
        ]
        if candidates:
            best = max(candidates, key=lambda m: m["test"]["macro_f1"])
            registry["active_model"] = best["model_id"]
        else:
            registry["active_model"] = selected[0]

    registry["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    registry["dataset"] = dataset_info
    registry["features"] = features

    # Keep models/features.json synchronized for backward compatibility
    (models_dir / "features.json").write_text(json.dumps(features, indent=2), encoding="utf-8")
    save_registry(registry, registry_path)
    return registry
