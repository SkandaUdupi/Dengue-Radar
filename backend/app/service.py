"""Core inference, model-registry, and dataset hot-reload service for DengueRadar."""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from dengueradar import config
from dengueradar.data_manager import (
    DEFAULT_AREAS_GEOJSON,
    DEFAULT_NEIGHBOURS_JSON,
    DEFAULT_PANEL_PATH,
    get_dataset_info,
    ingest_uploaded_dataset,
    load_area_metadata,
    load_areas_geojson,
    load_panel,
)
from dengueradar.registry import (
    MODEL_CATALOG,
    MODELS_DIR,
    RISK_LABELS,
    load_registry,
    save_registry,
    train_and_register_models,
)

FEATURE_LABELS: dict[str, str] = {
    "cases": "Current week cases",
    "cases_lag1": "Cases 1 week ago",
    "cases_lag2": "Cases 2 weeks ago",
    "cases_lag4": "Cases 4 weeks ago",
    "cases_trend_2w": "2-week case trend",
    "active_clusters": "Active NEA clusters",
    "largest_cluster_cases": "Largest cluster size",
    "neighbour_cases": "Neighbouring area cases",
    "island_cases": "Island-wide cases",
    "rain_mm_lag1_2": "Rainfall (1-2w lag, mm)",
    "rain_mm_lag3_4": "Rainfall (3-4w lag, mm)",
    "rain_mm_lag5_8": "Rainfall (5-8w lag, mm)",
    "rain_days_lag1_2": "Rainy days (1-2w lag)",
    "rain_days_lag3_4": "Rainy days (3-4w lag)",
    "rain_days_lag5_8": "Rainy days (5-8w lag)",
    "temp_mean_lag1_2": "Mean temp (1-2w lag, °C)",
    "temp_mean_lag3_4": "Mean temp (3-4w lag, °C)",
    "temp_mean_lag5_8": "Mean temp (5-8w lag, °C)",
    "week_sin": "Seasonal cycle (sin)",
    "week_cos": "Seasonal cycle (cos)",
    "area_km2": "Planning area size (km²)",
}


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return round(float(val), 3)


class DengueRadarService:
    """Thread-safe service managing models, dataset hot-reload, and predictions."""

    def __init__(
        self,
        panel_path: Path | None = None,
        models_dir: Path | None = None,
        areas_geojson_path: Path | None = None,
    ) -> None:
        self.panel_path = Path(os.getenv("DENGUERADAR_PANEL_PATH", str(panel_path or DEFAULT_PANEL_PATH)))
        self.models_dir = Path(os.getenv("DENGUERADAR_MODELS_DIR", str(models_dir or MODELS_DIR)))
        self.registry_path = self.models_dir / "registry.json"
        self.areas_geojson_path = Path(
            os.getenv("DENGUERADAR_AREAS_GEOJSON", str(areas_geojson_path or DEFAULT_AREAS_GEOJSON))
        )
        self._lock = threading.RLock()
        self._model_cache: dict[str, Any] = {}
        self.panel: pd.DataFrame = pd.DataFrame()
        self.dataset_info: dict[str, Any] = {}
        self.areas_geojson: dict[str, Any] = {}
        self.area_meta: dict[str, dict[str, Any]] = {}
        self.registry: dict[str, Any] = {}
        self._feature_stats: dict[str, tuple[float, float]] = {}
        self.reload_all()

    def reload_all(self) -> None:
        with self._lock:
            self.panel = load_panel(self.panel_path)
            self.dataset_info = get_dataset_info(self.panel, self.panel_path)
            self.areas_geojson = load_areas_geojson(self.areas_geojson_path)
            self.area_meta = load_area_metadata(self.areas_geojson_path)
            self._compute_feature_stats()

            if not self.registry_path.exists():
                self.registry = train_and_register_models(
                    panel_path=self.panel_path,
                    models_dir=self.models_dir,
                    registry_path=self.registry_path,
                )
            else:
                self.registry = load_registry(self.registry_path)

            env_active = os.getenv("DENGUERADAR_ACTIVE_MODEL")
            if env_active and env_active in self.registry.get("models", {}):
                self.registry["active_model"] = env_active

            self._model_cache.clear()

    def _compute_feature_stats(self) -> None:
        stats: dict[str, tuple[float, float]] = {}
        for feat in config.FEATURES:
            if feat in self.panel.columns:
                col = pd.to_numeric(self.panel[feat], errors="coerce")
                mean = float(col.mean()) if col.notna().any() else 0.0
                std = float(col.std()) if col.notna().any() else 1.0
                stats[feat] = (mean, std if std > 1e-6 else 1.0)
        self._feature_stats = stats

    def _resolve_model_id(self, model_id: str | None) -> str:
        resolved = model_id or self.registry.get("active_model", "random_forest")
        if resolved not in self.registry.get("models", {}):
            raise KeyError(
                f"Model '{resolved}' is not registered. Available: {list(self.registry.get('models', {}).keys())}"
            )
        return resolved

    def _get_model(self, model_id: str) -> Any:
        if model_id not in self._model_cache:
            entry = self.registry["models"][model_id]
            artifact_path = self.models_dir / entry["artifact"]
            if not artifact_path.exists():
                raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
            self._model_cache[model_id] = joblib.load(artifact_path)
        return self._model_cache[model_id]

    def _top_factors(self, model_id: str, row_values: dict[str, Any], top_k: int = 3) -> list[dict[str, Any]]:
        entry = self.registry["models"][model_id]
        importances = entry.get("feature_importances") or []
        if not importances:
            importances = [
                {"feature": "cases", "importance": 0.35},
                {"feature": "cases_lag1", "importance": 0.20},
                {"feature": "active_clusters", "importance": 0.15},
                {"feature": "neighbour_cases", "importance": 0.12},
                {"feature": "rain_mm_lag1_2", "importance": 0.10},
                {"feature": "temp_mean_lag1_2", "importance": 0.08},
            ]

        scored: list[tuple[float, dict[str, Any]]] = []
        for item in importances[:10]:
            feat = item["feature"]
            imp = float(item["importance"])
            val = _safe_float(row_values.get(feat))
            mean, std = self._feature_stats.get(feat, (0.0, 1.0))
            z = abs((val - mean) / std) if val is not None else 0.0
            score = imp * (1.0 + min(z, 4.0))
            label = FEATURE_LABELS.get(feat, feat)
            if val is None:
                text = f"{label}: missing (imputed)"
            else:
                direction = "above" if val >= mean else "below"
                text = f"{label}: {val:g} ({direction} historical avg {mean:.1f})"
            scored.append(
                (
                    score,
                    {
                        "feature": feat,
                        "value": val,
                        "importance": round(imp, 4),
                        "explanation": text,
                    },
                )
            )
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def get_health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "active_model": self.registry.get("active_model", "random_forest"),
                "registered_models": list(self.registry.get("models", {}).keys()),
                "dataset_rows": self.dataset_info.get("rows", 0),
                "dataset_fingerprint": self.dataset_info.get("fingerprint", "unknown"),
                "date_range": [self.dataset_info.get("date_min"), self.dataset_info.get("date_max")],
            }

    def list_models(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_model": self.registry.get("active_model"),
                "updated_at": self.registry.get("updated_at"),
                "catalog_available": [
                    {
                        "model_id": spec.model_id,
                        "display_name": spec.display_name,
                        "family": spec.family,
                        "description": spec.description,
                    }
                    for spec in MODEL_CATALOG.values()
                ],
                "models": list(self.registry.get("models", {}).values()),
            }

    def set_active_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            resolved = self._resolve_model_id(model_id)
            self.registry["active_model"] = resolved
            save_registry(self.registry, self.registry_path)
            return {"active_model": resolved, "status": "updated"}

    def retrain_models(self, model_ids: list[str] | None = None) -> dict[str, Any]:
        with self._lock:
            self.registry = train_and_register_models(
                model_ids=model_ids,
                panel_path=self.panel_path,
                models_dir=self.models_dir,
                registry_path=self.registry_path,
            )
            self._model_cache.clear()
            return self.list_models()

    def list_weeks(self) -> list[dict[str, str]]:
        with self._lock:
            grouped = (
                self.panel.groupby("week_start")["split"]
                .first()
                .reset_index()
                .sort_values("week_start", ascending=False)
            )
            return [
                {"week_start": row["week_start"].strftime("%Y-%m-%d"), "split": str(row["split"])}
                for _, row in grouped.iterrows()
            ]

    def predict_single(self, feature_values: dict[str, float | None], model_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            resolved = self._resolve_model_id(model_id)
            model = self._get_model(resolved)
            row = {feat: feature_values.get(feat, np.nan) for feat in config.FEATURES}
            df = pd.DataFrame([row])[config.FEATURES]
            pred_class = int(model.predict(df)[0])
            probs = model.predict_proba(df)[0]
            return {
                "model_id": resolved,
                "model_name": self.registry["models"][resolved]["display_name"],
                "predicted_class": pred_class,
                "predicted_risk": RISK_LABELS[pred_class],
                "probabilities": {
                    "Low": round(float(probs[0]), 4),
                    "Medium": round(float(probs[1]), 4),
                    "High": round(float(probs[2]), 4),
                },
                "top_factors": self._top_factors(resolved, row),
            }

    def predict_map(self, week_start: str | None = None, model_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            resolved = self._resolve_model_id(model_id)
            model = self._get_model(resolved)

            if week_start is None:
                target_ts = self.panel["week_start"].max()
            else:
                target_ts = pd.Timestamp(week_start)

            subset = self.panel[self.panel["week_start"] == target_ts].copy()
            if subset.empty:
                raise KeyError(f"No rows found for week_start='{week_start}'.")

            preds = model.predict(subset[config.FEATURES])
            probs = model.predict_proba(subset[config.FEATURES])
            summary = {"Low": 0, "Medium": 0, "High": 0}
            areas_out: list[dict[str, Any]] = []

            for idx, (_, row) in enumerate(subset.iterrows()):
                p_class = int(preds[idx])
                p_risk = RISK_LABELS[p_class]
                summary[p_risk] += 1
                area_id = str(row["area_id"])
                meta = self.area_meta.get(
                    area_id,
                    {"area_name": area_id, "region": "UNKNOWN", "area_km2": _safe_float(row.get("area_km2")) or 0.0},
                )
                actual_cls = int(row["risk_next2w"]) if "risk_next2w" in row and pd.notna(row["risk_next2w"]) else None
                cases_next = int(row["cases_next2w"]) if "cases_next2w" in row and pd.notna(row["cases_next2w"]) else None

                areas_out.append(
                    {
                        "area_id": area_id,
                        "area_name": meta["area_name"],
                        "region": meta["region"],
                        "area_km2": round(float(meta["area_km2"]), 2),
                        "cases": _safe_float(row.get("cases")),
                        "active_clusters": _safe_float(row.get("active_clusters")),
                        "rain_mm_lag1_2": _safe_float(row.get("rain_mm_lag1_2")),
                        "temp_mean_lag1_2": _safe_float(row.get("temp_mean_lag1_2")),
                        "predicted_class": p_class,
                        "predicted_risk": p_risk,
                        "probabilities": {
                            "Low": round(float(probs[idx][0]), 4),
                            "Medium": round(float(probs[idx][1]), 4),
                            "High": round(float(probs[idx][2]), 4),
                        },
                        "actual_class": actual_cls,
                        "actual_risk": RISK_LABELS[actual_cls] if actual_cls is not None else None,
                        "cases_next2w": cases_next,
                        "top_factors": self._top_factors(resolved, row.to_dict()),
                    }
                )

            areas_out.sort(key=lambda a: (a["predicted_class"], a["probabilities"]["High"], a["cases"] or 0), reverse=True)
            return {
                "week_start": target_ts.strftime("%Y-%m-%d"),
                "split": str(subset["split"].iloc[0]),
                "model_id": resolved,
                "model_name": self.registry["models"][resolved]["display_name"],
                "summary": summary,
                "areas": areas_out,
            }

    def get_area_history(self, area_id: str, up_to_week: str | None = None, limit: int = 16) -> dict[str, Any]:
        with self._lock:
            df = self.panel[self.panel["area_id"] == area_id].copy()
            if df.empty:
                raise KeyError(f"Unknown area_id '{area_id}'.")
            if up_to_week:
                df = df[df["week_start"] <= pd.Timestamp(up_to_week)]
            df = df.sort_values("week_start").tail(limit)
            meta = self.area_meta.get(area_id, {"area_id": area_id, "area_name": area_id, "region": "UNKNOWN", "area_km2": 0.0})

            latest_features = {}
            if not df.empty:
                last = df.iloc[-1]
                latest_features = {f: _safe_float(last.get(f)) for f in config.FEATURES}

            history = [
                {
                    "week_start": row["week_start"].strftime("%Y-%m-%d"),
                    "cases": _safe_float(row.get("cases")),
                    "active_clusters": _safe_float(row.get("active_clusters")),
                    "rain_mm_lag1_2": _safe_float(row.get("rain_mm_lag1_2")),
                    "temp_mean_lag1_2": _safe_float(row.get("temp_mean_lag1_2")),
                    "cases_next2w": int(row["cases_next2w"]) if pd.notna(row.get("cases_next2w")) else None,
                    "actual_risk": RISK_LABELS[int(row["risk_next2w"])] if pd.notna(row.get("risk_next2w")) else None,
                }
                for _, row in df.iterrows()
            ]
            return {
                "area": meta,
                "latest_features": latest_features,
                "history": history,
            }

    def upload_dataset(self, filename: str, content: bytes, retrain: bool = False) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower() or ".parquet"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            with self._lock:
                info = ingest_uploaded_dataset(
                    upload_path=tmp_path,
                    target_panel_path=self.panel_path,
                    neighbours_path=DEFAULT_NEIGHBOURS_JSON,
                )
                self.panel = load_panel(self.panel_path)
                self.dataset_info = get_dataset_info(self.panel, self.panel_path)
                self._compute_feature_stats()
                if retrain:
                    self.registry = train_and_register_models(
                        panel_path=self.panel_path,
                        models_dir=self.models_dir,
                        registry_path=self.registry_path,
                    )
                    self._model_cache.clear()
                return {
                    "status": "updated",
                    "dataset": info,
                    "retrained": retrain,
                    "active_model": self.registry.get("active_model", "random_forest"),
                }
        finally:
            tmp_path.unlink(missing_ok=True)
