"""Dataset loading, validation, fingerprinting, and hot-reload management."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import config
from .features import build_panel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "Data" / "processed"
DEFAULT_PANEL_PATH = PROCESSED_DIR / "panel.parquet"
DEFAULT_AREAS_GEOJSON = PROCESSED_DIR / "areas.geojson"
DEFAULT_NEIGHBOURS_JSON = PROCESSED_DIR / "area_neighbours.json"

REQUIRED_PANEL_COLUMNS = {"area_id", "week_start", *config.FEATURES}
REQUIRED_AREA_WEEK_COLUMNS = {
    "area_id",
    "week_start",
    "area_km2",
    "cases",
    "active_clusters",
    "largest_cluster_cases",
    "rain_mm",
    "rain_days",
    "temp_mean",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_areas_geojson(path: Path = DEFAULT_AREAS_GEOJSON) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_area_metadata(path: Path = DEFAULT_AREAS_GEOJSON) -> dict[str, dict[str, Any]]:
    geo = load_areas_geojson(path)
    meta: dict[str, dict[str, Any]] = {}
    for feat in geo.get("features", []):
        props = feat.get("properties", {})
        area_id = props.get("area_id")
        if area_id:
            meta[area_id] = {
                "area_id": area_id,
                "area_name": props.get("area_name", area_id),
                "region": props.get("region", "UNKNOWN"),
                "area_km2": float(props.get("area_km2", 0.0)),
            }
    return meta


def load_neighbours(path: Path = DEFAULT_NEIGHBOURS_JSON) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def validate_panel(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_PANEL_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Panel dataset is missing required columns: {sorted(missing)}")
    out = df.copy()
    out["week_start"] = pd.to_datetime(out["week_start"])
    if "split" not in out.columns:
        out["split"] = "live"
    return out.sort_values(["week_start", "area_id"]).reset_index(drop=True)


def load_panel(path: Path = DEFAULT_PANEL_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Processed panel dataset not found at {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)
    return validate_panel(df)


def ingest_uploaded_dataset(
    upload_path: Path,
    target_panel_path: Path = DEFAULT_PANEL_PATH,
    neighbours_path: Path = DEFAULT_NEIGHBOURS_JSON,
) -> dict[str, Any]:
    """Validate an uploaded panel or area_week file (parquet/csv) and update panel.parquet."""
    suffix = upload_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(upload_path)
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(upload_path)
    else:
        raise ValueError("Unsupported file format. Upload a .parquet or .csv file.")

    cols = set(df.columns)
    if REQUIRED_PANEL_COLUMNS.issubset(cols):
        panel = validate_panel(df)
        dataset_type = "panel"
    elif REQUIRED_AREA_WEEK_COLUMNS.issubset(cols):
        df["week_start"] = pd.to_datetime(df["week_start"])
        neighbours = load_neighbours(neighbours_path)
        panel = build_panel(df, neighbours)
        dataset_type = "area_week"
    else:
        missing_panel = sorted(REQUIRED_PANEL_COLUMNS - cols)
        raise ValueError(
            f"Uploaded file does not match panel or area_week schema. "
            f"Missing panel columns: {missing_panel[:8]}"
        )

    target_panel_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(target_panel_path, index=False)
    info = get_dataset_info(panel, target_panel_path)
    info["ingested_from"] = dataset_type
    return info


def get_dataset_info(df: pd.DataFrame, path: Path = DEFAULT_PANEL_PATH) -> dict[str, Any]:
    splits = {str(k): int(v) for k, v in df["split"].value_counts(dropna=False).to_dict().items()}
    weeks = sorted(df["week_start"].dt.strftime("%Y-%m-%d").unique().tolist())
    return {
        "path": str(path.name),
        "fingerprint": file_sha256(path) if path.exists() else "in-memory",
        "rows": int(len(df)),
        "areas": int(df["area_id"].nunique()),
        "weeks": len(weeks),
        "date_min": weeks[0] if weeks else None,
        "date_max": weeks[-1] if weeks else None,
        "splits": splits,
        "features": list(config.FEATURES),
    }
