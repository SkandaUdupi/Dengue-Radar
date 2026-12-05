"""FastAPI application for DengueRadar ML serving & MLOps."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from .schemas import (  # noqa: E402
    DatasetUploadResponse,
    HealthResponse,
    MapPredictionsResponse,
    PredictRequest,
    PredictResponse,
    SetActiveModelRequest,
    TrainModelsRequest,
)
from .service import DengueRadarService  # noqa: E402

app = FastAPI(
    title="DengueRadar ML API",
    description="2-week ahead Singapore dengue risk prediction, multi-model registry, and dataset hot-reload API.",
    version="1.0.0",
)

cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_service: DengueRadarService | None = None


def get_service() -> DengueRadarService:
    global _service
    if _service is None:
        _service = DengueRadarService()
    return _service


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health() -> dict[str, Any]:
    return get_service().get_health()


@app.get("/api/areas", tags=["Geo"])
def get_areas() -> dict[str, Any]:
    return get_service().areas_geojson


@app.get("/api/weeks", tags=["Dataset"])
def get_weeks() -> list[dict[str, str]]:
    return get_service().list_weeks()


@app.get("/api/datasets/info", tags=["Dataset"])
def dataset_info() -> dict[str, Any]:
    return get_service().dataset_info


@app.post("/api/datasets/upload", response_model=DatasetUploadResponse, tags=["Dataset"])
async def upload_dataset(
    file: UploadFile = File(...),
    retrain: bool = Query(default=False, description="Retrain all registered models immediately after upload."),
) -> dict[str, Any]:
    content = await file.read()
    try:
        return get_service().upload_dataset(file.filename or "dataset.parquet", content, retrain=retrain)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models", tags=["Models"])
def list_models() -> dict[str, Any]:
    return get_service().list_models()


@app.post("/api/models/active", tags=["Models"])
def set_active_model(req: SetActiveModelRequest) -> dict[str, Any]:
    try:
        return get_service().set_active_model(req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/models/train", tags=["Models"])
def train_models(req: TrainModelsRequest) -> dict[str, Any]:
    try:
        return get_service().retrain_models(req.model_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict", response_model=PredictResponse, tags=["Predictions"])
def predict_single(req: PredictRequest) -> dict[str, Any]:
    try:
        return get_service().predict_single(req.features, model_id=req.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/predictions/map", response_model=MapPredictionsResponse, tags=["Predictions"])
def predict_map(
    week_start: str | None = Query(default=None, description="YYYY-MM-DD Monday week start; defaults to latest."),
    model_id: str | None = Query(default=None, description="Model ID; defaults to active model."),
) -> dict[str, Any]:
    try:
        return get_service().predict_map(week_start=week_start, model_id=model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/areas/{area_id}/history", tags=["Predictions"])
def area_history(
    area_id: str,
    up_to_week: str | None = Query(default=None),
    limit: int = Query(default=16, ge=4, le=104),
) -> dict[str, Any]:
    try:
        return get_service().get_area_history(area_id=area_id, up_to_week=up_to_week, limit=limit)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
