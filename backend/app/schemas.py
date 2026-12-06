"""Pydantic schemas for DengueRadar FastAPI backend."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    model_id: str | None = Field(default=None, description="Registered model ID; defaults to active model.")
    features: dict[str, float | None] = Field(..., description="Feature map matching config.FEATURES.")


class FactorContribution(BaseModel):
    feature: str
    value: float | None
    importance: float
    explanation: str


class PredictResponse(BaseModel):
    model_id: str
    model_name: str
    predicted_class: int
    predicted_risk: str
    probabilities: dict[str, float]
    top_factors: list[FactorContribution]


class SetActiveModelRequest(BaseModel):
    model_id: str


class TrainModelsRequest(BaseModel):
    model_ids: list[str] | None = Field(
        default=None,
        description="Optional list of catalog model IDs to retrain. Null retrains all models.",
    )


class HealthResponse(BaseModel):
    status: str
    active_model: str
    registered_models: list[str]
    dataset_rows: int
    dataset_fingerprint: str
    date_range: list[str | None]


class AreaPredictionItem(BaseModel):
    area_id: str
    area_name: str
    region: str
    area_km2: float
    cases: float | None
    active_clusters: float | None
    rain_mm_lag1_2: float | None
    temp_mean_lag1_2: float | None
    predicted_class: int
    predicted_risk: str
    probabilities: dict[str, float]
    actual_class: int | None
    actual_risk: str | None
    cases_next2w: int | None
    top_factors: list[FactorContribution]


class MapPredictionsResponse(BaseModel):
    week_start: str
    split: str
    model_id: str
    model_name: str
    summary: dict[str, int]
    areas: list[AreaPredictionItem]


class DatasetUploadResponse(BaseModel):
    status: str
    dataset: dict[str, Any]
    retrained: bool
    active_model: str
