from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app import main as backend_main
from backend.app.service import DengueRadarService
from dengueradar import config

ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "Data" / "processed" / "panel.parquet"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api_test")
    panel_copy = tmp / "panel.parquet"
    panel_copy.write_bytes(PANEL_PATH.read_bytes())
    models_dir = tmp / "models"

    # Train lightweight models into isolated temp dir so tests never mutate repo artifacts
    from dengueradar.registry import train_and_register_models

    train_and_register_models(
        model_ids=["persistence_baseline", "hist_gradient_boosting"],
        panel_path=panel_copy,
        models_dir=models_dir,
        registry_path=models_dir / "registry.json",
    )

    svc = DengueRadarService(panel_path=panel_copy, models_dir=models_dir)
    backend_main._service = svc
    return TestClient(backend_main.app)


def test_health_and_metadata(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["dataset_rows"] > 0

    assert client.get("/api/areas").status_code == 200
    assert len(client.get("/api/weeks").json()) > 10


def test_map_and_single_predictions(client):
    map_resp = client.get("/api/predictions/map")
    assert map_resp.status_code == 200
    data = map_resp.json()
    assert len(data["areas"]) == 55
    assert sum(data["summary"].values()) == 55

    panel = pd.read_parquet(PANEL_PATH)
    sample = panel.dropna(subset=config.FEATURES).iloc[0]
    payload = {
        "model_id": "hist_gradient_boosting",
        "features": {f: float(sample[f]) for f in config.FEATURES},
    }
    pred_resp = client.post("/api/predict", json=payload)
    assert pred_resp.status_code == 200
    pred = pred_resp.json()
    assert pred["predicted_risk"] in {"Low", "Medium", "High"}
    assert len(pred["top_factors"]) == 3


def test_switch_active_model_and_history(client):
    r = client.post("/api/models/active", json={"model_id": "persistence_baseline"})
    assert r.status_code == 200
    assert r.json()["active_model"] == "persistence_baseline"

    hist = client.get("/api/areas/AM/history?limit=8")
    assert hist.status_code == 200
    assert len(hist.json()["history"]) == 8
