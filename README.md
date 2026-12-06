# DengueRadar — End-to-End Singapore Dengue Risk Forecast & MLOps Platform

Predicts **2-week ahead dengue risk (Low / Medium / High)** across all **55 Singapore URA planning areas**, built with an **ERN (Express + React + Node.js)** web stack (no MongoDB required — uses Parquet & JSON model registry) connected to a **FastAPI ML Model Microservice**, packaged with **Docker**, deployable on **Kubernetes**, and automated with **GitHub Actions CI/CD**.

> **Disclaimer:** DengueRadar risk levels are ML model estimates, not official NEA warnings.

---

## Architecture (ERN + FastAPI ML Service)

```
React + Vite Frontend (Nginx / :80)
          │  /api/*
          ▼
Node.js + Express Backend Gateway (:5000)
          │  REST + Multipart Dataset Upload
          ▼
Python FastAPI ML Model Wrapper (:8000)
          ├── Pluggable Model Registry (models/registry.json + models/*.joblib)
          └── Processed Feature Store (Data/processed/panel.parquet + areas.geojson)
```

---

## End-to-End MLOps Steps Covered

| Step | Implementation |
|---|---|
| **(a) Problem Definition & Use Case** | Forecast 2-week ahead dengue risk (Low = 0, Medium = 1–9, High ≥ 10 cases) for 55 Singapore planning areas to support proactive vector-control planning. |
| **(b) Feature Engineering & Data Cleaning** | Leak-free weekly case lags (`cases_lag1/2/4`, `cases_trend_2w`), spatial neighbour/island totals, and lagged rainfall/temperature windows in `src/dengueradar/features.py` (verified by `tests/test_features.py`). Hot-reload dataset ingestion in `src/dengueradar/data_manager.py`. |
| **(c) Reproducible Model Development & Evaluation** | Pluggable model catalog & registry in `src/dengueradar/registry.py` (`RandomForest`, `HistGradientBoosting`, `ExtraTrees`, `PersistenceBaseline`) with 4-fold `TimeSeriesSplit(gap=2)` CV and 2020 test evaluation via `scripts/train_and_evaluate.py`. |
| **(d) Model Packaging** | FastAPI ML API wrapper (`backend/app/main.py`) + Express gateway (`server/src/index.js`) + React frontend (`frontend/`), containerized via `Dockerfile.ml`, `Dockerfile.server`, `Dockerfile.frontend`, and `docker-compose.yml`. |
| **(e) Model Deployment** | Kubernetes manifests in `k8s/` (`Namespace`, `ConfigMap`, `PersistentVolumeClaim` for live dataset/model updates, `Deployments`, `Services`, `Ingress`, and `kustomization.yaml`). |
| **(f) CI/CD Pipeline for ML** | GitHub Actions workflows in `.github/workflows/ci-ml.yml` (pytest, ML quality gates, Express/React builds, GHCR image publishing) and `.github/workflows/retrain-pipeline.yml` (automated retraining on dataset/model updates). |

---

## Running Locally (Development)

### 1. Train & Evaluate All Models
```bash
python3 -m venv .venv_mac
source .venv_mac/bin/activate
pip install -r requirements.txt
python scripts/train_and_evaluate.py --check-gates
```

### 2. Start the 3 Services
```bash
# Terminal 1 — FastAPI ML Model Service (port 8000)
PYTHONPATH=src uvicorn backend.app.main:app --reload --port 8000

# Terminal 2 — Express + Node.js API Gateway (port 5000)
cd server && npm install && npm run dev

# Terminal 3 — React + Vite Frontend (port 5173)
cd frontend && npm install && npm run dev
```
Open **http://localhost:5173**.

---

## Running with Docker Compose
```bash
docker compose up --build
```
- Frontend: `http://localhost:8080`
- Express API Gateway: `http://localhost:5000/api/health`
- FastAPI ML Docs: `http://localhost:8000/docs`

---

## Deploying to Kubernetes
```bash
# Build & push images (or let GitHub Actions push to GHCR on push to main)
kubectl apply -k k8s/

# Check rollout status
kubectl -n dengueradar get pods,svc,ingress

# Port-forward locally if testing on Minikube / Kind / Docker Desktop K8s
kubectl -n dengueradar port-forward svc/dengueradar-frontend 8080:80
```

---

## Live Data, Predictions & Verification

Every day, [`.github/workflows/live-update.yml`](.github/workflows/live-update.yml) does the following:

1. It saves NEA's current dengue clusters and recent daily weather into `Data/external/live/`. Days already saved are skipped.
2. It builds the live area × week table with the same rules as notebooks 02–04, in pandas (`src/dengueradar/live.py`), and predicts the latest week with the active model.
3. Two weeks later, it checks each prediction against the real snapshot and scores the model against the persistence baseline on the same rows.
4. It commits the results to `Data/live/`:

| File | Contents |
|---|---|
| `area_week_live.csv` | Live area × week table (same columns as `area_week.parquet`) |
| `predictions.csv` | One row per area per week: prediction, probabilities, and, once known, `actual_cases` / `actual_risk` |
| `live_metrics.json` | Macro-F1, accuracy and High recall on verified rows, model vs baseline, and per week |

Predictions for weeks that have passed are never changed. `history_complete=False` marks rows predicted before 4 weeks of snapshots existed. Only rows with `history_complete=True` can be compared with the validation scores.

Run it locally:
```bash
python scripts/fetch_dengue_live.py
python scripts/fetch_weather_api.py
python scripts/update_live.py
```
Optional: add a `DATAGOV_API_KEY` repository secret for a higher data.gov.sg rate limit.

### In Kubernetes (EKS)
[`k8s/live-update-cronjob.yaml`](k8s/live-update-cronjob.yaml) runs the same pipeline daily at 04:00 SGT inside the cluster. It is included in `kubectl apply -k k8s/`. Results stay on the shared volume next to the app:

| Path on `dengueradar-artifacts-pvc` | Contents |
|---|---|
| `/mnt/artifacts/live/raw/` | Saved NEA snapshots and daily weather. On the first run, this is seeded from the history in the ML image. |
| `/mnt/artifacts/live/out/` | `area_week_live.csv`, `predictions.csv`, `live_metrics.json` |

- The volume is `ReadWriteOnce` (an EBS disk on EKS), so the job is scheduled on the same node as the `dengueradar-ml` pod.
- It needs an ML image built from this version (with `shapely` and `Data/external/live/`).
- Optional: `kubectl -n dengueradar create secret generic dengueradar-secrets --from-literal=DATAGOV_API_KEY=...`
- Run it once by hand: `kubectl -n dengueradar create job --from=cronjob/dengueradar-live-update live-update-manual`

---

## Updating Datasets & Adding New Models

- **Update Dataset (UI or API):** Go to the **MLOps & Data Updates** tab in the web app and upload an updated `panel.parquet`, `area_week.parquet`, or `.csv` file (with optional one-click retraining). In Kubernetes, updated datasets and retrained models persist on `dengueradar-artifacts-pvc`.
- **Add a New Model to Test:** Add a new `ModelSpec` entry to `MODEL_CATALOG` in `src/dengueradar/registry.py`, then run `python scripts/train_and_evaluate.py` (or click **Retrain All Models** in the UI). The new model immediately appears in the map selector, What-If predictor, and Model Comparison dashboard.
