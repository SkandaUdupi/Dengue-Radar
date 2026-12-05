# DengueRadar — Work Plan (5 people: Preprocessing · Modelling · Deployment · Frontend)

## 1. Goal (unchanged from the proposal)
For each **planning area in Singapore**, predict dengue risk for the **next 2 weeks** as **Low / Medium / High**:
- Use a **Random Forest**, compared with **Gradient Boosting** and a **recent-activity baseline**.
- Evaluate with **precision / recall / F1**.
- Show the results on an **interactive map** with dengue clusters, weather trends and the factors behind each prediction.
- The risk levels are model estimates, not NEA warnings.

## 2. Data
**Already in `Data/`:**

| File | What it really is | Used for |
|---|---|---|
| `DengueCases*.geojson` (5 regions) | One snapshot, Feb–Mar 2023: 150 grid cells about 200 m across, 167 cases | Map layer / sanity check |
| `DengueClustersGEOJSON.geojson` | One snapshot, 17–23 Nov 2026: 17 clusters, 83 cases | Input for the live prediction |
| `HistoricalRainfallacrossSingapore2020–2024.csv` | 5-min rainfall per station, about 5 GB | 2020 test-period weather, recent weather trends |
| `AirTemperature…json`, `Rainfall…json` | API documentation only, no readings | Fetching live weather from the data.gov.sg API |

**Gap:** there are no dengue counts by area over time and no temperature data, so a 2-week forecast can't be trained from these files alone.

**To download (into `Data/external/`):**

| # | Dataset | Why | Link |
|---|---|---|---|
| 1 | SGCharts historical dengue clusters | **Essential.** About 340 weekly snapshots of NEA's cluster page, May 2013–Nov 2020, with block-level address, lat/lon and cases. Gives the area × week history. | https://outbreak.sgcharts.com/sgcharts.zip |
| 2 | MSS Historical Daily Weather, 2013–2020 | **Essential.** Daily rainfall and temperature per station for the training years | https://data.gov.sg/dataset/historical-daily-weather |
| 3 | URA MP2019 Planning Area Boundary (No Sea) | **Essential.** The 55 "areas" on the map | https://data.gov.sg/datasets/d_4765db0e87b9c86336792efe8a1f7a66/view |
| 4 | MOH Weekly Infectious Disease Bulletin 2012–2022 | Optional. Cross-checks the archive totals | https://data.gov.sg/datasets/d_ca168b2cb763640d72c4600a68f9909e/view |

## 3. Model design
- **Row:** one planning area × one week. That's about 55 × 300 rows, roughly 16k.
- **Label:** cases in the area in the snapshot 2 weeks later, binned into Low / Medium / High. Thresholds are set on training years only (starting point: 0 / 1–9 / ≥10).
- **Features** (only information known at week *t*):
  - Area cases now and 1, 2 and 4 weeks ago, and the 2-week trend.
  - Active clusters and largest cluster size.
  - Cases in neighbouring areas and the national total.
  - Rainfall and temperature averaged over lags of 1–2, 3–4 and 5–8 weeks, and rainy-day counts.
  - Week of year (sine/cosine) and area size.
- **Split by time, never shuffled:** train 2014–2018, validate 2019, test Jan–Jun 2020.
- **Models:** persistence baseline, Random Forest, Gradient Boosting. The headline metric is **recall on the High class**, plus macro-F1.
- **Explanations:** SHAP gives the top 3 factors per area per week.

## 4. Shared file formats (agreed on day 1 so everyone can work in parallel)
All files go in `data/processed/`. Everyone uses small fake samples with these columns until the real files exist.

| File | From → To | Columns |
|---|---|---|
| `dengue_snapshots.parquet` | Prep A → Prep B | snapshot_date, address, lat, lon, cases, cluster_id, recent_cases_in_cluster, total_cases_in_cluster, source |
| `weather_daily.parquet` | Prep B → Prep B | date, station_id, lat, lon, rain_mm, temp_mean, temp_max, temp_min |
| `areas.geojson` | Prep A → all | area_id, area_name, region, area_km2, geometry (+ `area_neighbours.json`) |
| `panel.parquet` | Prep B → Modelling | area_id, week_start, feature columns…, cases_next2w, risk_next2w (0/1/2), split |
| `models/*.joblib` + `feature_list.json` | Modelling → Deployment | trained baseline / RF / GB |
| `predictions.parquet` | Modelling, Deployment → Frontend | area_id, week_start, model, pred_class, p_low, p_med, p_high, actual_class |
| `area_factors.parquet` | Modelling → Frontend | area_id, week_start, rank, feature, shap_value, plain_text |
| `metrics.json` | Modelling → Frontend | per-model precision/recall/F1 per class, macro-F1, confusion matrix |

## 5. Work distribution

### Person 1 — Preprocessing A: dengue data and areas
**Files:** `src/dengueradar/load_dengue.py`, `src/dengueradar/spatial.py`
1. Download the SGCharts archive and URA planning-area boundaries (and optionally the MOH bulletin).
2. Parse about 340 `YYMMDD-clusters.csv` files (no header; 9 columns). Clean addresses, remove duplicates, drop coordinates outside Singapore, and turn `-1` into missing values. Either correct the files in `incorrect_latitude_longitude/` or drop them and record that.
3. Convert the current NEA clusters file and the 2023 case-grid files to the same format (the case count is in the `JOIN_COUNT` field inside the HTML description).
4. Assign every dengue location to a planning area and build the neighbour list (areas that share a border).
5. Check the data: weekly archive totals vs the MOH national counts (chart and correlation).
- **Hands over:** `dengue_snapshots.parquet`, `areas.geojson`, `area_neighbours.json`, and a data-quality note for the report.

### Person 2 — Preprocessing B: weather data and the training table
**Files:** `src/dengueradar/load_weather.py`, `src/dengueradar/features.py`, `src/dengueradar/config.py`, `notebooks/01_eda.ipynb`
1. Download MSS daily weather for 2013–2020. Turn the 5 GB 5-minute rainfall files into daily totals per station using DuckDB, and check them against MSS for 2020.
2. Fill short station gaps (3 days or less). Give each area a weather value as an inverse-distance-weighted average of its 3 nearest stations.
3. Build the area × week table with all features and labels. Choose the Low/Medium/High thresholds from training years only.
4. Write tests that prove no feature uses data from after week *t*.
5. EDA notebook: seasonality, how far rainfall leads cases, and class balance.
- **Hands over:** `weather_daily.parquet`, `panel.parquet`, and the EDA figures.

### Person 3 — Modelling and evaluation
**Files:** `src/dengueradar/train.py`, `evaluate.py`, `explain.py`, `notebooks/02_results.ipynb`
1. Build the persistence baseline, the Random Forest (balanced classes) and Gradient Boosting, tuned with time-series cross-validation on 2014–2018.
2. Optionally tune the High-class threshold on 2019 data to favour recall.
3. Test on 2020 data: per-class precision/recall/F1, macro-F1, confusion matrices, results by region, and error analysis.
4. Compare weather-only, cases-only and all features, to answer the proposal's question of whether weather adds value.
5. Feature importance and SHAP, with the top 3 factors per area written as plain sentences.
- **Hands over:** `models/*.joblib`, `predictions.parquet` (test weeks), `area_factors.parquet`, `metrics.json`, and the results section of the report.
- *Starts on a fake table with the agreed columns until Person 2 delivers.*

### Person 4 — Deployment: pipeline, live predictions and hosting
**Files:** `scripts/download_data.py`, `scripts/run_pipeline.py`, `src/dengueradar/predict.py`, `src/dengueradar/live.py`, `requirements.txt`, `README.md`, `tests/`
1. **Day 1:** set up the repo, `venv` and `requirements.txt` (geopandas, shapely, duckdb, scikit-learn, shap, folium, streamlit, streamlit-folium, pyarrow, joblib), and create the fake files in the agreed formats for everyone.
2. A one-command pipeline, `python scripts/run_pipeline.py`, that runs download → preprocess → train → evaluate → predict.
3. **Live prediction:** fetch the current NEA dengue clusters and the last 8 weeks of rainfall and temperature from the data.gov.sg API (the endpoints in `Data/*.json`). Build the features, load the saved model and write the live rows to `predictions.parquet`. Save each fetched snapshot so lag features build up over time.
4. Host the dashboard on Streamlit Community Cloud from a GitHub repo. Keep the raw 5 GB data out of git and ship only the small processed files and models.
5. Tests: a smoke test for the pipeline and a check that the live prediction runs, ideally in a GitHub Actions run.
- **Hands over:** a reproducible pipeline, the live prediction, a public demo URL, and setup instructions in the README.

### Person 5 — Frontend: interactive dashboard
**Files:** `app/streamlit_app.py`, `app/pages/*.py`, `app/components/*.py`
1. **Risk map page:** a Folium map of planning areas coloured Low/Medium/High, with a dengue-cluster overlay toggle. A week selector covers the 2020 test weeks plus "Live", and a predicted-vs-actual view is available for past weeks.
2. **Area detail panel:** 12-week charts of cases and rainfall/temperature, risk probabilities, and the top 3 factors.
3. **Model performance page:** metric tables, confusion matrices and feature-importance chart from `metrics.json`.
4. **About page:** data sources and credits (NEA, SG Outbreak, MSS, URA), the "not an official NEA warning" note, and limitations.
5. Built on the fake files from day 1, then switched to real outputs. Also writes a 3–5 minute demo script for the presentation.
- **Hands over:** the working dashboard and the demo flow.

### Shared by everyone
- Each person writes their own section of the final report.
- Person 3 owns the results and limitations sections; Person 4 assembles the report.
- Everyone presents their own part

## 6. Order and dependencies
```
Day 1 (all):      agree on the file formats; Person 4 sets up the repo and the fake files
Phase 1:          Person 1 (dengue + areas) ─┐
                  Person 2 (weather)  ───────┴─► Person 2 builds panel.parquet
                  Person 3 writes the model code on the fake table · Person 5 builds the UI on fake files · Person 4 builds the pipeline and live fetch
Phase 2:          Person 3 trains and evaluates on the real table ─► Person 4 adds live prediction ─► Person 5 connects the real outputs
Phase 3:          Person 4 deploys · everyone writes the report and presentation
```
**Critical path:** Person 1 → Person 2 → Person 3. A short check-in whenever a file format changes.

## 7. Known limitations (for the report)
- The archive only counts cases inside NEA clusters, not every notified case, and its addresses come from PDF-to-CSV conversion.
- Training data ends in 2020.
- Live lag features start from a single snapshot and improve as snapshots are saved.

## 8. How we know it works
1. The table has about 55 areas × about 300 weeks. Archive totals track the MOH weekly curve. The no-future-data tests pass.
2. `reports/metrics.md` shows the Random Forest beating the baseline on macro-F1 and High-class recall on 2020 data.
3. `streamlit run app/streamlit_app.py` works locally and at the hosted URL: the map, the week selector, live mode, and the area factors when an area is clicked.
4. `pytest` passes: parsing, spatial join, label alignment, pipeline smoke test.
