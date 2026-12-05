# DengueRadar

A weekly dengue risk forecast for Singapore's 55 URA planning areas. For each area it gives the **highest risk level
expected over the next two weeks**:

| Level | Cases in active dengue clusters in the area |
|---|---|
| Low | 0 |
| Medium | 1-9 |
| High | 10 or more |

> These are model estimates, **not NEA warnings**.

## Results

Random Forest (300 trees) on 21 features: recent cases, cluster size, neighbouring and island-wide cases, rainfall
and temperature 1-8 weeks earlier, time of year and area size. Trained on June 2015 - December 2018 and validated
on 2019.

| 2019 | Macro-F1 | High recall | Medium F1 | False High alarms |
|---|---|---|---|---|
| Persistence baseline ("same as the last two weeks") | 0.796 | 0.875 | 0.594 | 49 |
| **Random Forest** | **0.804** | **0.879** | **0.616** | **48** |

The lead over the baseline is small. Its main gain is on Medium, and on weeks where the risk level changes, which
the baseline can never get right. Weather adds less than 0.01 macro-F1. The test period (January - May 2020) has not
been scored yet. Details: [`reports/modelling_results.md`](reports/modelling_results.md).

## Repository layout

| Path | Content |
|---|---|
| `models/random_forest_final.joblib`, `models/features.json` | The deployed model and its 21 input columns, in order |
| `src/dengueradar/` | `features.py` features, `targets.py` training target, `final_model.py` model settings and factor breakdown, `config.py` settings |
| `scripts/predict_week.py` | Predicts every area for one week |
| `scripts/build_panel_v2.py`, `scripts/train_model.py` | Build the modelling table, then train and save the model |
| `scripts/fetch_dengue_live.py`, `scripts/fetch_weather_api.py` | Save the live NEA clusters and data.gov.sg weather |
| `scripts/download_history.py` | Download the historical source data (only needed to rebuild the data) |
| `01`-`06` notebooks | The preprocessing pipeline (Snowflake) and the data analysis |
| `Data/processed/` | Cleaned data, the area x week table, the modelling table, map shapes and 2019 predictions for the dashboard |
| `Data/external/` | Source files; `live/` holds the saved live snapshots |
| `tests/` | Checks on features, labels, splits, the training target and the factor breakdown |
| `reports/` | Preprocessing, feature and modelling reports, 2019 metrics |
| [`DEPLOYMENT.md`](DEPLOYMENT.md) | How to use the model in the app, and the live pipeline still to build |

## Setup

Python 3.13. The saved model needs **scikit-learn 1.9.1**.

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-deploy.txt    # running the model
pip install -r requirements.txt           # everything, including the notebooks and Snowflake
pytest                                    # 21 tests
```

## Usage

Predict all 55 areas for one week. This writes `Data/processed/predictions.parquet` and `area_factors.parquet`:
```bash
python scripts/predict_week.py --week 2019-07-01      # expected: Low 28, Medium 10, High 17
```

Retrain from `Data/processed/area_week.parquet`:
```bash
python scripts/build_panel_v2.py
python scripts/train_model.py
```

Save live data. Run the cluster fetch **every week**, because the feed only shows the current week:
```bash
python scripts/fetch_dengue_live.py
python scripts/fetch_weather_api.py --start YYYY-MM-DD
```
The step that turns the saved live files into an area x week table is not built yet. See `DEPLOYMENT.md`.

## Rebuilding the data (only if needed)

Needs a Snowflake account and about 14 GB of downloads. The large downloads are excluded from git.

1. Run `DATABASE.sql` in Snowflake.
2. Add a connection in `~/.snowflake/config.toml` and put its name where the notebooks say `your_connection_name`.
3. Download:
   ```bash
   python scripts/download_history.py core
   python scripts/download_history.py rainfall --years 2017 2018 2019 2020
   python scripts/download_history.py temperature --years 2017 2018 2019 2020
   ```
4. Run notebooks `01` to `06` in order (`05` and most of `06` run without Snowflake), then the two retraining commands above.

Cleaning rules and the data dictionary: [`reports/preprocessing_report.md`](reports/preprocessing_report.md).
Features and splits: [`reports/feature_engineering.md`](reports/feature_engineering.md).

## Limitations

- Case history ends in November 2020. Live snapshots have been saved only since late November 2026, so the model
  has not been checked on recent years.
- Training used address-level cluster data. The live feed gives cluster polygons, so values may not be fully
  comparable.
- Weather is missing for 2015-2016.
- The counts are cases inside NEA clusters, not all notified cases.

## Data sources

National Environment Agency (dengue clusters), SG Outbreak (outbreak.sgcharts.com cluster archive), Meteorological
Service Singapore via data.gov.sg (rainfall and temperature), Urban Redevelopment Authority (planning areas) and the
Ministry of Health (weekly infectious disease bulletin).
