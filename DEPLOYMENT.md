# DengueRadar: deployment handoff

## The final model
**Random Forest** in `models/random_forest_final.joblib`: 300 trees, at least 5 rows per leaf, balanced class weights
with the High class turned down to 0.8, seed 42, trained on June 2015 - December 2018.

On 2019: macro-F1 0.804 (persistence baseline 0.796), High recall 0.879 (0.875), 48 false High alarms (49).
**The lead over the baseline is small; do not present the model as much better than "same as recently".**

## What to change

| # | Item | Use this |
|---|---|---|
| 1 | Model file | `models/random_forest_final.joblib`. Not `random_forest.joblib` or any other file |
| 2 | Library version | `scikit-learn==1.9.1` (the saved model needs it) |
| 3 | Inputs | The 21 columns in `models/features.json`, in that order, made by `build_features(area_week, neighbours)` |
| 4 | Outputs | `predict`: 0 = Low, 1 = Medium, 2 = High. `predict_proba`: p_low, p_med, p_high. Use them as they are; no extra threshold |
| 5 | **Wording** | "Highest risk level expected in the **next two weeks**". Not "the risk in two weeks' time" |
| 6 | Levels | Low = 0 cases, Medium = 1-9, High = 10 or more (cases in active clusters in the area) |
| 7 | Baseline | Class of the higher of this week's and last week's cases (`baseline_class`) |
| 8 | Actual outcome | Class of the higher of cases in week t+1 and t+2. Known only once week t+2 has a snapshot; if t+1 is missing, use t+2 |
| 9 | Factors | Column `contribution`, with a ready sentence in `plain_text`. It is a tree-path breakdown, **not SHAP** |
| 10 | Disclaimer | "Model estimates, not NEA warnings." Credit NEA, SG Outbreak, MSS and URA |

## Try it

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-deploy.txt
python scripts/predict_week.py --week 2019-07-01        # expected: Low 28, Medium 10, High 17
```

In code:
```python
import json, joblib, sys
import pandas as pd
sys.path.insert(0, "src")
from dengueradar.features import build_features
from dengueradar.final_model import top_factors

area_week = pd.read_parquet("Data/processed/area_week.parquet")
neighbours = json.load(open("Data/processed/area_neighbours.json"))
features = json.load(open("models/features.json"))
model = joblib.load("models/random_forest_final.joblib")

rows = build_features(area_week, neighbours)
rows = rows[rows.week_start == "2019-07-01"]
p = model.predict_proba(rows[features])
factors = top_factors(model, rows, features)
```

## Files for the dashboard
| File | Columns / content |
|---|---|
| `Data/processed/predictions_validate.parquet` | 2019: area_id, week_start, model (`random_forest`, `gradient_boosting`, `baseline`), pred_class, p_low, p_med, p_high, actual_class. **Filter by `model`** |
| `Data/processed/area_factors_validate.parquet` | 2019: area_id, week_start, rank, feature, contribution, plain_text |
| `Data/processed/predictions.parquet`, `area_factors.parquet` | The single week last run with `predict_week.py` (also has `baseline_class`) |
| `Data/processed/areas.geojson` | Map shapes: area_id, area_name, region, area_km2 |
| `Data/processed/area_week.parquet` | History for charts: cases, rainfall and temperature per area per week, to November 2020 |
| `reports/metrics_validate.json` | Scores per model and class, confusion matrices, regions, feature importance |

There are **no 2020 test-period predictions yet**; they are created when the final test is run.

## Still to build: live predictions
`predict_week.py` works on any `area_week` table, but **the step that turns saved live files into that table is not written**.

- Dengue: place each cluster polygon's centre in a planning area (nearest area within 500 m if outside). Per area:
  `cases` = sum of `CASE_SIZE`, `active_clusters` = number of clusters, `largest_cluster_cases` = largest `CASE_SIZE`.
  An area with none = 0. A week with no saved snapshot = empty, not 0.
- Weather (the live files are raw): keep station-days with at least 144 rain or 720 temperature readings; scale rain by
  288 / readings; each area = 3 nearest stations with data, weighted by 1 / distance squared; Monday weeks with at least
  5 days; weekly rain scaled to 7 days; `rain_days` = days with 0.2 mm or more, scaled the same way.
- Add `area_id`, `week_start`, `area_km2`, then run `python scripts/predict_week.py --area-week <file>`.
- Run `python scripts/fetch_dengue_live.py` **every week** (the feed only shows the current week), and
  `python scripts/fetch_weather_api.py --start YYYY-MM-DD` for the weather.

Warnings to show with live results: snapshots have been saved only since late November 2026, so older case lags are
empty until about the week of 21 December 2026; training used address-level data while the live feed gives cluster
polygons; and there is no case history between November 2020 and November 2026, so live accuracy is unknown.
