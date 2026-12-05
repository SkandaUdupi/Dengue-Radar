# DengueRadar: start here

The data is cleaned, combined and turned into features. **Next: modelling, live data integration and the dashboard.**
You do not need Snowflake or the large raw files for any of those.

## 1. Setup
Tested with Python 3.13 on macOS. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                             # 13 tests should pass
```

## 2. What is in this folder
| Path | Content |
|---|---|
| `Data/processed/panel.parquet` | **The modelling table** |
| `Data/processed/feature_list.json` | The 21 feature columns |
| `Data/processed/` (rest) | Cleaned dengue and weather data, area boundaries, neighbours |
| `Data/external/` | Small source files; `live/` holds saved live snapshots and 56 days of weather |
| `src/dengueradar/` | Feature code, shared by training and live prediction |
| `tests/` | Checks on features, labels and splits |
| `scripts/` | Download history; fetch live weather and dengue clusters |
| `01` - `06` notebooks | The preprocessing and feature pipeline |
| `reports/preprocessing_report.md` | Cleaning rules and data dictionary |
| `reports/feature_engineering.md` | Feature definitions and splits |
| `DengueRadar_Work_Plan.md`, `Project Proposal.pdf` | Original plan |

## 3. What has been done
1. **Collected** rainfall (2017-2024), air temperature (2017-2020), the dengue cluster archive, planning area
   boundaries and MOH weekly counts, and loaded them into Snowflake.
2. **Cleaned dengue data:** removed duplicates, dropped the folder with wrong coordinates (2013 - April 2015), moved
   104 badly located rows, and assigned every location to a planning area.
3. **Cleaned weather data:** made daily station values, removed faulty gauges and sensors, and gave each area the
   weighted value of its 3 nearest stations.
4. **Combined** everything into one row per area per week (`area_week.parquet`).
5. **Analysed** the data (notebook 05). Archive totals correlate 0.877 with MOH weekly counts.
6. **Built features and labels** (notebook 06): 21 features, risk two weeks ahead, split by time.

Large case counts were kept: they are real outbreaks and are what the model must predict.

## 4. The modelling table
Label `risk_next2w`: 0 = Low (no cases), 1 = Medium (1-9), 2 = High (10 or more), two weeks later.

| Split | Rows | Period | Low | Medium | High |
|---|---|---|---|---|---|
| train | 9,460 | Jun 2015 - Dec 2018 | 79.3% | 12.6% | 8.1% |
| validate | 2,090 | 2019 | 59.9% | 16.4% | 23.7% |
| test | 1,100 | Jan - May 2020 | 50.5% | 19.5% | 29.9% |

### The baseline to beat
"Risk in two weeks = the area's level now", measured on the **validation** year:

| Macro-F1 | High recall | Accuracy | Low F1 | Medium F1 | High F1 |
|---|---|---|---|---|---|
| **0.744** | **0.855** | 0.819 | 0.894 | 0.470 | 0.869 |

This is strong. **Medium is where a model has the most room to improve.** The test split has not been scored.

## 5. Know these before modelling
- Pick columns with `feature_list.json`. Using `cases_next2w` as a feature leaks the answer.
- **Weather is missing for 2015-2016**, which covers 634 of the 765 High training rows.
- Weather on its own barely relates to the label (rank correlation about 0.03). Cases reach 0.66.
- To test whether weather helps, compare feature sets on rows from 2017 onwards only (131 High training rows).
- The class mix changes a lot between train, validate and test.
- 10 areas never had a cluster. They are easy "Low" rows and raise accuracy, so do not judge by accuracy.

## 6. Modelling: what to try
No deep learning, as the proposal says.

| Order | Model | Why | Note |
|---|---|---|---|
| 1 | Persistence baseline | The bar to beat | Above |
| 2 | Logistic regression | Simple, explainable reference | Needs imputing and scaling, fitted on train only |
| 3 | **Random Forest** | The proposal's main model | `class_weight="balanced"`; accepts empty values |
| 4 | **HistGradientBoostingClassifier** | The proposal's comparison | Accepts empty values |
| 5 | Extra Trees | Cheap variation on Random Forest | Accepts empty values |
| 6 | HistGradientBoostingRegressor, `loss="poisson"` | Predict the case count, then bin it into Low/Medium/High | Target is `cases_next2w` |
| 7 | XGBoost, LightGBM or CatBoost (optional) | Often a little stronger | Not installed or tested; macOS may need `brew install libomp` |
| 8 | Two-stage model (optional) | First "any cases?", then "10 or more?" | Suits the many zeros |

Do not use the classic `GradientBoostingClassifier`: it rejects empty values.

### How to evaluate
1. Tune on **train** with cross-validation split **by week**, with a 2-week gap.
2. Compare models and choose thresholds on **validate**.
3. Score **test** once, for the final model only.
4. Report precision, recall and F1 per class, macro-F1 and a confusion matrix. Lead with High recall and macro-F1,
   always next to the baseline. High recall alone is easy to inflate by predicting High everywhere.

### Experiments worth running
- Cases only, weather only, and both (on 2017+ rows)
- With and without the redundant `active_clusters` and `largest_cluster_cases`
- Class weights, and a lower probability threshold for High
- Rows where the risk level **changes** in two weeks: the baseline gets all of these wrong
- Results by region and by month, and which High cases were missed
- SHAP values for the top 3 factors per area (`pip install shap`)

### Starter code
```python
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import TimeSeriesSplit

panel = pd.read_parquet("Data/processed/panel.parquet")
features = json.load(open("Data/processed/feature_list.json"))
train = panel[panel.split == "train"]
validate = panel[panel.split == "validate"]

def new_model():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                  class_weight="balanced", random_state=42, n_jobs=-1)

# Cross-validation by week, with a 2-week gap
weeks = np.sort(train.week_start.unique())
for fit_weeks, check_weeks in TimeSeriesSplit(n_splits=4, gap=2).split(weeks):
    fit = train[train.week_start.isin(weeks[fit_weeks])]
    check = train[train.week_start.isin(weeks[check_weeks])]
    predicted = new_model().fit(fit[features], fit.risk_next2w).predict(check[features])
    print("fold macro-F1:", round(f1_score(check.risk_next2w, predicted, average="macro"), 3))

# Baseline and model on the validation year
baseline = np.select([validate.cases >= 10, validate.cases >= 1], [2, 1], 0)
model = new_model().fit(train[features], train.risk_next2w)
for name, predicted in [("baseline", baseline), ("random forest", model.predict(validate[features]))]:
    print(name)
    print(classification_report(validate.risk_next2w, predicted, target_names=["Low", "Medium", "High"], digits=3))
```
The early folds contain far more High rows than the later ones, so expect the fold scores to vary.

**What it should print on validate** (untuned, so a starting point rather than a result):

| | Macro-F1 | High recall | Medium F1 |
|---|---|---|---|
| Baseline | 0.744 | 0.855 | 0.470 |
| Starter Random Forest | 0.758 | 0.891 | 0.516 |

Save models to `models/*.joblib` with their feature list.

## 7. Live data integration, so the model keeps updating
Two different things need to happen:
- **Predictions update every week** from new live data.
- **The model is retrained now and then**, once new weeks have known outcomes.

### Already available
| Piece | Command or function |
|---|---|
| Save current NEA dengue clusters | `python scripts/fetch_dengue_live.py` |
| Save daily rainfall and temperature | `python scripts/fetch_weather_api.py --start YYYY-MM-DD` |
| Compute features | `build_features(area_week, neighbours)` |

**Start saving the clusters every week now**, even before the rest is built. The feed only shows the current week.

### To build
```
fetch -> live area_week -> features -> predict -> save -> dashboard
                 |                                  |
          append to history <- compare with the actual result 2 weeks later
                 |
        retrain -> keep the new model only if it is better
```

**Step 1: `src/dengueradar/live.py`, to make a live `area_week`** with the same columns as the historical one.
- Dengue: place each cluster polygon's centre in a planning area (`areas.geojson`; nearest area within 500 m if
  outside). Per area: `cases` = sum of `CASE_SIZE`, `active_clusters` = number of clusters,
  `largest_cluster_cases` = largest `CASE_SIZE`. An area with none = 0. A week with no saved snapshot = empty, not 0.
- Weather: apply the same rules as notebook 03. The live files are **raw**: rain totals are not scaled and faulty
  gauges are not removed. Keep station-days with at least 144 rain or 720 temperature readings, scale rain by
  288 / readings, then use the 3 nearest stations per area and aggregate to Monday weeks (at least 5 days).
  The live files do not record which hours the readings cover, so add that if you want the 20-hour rule too.
- Add `area_id`, `week_start` (Monday) and `area_km2`.
- Fetch weather from at least **10 weeks** back: the features reach 8 weeks before the current week.
  Days already saved are skipped.

**Step 2: `src/dengueradar/predict.py`.** Append the live weeks to the historical `area_week`, call
`build_features`, take the latest week, and write the class and probabilities for all 55 areas to
`predictions.parquet` with the week and model version.

**Step 3: schedule it weekly**, for example with GitHub Actions or cron. Store the saved snapshots somewhere
permanent; a GitHub Actions runner is wiped after each run. A Snowflake trial account cannot call outside websites,
so fetch outside Snowflake and upload the results.

**Step 4: monitor.** Two weeks after each prediction, the new snapshot gives the true class. Record it and track
High recall and macro-F1 over recent weeks, next to the persistence baseline.

**Step 5: retrain** monthly, once a few months of live weeks have known outcomes.
- Add the live weeks to the training data, always splitting by time.
- Compare the new model with the current one and the baseline on the most recent labelled weeks.
- Replace the model only if it is better. Keep old versions so you can go back.

**Change the split dates before retraining:** `assign_split` (dates in `config.py`) only covers weeks up to June
2020, so `build_panel` currently drops every live week.

### Expect these problems
- **There is no history between November 2020 and November 2026.** The model learned from 2015-2020.
- **Live and training data are measured differently:** live gives cluster polygons, training used block addresses.
  Compare their distributions before trusting live scores.
- **The first weeks have gaps:** `cases_lag4` stays empty until four weeks of snapshots exist. Snapshots have been
  saved only since late November 2026.
- The weather API is rate limited and temperature is slow to fetch. A free data.gov.sg key set as
  `DATAGOV_API_KEY` raises the limit.

## 8. Dashboard and deployment
- Map of planning areas coloured by predicted risk, with a cluster overlay
- Area panel: recent cases and weather, probabilities, top 3 factors
- Model page: scores against the baseline and the confusion matrix
- State clearly that these are model estimates, **not NEA warnings**, and credit NEA, SG Outbreak, MSS and URA
- On Linux hosting, paths are case-sensitive: the folder is `Data/processed`

## 9. Suggested order
1. Start the weekly snapshot saving.
2. Baseline, Random Forest and HistGradientBoosting on validate.
3. Live `area_week` and prediction (can be built alongside step 2 with a placeholder model).
4. Tuning, experiments, explanations, then one test-set score.
5. Dashboard, scheduling, monitoring and retraining.

## 10. Rebuilding the data (only if needed)
Needs your own Snowflake account and about 14 GB of downloads.

1. Run `DATABASE.sql` in Snowflake.
2. Add a connection in `~/.snowflake/config.toml` and put its name where the notebooks say `your_connection_name`.
3. Download:
   ```bash
   python scripts/download_history.py core
   python scripts/download_history.py rainfall --years 2017 2018 2019 2020
   python scripts/download_history.py temperature --years 2017 2018 2019 2020
   ```
4. Run notebooks 01 to 06 in order. 05 and the first three parts of 06 run without Snowflake.

## 11. Where this differs from the work plan
| Work plan | What was built |
|---|---|
| Train 2014-2018 | Train from June 2015 (earlier files are flagged as wrongly located) |
| Test January - June 2020 | Labels run to May 2020 (later snapshots are sparse) |
| MSS daily weather for 2013-2020 | data.gov.sg station readings, 2017 onwards |
| DuckDB | Snowflake |
