# DengueRadar: modelling data

## Files
| File | Content |
|---|---|
| `Data/processed/panel_v2.parquet` | 12,650 rows: `area_id`, `week_start`, 21 features, `cases_next2w`, `risk_next2w`, `split`, plus the training target `risk_max_next2w` (with `cases_max_next2w`) and the baseline input `cases_max_2w`. Built by `scripts/build_panel_v2.py` |
| `Data/processed/feature_list.json` | The 21 feature names |
| `src/dengueradar/features.py`, `config.py` | Feature code, shared by training and live prediction |
| `src/dengueradar/targets.py` | The training target |
| `tests/test_features.py`, `tests/test_targets.py` | 21 tests (`pytest`) |
| `06_feature_engineering.ipynb` | Builds and checks the features (it writes `panel.parquet`, without the training target) |

The module and tests run without Snowflake.

## Load it
```python
import json
import pandas as pd

panel = pd.read_parquet("Data/processed/panel_v2.parquet")
features = json.load(open("Data/processed/feature_list.json"))
train, validate, test = (panel[panel.split == s] for s in ["train", "validate", "test"])
X_train, y_train = train[features], train.risk_max_next2w
```
**Select columns with `feature_list.json`.** `cases_next2w` and `cases_max_next2w` are the answer in numbers; using
them as features would leak the label.

## Definitions
One row is one planning area in week **t** (Monday start).
Training target `risk_max_next2w`: 0 = Low (no cases), 1 = Medium (1-9), 2 = High (10 or more), from the higher of
the cases in weeks t+1 and t+2 (week t+2 alone if t+1 has no snapshot). The earlier label `risk_next2w` (week t+2
only) is kept for comparison.

| Feature | Meaning |
|---|---|
| `cases` | Cases in active clusters in the area, week t |
| `cases_lag1`, `_lag2`, `_lag4` | The same, 1, 2 and 4 weeks earlier |
| `cases_trend_2w` | `cases` minus `cases_lag2` |
| `active_clusters`, `largest_cluster_cases` | Week t |
| `neighbour_cases` | Total cases in bordering areas, week t |
| `island_cases` | Total cases in Singapore, week t |
| `rain_mm_lag1_2`, `_lag3_4`, `_lag5_8` | Mean weekly rainfall 1-2, 3-4, 5-8 weeks earlier |
| `rain_days_lag...` | Mean rainy days per week, same windows |
| `temp_mean_lag...` | Mean temperature, same windows |
| `week_sin`, `week_cos` | Time of year |
| `area_km2` | Area size |

A weather window needs at least half of its weeks. `temp_max` and `temp_min` are not used.

## Splits
| Split | Rows | Weeks | Dates (week t) | Low | Medium | High |
|---|---|---|---|---|---|---|
| train | 9,460 | 172 | 2015-06-29 to 2018-12-17 | 79.3% | 12.6% | 8.1% |
| validate | 2,090 | 38 | 2019-01-07 to 2019-12-16 | 59.9% | 16.4% | 23.7% |
| test | 1,100 | 20 | 2020-01-06 to 2020-05-18 | 50.5% | 19.5% | 29.9% |

Rows are kept only if there is a snapshot in both week t and week t+2. Weeks whose label would fall in the next
split are dropped. The test set ends in May because snapshots are sparse from June 2020.

## Before modelling
- **Most High training rows have no weather:** 634 of 765. Only 5,390 of 9,460 training rows have it.
  To judge whether weather helps, compare feature sets on the same 2017-onwards rows, which leaves 131 High rows.
- **Weather is barely related to the label** on its own (rank correlation about 0.03 or less). Case features reach 0.66.
- **Empty values are left in.** Random Forest (scikit-learn 1.4+) and `HistGradientBoostingClassifier` accept them.
  `GradientBoostingClassifier` does not.
- **Cross-validate by week, not by row**, so one week is never in both the training and validation fold.
  Leave a 2-week gap between folds.
- **Classes are imbalanced and shift over time.** Consider class weights and judge by High recall and macro-F1.
- **Build the persistence baseline first:** predict next risk = the class of `cases` now.
- No scaling or encoding is needed for tree models.

## Live prediction
Call `build_features(live_area_week, neighbours)` and use the latest week.
- The live table needs the same columns and definitions as `area_week`.
- `cases_lag4` needs snapshots from 4 weeks back and the longest weather window needs 8 weeks.
  Dengue snapshots have only been saved since late November 2026, so run `scripts/fetch_dengue_live.py` weekly.
- The live feed gives cluster polygons, while training used address-level history, so values may not be fully comparable.

## Known limits
- Two cleaning rules look slightly beyond week t: the dead-gauge rule judges a whole month, and location repair uses
  an address's usual position over all years. Neither uses future case counts.
- Linux hosting is case-sensitive: the folder is `Data/processed`, while the work plan writes `data/processed`.
