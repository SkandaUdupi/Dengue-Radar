# Modelling results

**Target** `risk_max_next2w`: the highest risk level of a planning area over the next two weeks. Low = 0 cases, Medium = 1-9, High = 10 or more.
**Data:** train June 2015 - December 2018, validate 2019. **Test (January - May 2020): not yet scored.**

## Models

| Model | Settings |
|---|---|
| Persistence baseline | Class of the highest cases in this week and last week |
| Random Forest | 300 trees, 5 rows per leaf, balanced class weights with High x 0.8, seed 42 |
| Gradient Boosting | HistGradientBoosting, learning rate 0.01, 100 rounds, 7 leaves, 300 rows per leaf, same class weights |

The High weight was lowered to reduce false alarms. The factor 0.8 and the target were chosen using 2019, so 2019 figures are somewhat optimistic.

## Results on 2019

| Model | CV macro-F1 (train) | Macro-F1 | Accuracy | High precision | High recall | Medium F1 | Missed High | False High | Right when risk changed |
|---|---|---|---|---|---|---|---|---|---|
| Persistence baseline | 0.681 | 0.796 | 0.843 | 0.906 | 0.875 | 0.594 | 67 | 49 | 0.0% |
| Random Forest (final) | 0.699 | 0.804 | 0.844 | 0.908 | 0.879 | 0.616 | 65 | 48 | 21.9% |
| Gradient Boosting | 0.712 | 0.809 | 0.846 | 0.906 | 0.875 | 0.632 | 67 | 49 | 25.5% |

### Persistence baseline: per class

| Class | Precision | Recall | F1 | Rows |
|---|---|---|---|---|
| Low | 0.893 | 0.918 | 0.905 | 1152 |
| Medium | 0.605 | 0.584 | 0.594 | 401 |
| High | 0.906 | 0.875 | 0.890 | 537 |

Confusion matrix (rows actual, columns predicted: Low, Medium, High): `[[1057, 89, 6], [124, 234, 43], [3, 64, 470]]`

### Random Forest (final): per class

| Class | Precision | Recall | F1 | Rows |
|---|---|---|---|---|
| Low | 0.905 | 0.903 | 0.904 | 1152 |
| Medium | 0.601 | 0.631 | 0.616 | 401 |
| High | 0.908 | 0.879 | 0.893 | 537 |

Confusion matrix (rows actual, columns predicted: Low, Medium, High): `[[1040, 105, 7], [107, 253, 41], [2, 63, 472]]`

### Gradient Boosting: per class

| Class | Precision | Recall | F1 | Rows |
|---|---|---|---|---|
| Low | 0.919 | 0.892 | 0.906 | 1152 |
| Medium | 0.596 | 0.673 | 0.632 | 401 |
| High | 0.906 | 0.875 | 0.890 | 537 |

Confusion matrix (rows actual, columns predicted: Low, Medium, High): `[[1028, 116, 8], [90, 270, 41], [0, 67, 470]]`

## Reading the results

- Both models are slightly ahead of the baseline overall. The difference in macro-F1 (about 0.01) is within the uncertainty of one validation year.
- False and missed High rows are about the same as the baseline's. The gain is mainly on Medium.
- The baseline can never be right when the risk level changes (329 rows). The models get about a quarter or a fifth of those.
- Gradient Boosting scored slightly higher than the Random Forest. The Random Forest stays the main model, as proposed, and because its predictions can be broken down by feature.

## Does weather add value?

Random Forest trained on 2017-2018 only (weather is missing before 2017), scored on 2019, mean of 5 seeds.

| Features | Macro-F1 | High recall | False High |
|---|---|---|---|
| all features | 0.809 | 0.917 | 70 |
| without weather | 0.802 | 0.924 | 72 |
| weather and season only | 0.286 | 0.019 | 62 |

Weather alone predicts very little. Adding it to the case features changes macro-F1 by less than 0.01.

## Macro-F1 by region

| Region | Baseline | Random Forest | Gradient Boosting |
|---|---|---|---|
| Central Region | 0.755 | 0.770 | 0.785 |
| East Region | 0.741 | 0.763 | 0.781 |
| North Region | 0.830 | 0.837 | 0.828 |
| North-East Region | 0.805 | 0.815 | 0.814 |
| West Region | 0.810 | 0.799 | 0.801 |

## Random Forest feature importance (top 10)

| Feature | Importance |
|---|---|
| `cases` | 0.165 |
| `largest_cluster_cases` | 0.153 |
| `active_clusters` | 0.095 |
| `cases_lag1` | 0.088 |
| `cases_lag2` | 0.073 |
| `area_km2` | 0.071 |
| `cases_lag4` | 0.061 |
| `cases_trend_2w` | 0.061 |
| `neighbour_cases` | 0.037 |
| `island_cases` | 0.028 |

## Limitations

- Case history ends in November 2020; the models have not been checked on recent years.
- The class mix shifts a lot between years (High is 9% of training rows and 26% of 2019).
- The counts are cases in active clusters, not all notified cases. These are model estimates, not NEA warnings.

## For deployment

| Item | Value |
|---|---|
| Model file | `models/random_forest_final.joblib` (needs scikit-learn 1.9.1) |
| Input columns | the 21 names in `models/features.json`, from `build_features(area_week, neighbours)` |
| Output | `predict` gives 0, 1 or 2; `predict_proba` gives p_low, p_med, p_high |
| Meaning | highest risk level expected over the next two weeks |
| Baseline for comparison | class of max(`cases`, `cases_lag1`) |
| Past predictions | `Data/processed/predictions_validate.parquet`: area_id, week_start, model, pred_class, p_low, p_med, p_high, actual_class |
| Factors | `Data/processed/area_factors_validate.parquet`: area_id, week_start, rank, feature, contribution, plain_text. `contribution` is a tree-path breakdown, not SHAP (the work plan names the column `shap_value`) |
| Scores | `reports/metrics_validate.json` |
| Live factors | `dengueradar.final_model.top_factors(model, table, features)` |

## How to rerun

```bash
python scripts/build_panel_v2.py      # Data/processed/panel_v2.parquet, with the target columns
python scripts/train_model.py         # cross-validation, 2019 scores, saves models/random_forest_final.joblib
```
The final test score (January - May 2020) has not been run, and no script for it is included yet. Run it once,
only when nothing else will change.
