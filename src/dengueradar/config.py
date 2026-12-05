"""Settings shared by feature engineering, training and live prediction."""
import pandas as pd

HORIZON_WEEKS = 2            # predict this many weeks ahead
MEDIUM_FROM = 1              # Low = 0 cases
HIGH_FROM = 10               # Medium = 1-9, High = 10 or more

TRAIN_END = pd.Timestamp("2018-12-31")
VALIDATE_END = pd.Timestamp("2019-12-31")
TEST_END = pd.Timestamp("2020-06-30")

CASE_LAGS = (1, 2, 4)
WEATHER_WINDOWS = ((1, 2), (3, 4), (5, 8))     # weeks before week t
WEATHER_COLUMNS = ("rain_mm", "rain_days", "temp_mean")

FEATURES = (
    ["cases"]
    + [f"cases_lag{k}" for k in CASE_LAGS]
    + ["cases_trend_2w", "active_clusters", "largest_cluster_cases",
       "neighbour_cases", "island_cases"]
    + [f"{c}_lag{a}_{b}" for c in WEATHER_COLUMNS for a, b in WEATHER_WINDOWS]
    + ["week_sin", "week_cos", "area_km2"]
)
