"""Settings shared by the notebooks, feature engineering, training and live prediction."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data"
EXTERNAL = DATA / "external"
PROCESSED = DATA / "processed"

# Snowflake: the connection name from ~/.snowflake/config.toml
SNOWFLAKE_CONNECTION = os.environ.get("SNOWFLAKE_CONNECTION", "your_connection_name")
SNOWFLAKE_WAREHOUSE = "DENGUE_WH"
SNOWFLAKE_DATABASE = "DENGUE"

# Area weather is built for these dates (the years with both rainfall and temperature)
WEATHER_START = pd.Timestamp("2017-01-01")
WEATHER_END = pd.Timestamp("2020-12-31")

HORIZON_WEEKS = 2            # predict this many weeks ahead
MEDIUM_FROM = 1              # Low = 0 cases
HIGH_FROM = 10               # Medium = 1-9, High = 10 or more
RISK_LABELS = ("Low", "Medium", "High")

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

# ---- Target (see src/dengueradar/targets.py). T1 was chosen on 2026-12-05: the highest cases in
# weeks t+1 and t+2. risk_next2w (week t+2 only) stays in the tables for comparison.
TARGET = "risk_max_next2w"
TARGET_CASES = "cases_max_next2w"      # the same target as a count
TARGET_BASE_CASES = "cases_max_2w"     # the same quantity at week t: used by the persistence baseline
NEW_CASES_MEDIUM_FROM = 1    # T2: any new cases in weeks t+1..t+2
NEW_CASES_HIGH_FROM = 10     # T2: 10 or more new cases in weeks t+1..t+2

# ---- Growth and transmission features, tried but not adopted (their code is not in this repository).
GROWTH_GROUPS = {
    "new_cases": ["new_cases_1w", "new_cases_2w"],
    "growth": ["cases_growth_1w"],
    "recency": ["weeks_since_last_case"],
    "new_clusters": ["new_clusters"],
    "neighbours": ["neighbour_trend_2w", "neighbour_new_cases"],
    "history": ["area_history"],
}
EXTRA_FEATURE_GROUPS = ()      # names from GROWTH_GROUPS to use; empty = the current 21 features
RECENCY_CAP_WEEKS = 52
HISTORY_WEEKS = 52
