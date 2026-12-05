import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dengueradar import config
from dengueradar.features import assign_split, build_features, build_labels, build_panel, risk_class

DATA = Path(__file__).resolve().parents[1] / "Data" / "processed"
CHANGING = ["cases", "active_clusters", "largest_cluster_cases", "rain_mm", "rain_days", "temp_mean"]


@pytest.fixture(scope="module")
def real():
    if not (DATA / "area_week.parquet").exists():
        pytest.skip("run the preprocessing notebooks first")
    area_week = pd.read_parquet(DATA / "area_week.parquet")
    return area_week, json.loads((DATA / "area_neighbours.json").read_text())


def tiny(weeks=12, missing_week=None):
    """Three areas in a row (A-B-C). Cases = 100 * area number + week number."""
    dates = pd.date_range("2018-01-01", periods=weeks, freq="W-MON")
    rows = []
    for a, area in enumerate("ABC"):
        for i, date in enumerate(dates):
            cases = np.nan if i == missing_week else 100.0 * a + i
            rows.append((area, date, 10.0 + a, cases, cases, cases, float(i), 1.0, 27.0))
    columns = ["area_id", "week_start", "area_km2"] + CHANGING
    return pd.DataFrame(rows, columns=columns), {"A": ["B"], "B": ["A", "C"], "C": ["B"]}


def row(table, area, week):
    date = pd.Timestamp("2018-01-01") + pd.to_timedelta(7 * (week), unit="D")
    return table[(table.area_id == area) & (table.week_start == date)].iloc[0]


def assert_same_up_to(a, b, cutoff):
    pd.testing.assert_frame_equal(a[a.week_start <= cutoff].reset_index(drop=True),
                                  b[b.week_start <= cutoff].reset_index(drop=True))


@pytest.mark.parametrize("cutoff", ["2016-06-27", "2018-03-05", "2019-07-01", "2020-03-02"])
def test_features_never_use_the_future(real, cutoff):
    area_week, neighbours = real
    cutoff = pd.Timestamp(cutoff)
    expected = build_features(area_week, neighbours)

    changed = area_week.copy()
    future = changed.week_start > cutoff
    changed[CHANGING] = changed[CHANGING].astype("float64")
    changed.loc[future, CHANGING] = 12345.0
    assert_same_up_to(expected, build_features(changed, neighbours), cutoff)

    truncated = area_week[area_week.week_start <= cutoff]
    assert_same_up_to(expected, build_features(truncated, neighbours), cutoff)


def test_features_do_not_use_weather_of_week_t(real):
    area_week, neighbours = real
    week = pd.Timestamp("2018-06-04")
    changed = area_week.copy()
    changed.loc[changed.week_start == week, list(config.WEATHER_COLUMNS)] = 999.0
    assert_same_up_to(build_features(area_week, neighbours), build_features(changed, neighbours), week)


def test_lags_are_by_calendar_and_gaps_stay_empty():
    table = build_features(*tiny(missing_week=5))
    assert row(table, "B", 8)["cases"] == 108
    assert row(table, "B", 8)["cases_lag1"] == 107
    assert row(table, "B", 8)["cases_lag4"] == 104
    assert row(table, "B", 8)["cases_trend_2w"] == 2
    assert np.isnan(row(table, "B", 6)["cases_lag1"])
    assert np.isnan(row(table, "B", 7)["cases_lag2"])
    assert np.isnan(row(table, "B", 5)["neighbour_cases"])
    assert np.isnan(row(table, "B", 5)["island_cases"])


def test_neighbour_and_island_totals():
    table = build_features(*tiny())
    assert row(table, "A", 3)["neighbour_cases"] == 103          # B only
    assert row(table, "B", 3)["neighbour_cases"] == 3 + 203      # A and C
    assert row(table, "C", 3)["island_cases"] == 3 + 103 + 203


def test_weather_windows():
    table = build_features(*tiny())                              # rain_mm = week number
    assert row(table, "A", 10)["rain_mm_lag1_2"] == 8.5          # weeks 9, 8
    assert row(table, "A", 10)["rain_mm_lag3_4"] == 6.5          # weeks 7, 6
    assert row(table, "A", 10)["rain_mm_lag5_8"] == 3.5          # weeks 5 to 2
    assert np.isnan(row(table, "A", 0)["rain_mm_lag1_2"])


def test_labels_are_two_calendar_weeks_ahead():
    area_week, _ = tiny(missing_week=5)
    labels = build_labels(area_week)
    assert row(labels, "C", 6)["cases_next2w"] == 208
    assert pd.isna(row(labels, "C", 3)["cases_next2w"])          # week 5 has no snapshot
    assert pd.isna(row(labels, "C", 11)["risk_next2w"])          # past the end


def test_risk_classes():
    assert risk_class([0, 1, 9, 10, 500]).tolist() == [0, 1, 1, 2, 2]
    assert pd.isna(risk_class([np.nan]).iloc[0])


def test_split_boundaries():
    weeks = pd.to_datetime(["2018-12-17", "2018-12-24", "2019-01-07", "2019-12-23",
                            "2020-01-06", "2020-06-29", "2020-07-06"])
    got = assign_split(weeks).fillna("none").tolist()
    assert got == ["train", "none", "validate", "none", "test", "test", "none"]


def test_panel_agrees_with_area_week(real):
    area_week, neighbours = real
    panel = build_panel(area_week, neighbours)
    assert not panel.duplicated(["area_id", "week_start"]).any()
    assert set(panel.split) == {"train", "validate", "test"}

    truth = area_week[["area_id", "week_start", "cases"]]
    for offset, column in [(0, "cases"), (2, "cases_next2w"), (-1, "cases_lag1"), (-4, "cases_lag4")]:
        shifted = truth.assign(week_start=truth.week_start - pd.to_timedelta(7 * (offset), unit="D"))
        merged = panel[["area_id", "week_start", column]].merge(
            shifted.rename(columns={"cases": "expected"}), on=["area_id", "week_start"], how="left")
        np.testing.assert_array_equal(merged[column].astype(float), merged["expected"].astype(float))

    label_week = panel.week_start + pd.to_timedelta(7 * (config.HORIZON_WEEKS), unit="D")
    assert label_week[panel.split == "train"].max() <= config.TRAIN_END
    assert label_week[panel.split == "validate"].max() <= config.VALIDATE_END
    assert panel.week_start[panel.split == "validate"].min() > label_week[panel.split == "train"].max()


def test_planned_models_accept_the_table(real):
    """Only checks that fitting works with empty values left in; it is not an evaluation."""
    ensemble = pytest.importorskip("sklearn.ensemble")
    from dengueradar.targets import build_panel_v2
    panel = build_panel_v2(*real)
    train = panel[panel.split == "train"]
    for model in [ensemble.RandomForestClassifier(n_estimators=5, random_state=0),
                  ensemble.HistGradientBoostingClassifier(max_iter=5, random_state=0)]:
        model.fit(train[config.FEATURES], train[config.TARGET])
        assert len(model.predict(panel[config.FEATURES])) == len(panel)
