"""Checks on the live pipeline: weekly snapshots, frozen predictions, verification and weather rules."""
import numpy as np
import pandas as pd

from dengueradar import live

NOW = pd.Timestamp("2026-12-20T00:00:00Z")


def _clusters(rows):
    return pd.DataFrame(rows, columns=["snapshot_date", "cluster_id", "cases", "area_id"])


def test_weekly_dengue_uses_latest_snapshot_and_zero_fills():
    clusters = _clusters([
        (pd.Timestamp("2026-11-30"), 1, 5, "A"),   # Monday, superseded by Thursday's snapshot
        (pd.Timestamp("2026-12-03"), 1, 7, "A"),
        (pd.Timestamp("2026-12-03"), 2, 12, "A"),
        (pd.Timestamp("2026-12-03"), 3, 2, "B"),
    ])
    out = live.weekly_dengue(clusters, ["A", "B", "C"]).set_index("area_id")
    assert (out["week_start"] == pd.Timestamp("2026-11-30")).all()
    assert out.loc["A", "cases"] == 19 and out.loc["A", "active_clusters"] == 2
    assert out.loc["A", "largest_cluster_cases"] == 12
    assert out.loc["C", "cases"] == 0  # no cluster in a week with a snapshot means 0, not missing


def _prediction(week, area="A", risk="Low", cases=0.0):
    week = pd.Timestamp(week)
    row = {c: None for c in live.PREDICTION_COLUMNS}
    row.update(week_start=week, target_week=week + pd.Timedelta(weeks=2), area_id=area,
               predicted_risk=risk, persistence_risk="Low", cases_now=cases, history_complete=True,
               actual_cases=np.nan)
    return pd.DataFrame([row])


def test_past_predictions_are_never_rewritten():
    log = pd.concat([_prediction("2026-11-23", risk="High"), _prediction("2026-11-30", risk="Low")],
                    ignore_index=True)
    late = _prediction("2026-11-23", risk="Low")
    assert live.merge_prediction_log(log, late).equals(log)


def test_same_week_is_replaced_until_verified():
    log = _prediction("2026-11-30", risk="Low")
    newer = _prediction("2026-11-30", risk="Medium")
    merged = live.merge_prediction_log(log, newer)
    assert len(merged) == 1 and merged["predicted_risk"].iloc[0] == "Medium"


def test_verification_uses_snapshot_two_weeks_later():
    log = pd.concat([_prediction("2026-11-23", "A", "High"), _prediction("2026-11-23", "B", "Low")],
                    ignore_index=True)
    area_week = pd.DataFrame({
        "area_id": ["A", "B", "A", "B"],
        "week_start": pd.to_datetime(["2026-11-23", "2026-11-23", "2026-12-07", "2026-12-07"]),
        "cases": [3.0, 0.0, 14.0, 4.0],
        "has_snapshot": True,
    })
    out = live.verify_predictions(log, area_week, NOW).set_index("area_id")
    assert out.loc["A", "actual_risk"] == "High" and out.loc["A", "actual_cases"] == 14
    assert out.loc["B", "actual_risk"] == "Medium"
    metrics = live.live_metrics(out.reset_index(), NOW)
    assert metrics["predictions_verified"] == 2
    assert metrics["all_verified"]["model"]["accuracy"] == 0.5


def test_unverifiable_without_snapshot():
    log = _prediction("2026-11-23")
    area_week = pd.DataFrame({"area_id": ["A"], "week_start": pd.to_datetime(["2026-12-07"]),
                              "cases": [np.nan], "has_snapshot": [False]})
    out = live.verify_predictions(log, area_week, NOW)
    assert out["actual_risk"].isna().all()


def _station(sid, lat, rain, rain_n=288, temp=(28.0, 32.0, 25.0), temp_n=1440):
    return {"date": pd.Timestamp("2026-12-01"), "station_id": sid, "lat": lat, "lon": 103.8,
            "rain_mm": rain, "rain_readings": rain_n, "rain_hours": 24,
            "temp_mean": temp[0], "temp_max": temp[1], "temp_min": temp[2], "temp_readings": temp_n,
            "temp_hours": 24}


def test_station_day_rules():
    raw = pd.DataFrame([
        _station("S1", 1.30, 10.0),
        _station("S2", 1.31, 5.0, rain_n=100),                       # too few readings
        _station("S3", 1.32, 300.0),                                 # isolated extreme
        _station("S4", 1.33, 20.0, temp=(28.0, 28.3, 27.9)),         # stuck sensor
        _station("S5", 1.34, 8.0, rain_n=144),                       # half a day: scaled to 16 mm
    ])
    out = live.clean_station_days(raw).set_index("station_id")
    assert out.loc["S1", "rain_mm"] == 10.0
    assert np.isnan(out.loc["S2", "rain_mm"])
    assert np.isnan(out.loc["S3", "rain_mm"])
    assert np.isnan(out.loc["S4", "temp_mean"]) and out.loc["S4", "rain_mm"] == 20.0
    assert out.loc["S5", "rain_mm"] == 16.0


def test_files_without_hours_columns_are_kept():
    old = _station("S1", 1.30, 10.0)
    old["rain_hours"] = old["temp_hours"] = np.nan   # saved before the hours columns existed
    new = _station("S2", 1.31, 6.0)
    new["rain_hours"] = 10                            # known and too few: rejected
    out = live.clean_station_days(pd.DataFrame([old, new])).set_index("station_id")
    assert out.loc["S1", "rain_mm"] == 10.0 and out.loc["S1", "temp_mean"] == 28.0
    assert np.isnan(out.loc["S2", "rain_mm"])


def test_short_gaps_filled_long_gaps_kept():
    dates = pd.date_range("2026-11-01", periods=12, freq="D")
    rain = [1.0, np.nan, np.nan, 4.0, 5.0, np.nan, np.nan, np.nan, np.nan, np.nan, 11.0, 12.0]
    daily = pd.DataFrame({"area_id": "A", "date": dates, "rain_mm": rain, "temp_mean": 28.0})
    out = live._fill_short_gaps(daily).set_index("date")["rain_mm"]
    assert out.iloc[1] == 2.0 and out.iloc[2] == 3.0   # 3-day span: filled
    assert out.iloc[5:10].isna().all()                  # 6-day span: left empty


def test_weekly_weather_needs_five_days():
    dates = pd.date_range("2026-11-30", periods=7, freq="D")
    daily = pd.DataFrame({"area_id": "A", "date": dates,
                          "rain_mm": [0.0, 1.0, 2.0, 0.1, np.nan, np.nan, np.nan],
                          "temp_mean": [28.0] * 5 + [np.nan] * 2})
    out = live.weekly_weather(daily).iloc[0]
    assert np.isnan(out["rain_mm"])          # only 4 rain days
    assert out["temp_mean"] == 28.0          # 5 temperature days
