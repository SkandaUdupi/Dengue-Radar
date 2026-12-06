"""Live pipeline: saved NEA snapshots and weather -> area x week table -> predictions -> verification.

Uses the same rules as notebooks 02-04, written in pandas so no Snowflake is needed:

* Dengue (notebook 02, source ``nea_live``): each cluster is placed at its polygon centre and
  counted in one planning area (the one containing it, else the nearest within 500 m).
  One snapshot per week: the latest one taken in that week (notebook 04).
* Weather (notebook 03): station-days need half their readings and 20 distinct hours; faulty
  gauges and stuck sensors are removed; each area takes the inverse-distance-squared mean of
  its 3 nearest stations; gaps of up to 3 days are filled in a straight line.
* Weekly weather (notebook 04): needs 5 days; rain is scaled to 7 days.

Predictions are logged once per area and week and never changed after that week has passed.
They are checked against the real snapshot HORIZON_WEEKS later.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.affinity import scale
from shapely.geometry import Point, shape
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from . import config
from .features import build_features, risk_class

RISK_LABELS = ["Low", "Medium", "High"]
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320 * math.cos(math.radians(1.35))
AREA_TOLERANCE_KM = 0.5
RAIN_READINGS_PER_DAY = 288


def _week_start(dates: pd.Series) -> pd.Series:
    dates = pd.to_datetime(dates).dt.normalize()
    return dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")


def _km(lat1, lon1, lat2, lon2):
    """Distance in km; flat-earth approximation, fine inside Singapore."""
    return np.hypot((lat1 - lat2) * KM_PER_DEG_LAT, (lon1 - lon2) * KM_PER_DEG_LON)


# --------------------------------------------------------------------------- areas
def load_areas(areas_geojson: Path) -> list[dict]:
    geo = json.loads(Path(areas_geojson).read_text(encoding="utf-8"))
    areas = []
    for feat in geo["features"]:
        props = feat["properties"]
        geom = shape(feat["geometry"])
        centre = geom.centroid
        areas.append({"area_id": props["area_id"], "area_name": props.get("area_name", props["area_id"]),
                      "area_km2": float(props["area_km2"]), "geometry": geom, "geometry_km": _to_km(geom),
                      "lat": centre.y, "lon": centre.x})
    return areas


def _to_km(geom):
    """Lon/lat to a flat km grid; distances are then in km (fine inside Singapore)."""
    return scale(geom, xfact=KM_PER_DEG_LON, yfact=KM_PER_DEG_LAT, origin=(0, 0))


def assign_area(lat: float, lon: float, areas: list[dict]) -> str | None:
    """The area containing the point, else the nearest one within 500 m (boundaries exclude sea)."""
    point = Point(lon, lat)
    for area in areas:
        if area["geometry"].covers(point):
            return area["area_id"]
    point_km = _to_km(point)
    best, best_km = None, AREA_TOLERANCE_KM
    for area in areas:
        km = area["geometry_km"].distance(point_km)
        if km <= best_km:
            best, best_km = area["area_id"], km
    return best


# --------------------------------------------------------------------------- dengue
SNAPSHOT_NAME = re.compile(r"dengue_clusters_(\d{8})\.geojson$")


def read_cluster_snapshots(live_dir: Path, areas: list[dict]) -> pd.DataFrame:
    """One row per cluster per saved snapshot: snapshot_date, cluster_id, cases, area_id."""
    rows = []
    for path in sorted(Path(live_dir).glob("dengue_clusters_*.geojson")):
        if not SNAPSHOT_NAME.search(path.name):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        feats = data.get("features", [])
        if not feats:
            continue
        snapshot_date = pd.Timestamp(max(f["properties"]["FMEL_UPD_D"] for f in feats)[:8])
        for f in feats:
            centre = shape(f["geometry"]).centroid
            rows.append({"snapshot_date": snapshot_date,
                         "cluster_id": f["properties"].get("OBJECTID"),
                         "locality": f["properties"].get("LOCALITY"),
                         "cases": int(f["properties"]["CASE_SIZE"]),
                         "lat": centre.y, "lon": centre.x,
                         "area_id": assign_area(centre.y, centre.x, areas)})
    return pd.DataFrame(rows, columns=["snapshot_date", "cluster_id", "locality", "cases",
                                       "lat", "lon", "area_id"])


def weekly_dengue(clusters: pd.DataFrame, area_ids: list[str]) -> pd.DataFrame:
    """Cases, active clusters and largest cluster per area, from the latest snapshot of each week.

    Every area gets a row in a week that has a snapshot (no cluster = 0 cases).
    """
    cols = ["area_id", "week_start", "snapshot_date", "cases", "active_clusters", "largest_cluster_cases"]
    if clusters.empty:
        return pd.DataFrame(columns=cols)
    clusters = clusters.assign(week_start=_week_start(clusters["snapshot_date"]))
    latest = clusters.groupby("week_start")["snapshot_date"].transform("max")
    clusters = clusters[clusters["snapshot_date"] == latest]
    per_area = (clusters.dropna(subset=["area_id"])
                .groupby(["week_start", "area_id"])
                .agg(cases=("cases", "sum"), active_clusters=("cluster_id", "nunique"),
                     largest_cluster_cases=("cases", "max")))
    weeks = clusters.groupby("week_start")["snapshot_date"].max()
    grid = pd.MultiIndex.from_product([weeks.index, sorted(area_ids)], names=["week_start", "area_id"])
    out = per_area.reindex(grid, fill_value=0).reset_index()
    out["snapshot_date"] = out["week_start"].map(weeks)
    return out[cols]


# --------------------------------------------------------------------------- weather
def read_station_days(live_dir: Path) -> pd.DataFrame:
    """Saved daily station files (finished days only)."""
    files = [p for p in sorted(Path(live_dir).glob("weather_*.csv")) if "_partial" not in p.name]
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates(["date", "station_id"], keep="last")


def clean_station_days(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply notebook 03's validity and outlier rules. Returns date, station_id, lat, lon, rain_mm, temp_mean."""
    df = raw.copy()
    rain_ok = df["rain_readings"].fillna(0) >= RAIN_READINGS_PER_DAY / 2
    temp_ok = df["temp_readings"].fillna(0) >= 720
    # Files saved before the hours columns existed have no hours: apply the rule only where known.
    if "rain_hours" in df:
        rain_ok &= df["rain_hours"].isna() | (df["rain_hours"] >= 20)
    if "temp_hours" in df:
        temp_ok &= df["temp_hours"].isna() | (df["temp_hours"] >= 20)
    # Scale rain to a full day of readings, as notebook 03 does.
    df["rain_mm"] = (df["rain_mm"] * RAIN_READINGS_PER_DAY / df["rain_readings"]).where(rain_ok)
    for c in ["temp_mean", "temp_max", "temp_min"]:
        df[c] = df[c].where(temp_ok)

    # Stuck temperature sensor.
    stuck = (df["temp_max"] - df["temp_min"]) < 1
    df.loc[stuck, "temp_mean"] = np.nan

    # Isolated extreme rain: >100 mm and >3x the wettest of the 5 nearest stations (floor 40), or >512.
    bad = pd.Series(False, index=df.index)
    for date, day in df[df["rain_mm"].notna()].groupby("date"):
        for idx, row in day[day["rain_mm"] > 100].iterrows():
            others = day.drop(index=idx)
            dist = _km(row["lat"], row["lon"], others["lat"].to_numpy(), others["lon"].to_numpy())
            nearest = others.iloc[np.argsort(dist, kind="stable")[:5]]["rain_mm"]
            ceiling = max(nearest.max() if len(nearest) else 0.0, 40.0)
            if row["rain_mm"] > 3 * ceiling or row["rain_mm"] > 512:
                bad[idx] = True

    # Dead gauge: a station-month (20+ days) under 20% of the island's median daily rain.
    rain = df[df["rain_mm"].notna()].assign(month=lambda d: d["date"].dt.to_period("M"))
    monthly = rain.groupby(["station_id", "month"])["rain_mm"].agg(per_day="mean", days="count")
    monthly = monthly[monthly["days"] >= 20].reset_index()
    if not monthly.empty:
        typical = monthly.groupby("month")["per_day"].median().rename("typical")
        monthly = monthly.join(typical, on="month")
        dead = monthly[(monthly["per_day"] < 0.2 * monthly["typical"])
                       & (monthly["typical"] * monthly["days"] > 60)]
        dead_keys = set(zip(dead["station_id"], dead["month"]))
        month = df["date"].dt.to_period("M")
        bad |= pd.Series([(s, m) in dead_keys for s, m in zip(df["station_id"], month)], index=df.index)

    df.loc[bad, "rain_mm"] = np.nan
    return df[["date", "station_id", "lat", "lon", "rain_mm", "temp_mean"]]


def area_weather_daily(stations: pd.DataFrame, areas: list[dict]) -> pd.DataFrame:
    """Each area's daily rain and temperature from its 3 nearest reporting stations (1/d^2 weights)."""
    out = []
    for column in ["rain_mm", "temp_mean"]:
        valid = stations.dropna(subset=[column])
        for date, day in valid.groupby("date"):
            lat, lon, vals = day["lat"].to_numpy(), day["lon"].to_numpy(), day[column].to_numpy()
            for area in areas:
                km = np.maximum(_km(area["lat"], area["lon"], lat, lon), 0.1)
                weight = 1 / km ** 2
                top = np.argsort(-weight, kind="stable")[:3]
                out.append((area["area_id"], date, column,
                            float(np.sum(vals[top] * weight[top]) / np.sum(weight[top]))))
    if not out:
        return pd.DataFrame(columns=["area_id", "date", "rain_mm", "temp_mean"])
    long = pd.DataFrame(out, columns=["area_id", "date", "column", "value"])
    wide = long.pivot_table(index=["area_id", "date"], columns="column", values="value").reset_index()
    for column in ["rain_mm", "temp_mean"]:
        if column not in wide:
            wide[column] = np.nan
    return _fill_short_gaps(wide[["area_id", "date", "rain_mm", "temp_mean"]])


def _fill_short_gaps(daily: pd.DataFrame, max_span_days: int = 4) -> pd.DataFrame:
    """Linear fill where the known values on either side are at most 4 days apart."""
    pieces = []
    for area_id, g in daily.groupby("area_id"):
        g = g.set_index("date").reindex(pd.date_range(g["date"].min(), g["date"].max(), freq="D"))
        g.index.name = "date"
        g["area_id"] = area_id
        days = pd.Series(g.index, index=g.index)
        for c in ["rain_mm", "temp_mean"]:
            known = g[c].notna()
            prev_day = days.where(known).ffill()
            next_day = days.where(known).bfill()
            span = (next_day - prev_day).dt.days
            filled = g[c].interpolate(method="time", limit_area="inside")
            g[c] = g[c].where(known, filled.where(span <= max_span_days))
        pieces.append(g.reset_index())
    return pd.concat(pieces, ignore_index=True) if pieces else daily


def weekly_weather(area_daily: pd.DataFrame) -> pd.DataFrame:
    df = area_daily.assign(week_start=_week_start(area_daily["date"]))
    g = df.groupby(["area_id", "week_start"])
    rain_n = g["rain_mm"].count()
    temp_n = g["temp_mean"].count()
    out = pd.DataFrame({
        "rain_mm": (g["rain_mm"].mean() * 7).where(rain_n >= 5),
        "rain_days": (g["rain_mm"].apply(lambda s: (s >= 0.2).sum()) * 7 / rain_n.replace(0, np.nan))
        .where(rain_n >= 5),
        "temp_mean": g["temp_mean"].mean().where(temp_n >= 5),
    })
    return out.reset_index()


# --------------------------------------------------------------------------- combine
def build_live_area_week(live_dir: Path, areas_geojson: Path) -> pd.DataFrame:
    """Area x week table in the same shape as area_week.parquet, from the saved live files."""
    areas = load_areas(areas_geojson)
    area_ids = [a["area_id"] for a in areas]
    dengue = weekly_dengue(read_cluster_snapshots(live_dir, areas), area_ids)
    raw = read_station_days(live_dir)
    weather = (weekly_weather(area_weather_daily(clean_station_days(raw), areas))
               if not raw.empty else pd.DataFrame(columns=["area_id", "week_start", "rain_mm",
                                                            "rain_days", "temp_mean"]))
    starts = pd.concat([dengue["week_start"], weather["week_start"]])
    if starts.empty:
        return pd.DataFrame()
    weeks = pd.date_range(starts.min(), starts.max(), freq="W-MON")
    grid = pd.MultiIndex.from_product([area_ids, weeks], names=["area_id", "week_start"]).to_frame(index=False)
    meta = pd.DataFrame([{k: a[k] for k in ("area_id", "area_name", "area_km2")} for a in areas])
    table = (grid.merge(meta, on="area_id")
             .merge(dengue, on=["area_id", "week_start"], how="left")
             .merge(weather, on=["area_id", "week_start"], how="left"))
    table["has_snapshot"] = table["snapshot_date"].notna()
    for c in ["cases", "active_clusters", "largest_cluster_cases"]:
        table[c] = table[c].astype("Float64").astype("float64")
    return table.sort_values(["area_id", "week_start"]).reset_index(drop=True)


# --------------------------------------------------------------------------- predict
PREDICTION_COLUMNS = [
    "week_start", "target_week", "area_id", "area_name", "snapshot_date", "model_id", "model_trained_at",
    "cases_now", "history_complete", "predicted_risk", "prob_low", "prob_medium", "prob_high",
    "persistence_risk", "predicted_at", "actual_cases", "actual_risk", "verified_at",
]


def predict_latest_week(area_week: pd.DataFrame, neighbours: dict, model, model_id: str,
                        model_trained_at: str, now: pd.Timestamp) -> pd.DataFrame:
    """Predictions for every area in the latest week that has a dengue snapshot."""
    snap_weeks = area_week.loc[area_week["has_snapshot"], "week_start"]
    if snap_weeks.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    week = snap_weeks.max()
    feats = build_features(area_week, neighbours)
    rows = feats[feats["week_start"] == week].reset_index(drop=True)
    X = rows[config.FEATURES]
    pred = model.predict(X).astype(int)
    prob = model.predict_proba(X)
    info = area_week[area_week["week_start"] == week].set_index("area_id")
    lag_cols = [f"cases_lag{k}" for k in config.CASE_LAGS]
    out = pd.DataFrame({
        "week_start": week,
        "target_week": week + pd.Timedelta(weeks=config.HORIZON_WEEKS),
        "area_id": rows["area_id"],
        "area_name": rows["area_id"].map(info["area_name"]),
        "snapshot_date": rows["area_id"].map(info["snapshot_date"]),
        "model_id": model_id,
        "model_trained_at": model_trained_at,
        "cases_now": rows["cases"],
        "history_complete": rows[lag_cols].notna().all(axis=1),
        "predicted_risk": [RISK_LABELS[p] for p in pred],
        "prob_low": prob[:, 0].round(4), "prob_medium": prob[:, 1].round(4), "prob_high": prob[:, 2].round(4),
        "persistence_risk": [RISK_LABELS[int(r)] for r in risk_class(rows["cases"])],
        "predicted_at": now.isoformat(),
        "actual_cases": np.nan, "actual_risk": None, "verified_at": None,
    })
    return out[PREDICTION_COLUMNS]


def merge_prediction_log(log: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Add this week's predictions. Rows for earlier weeks are frozen; only an unverified row
    for the same week (a newer snapshot inside that week) is replaced."""
    if new.empty:
        return log
    if log.empty:
        return new.copy()
    week = new["week_start"].iloc[0]
    if (log["week_start"] > week).any():
        return log  # never rewrite the past
    keep = log[(log["week_start"] != week) | log["actual_risk"].notna()]
    if (keep["week_start"] == week).any():
        return log  # this week is already verified
    return pd.concat([keep, new], ignore_index=True).sort_values(["week_start", "area_id"]).reset_index(drop=True)


def verify_predictions(log: pd.DataFrame, area_week: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Fill actual cases and risk for predictions whose target week now has a real snapshot."""
    if log.empty:
        return log
    actual = area_week.loc[area_week["has_snapshot"], ["area_id", "week_start", "cases"]]
    actual = actual.rename(columns={"week_start": "target_week", "cases": "_actual"})
    log = log.merge(actual, on=["area_id", "target_week"], how="left")
    log["actual_risk"] = log["actual_risk"].astype(object)
    log["verified_at"] = log["verified_at"].astype(object)
    todo = log["actual_risk"].isna() & log["_actual"].notna()
    log.loc[todo, "actual_cases"] = log.loc[todo, "_actual"]
    log.loc[todo, "actual_risk"] = [RISK_LABELS[int(r)] for r in risk_class(log.loc[todo, "_actual"])]
    log.loc[todo, "verified_at"] = now.isoformat()
    return log.drop(columns="_actual")


def _scores(y_true, y_pred) -> dict:
    labels = RISK_LABELS
    return {
        "rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "high_recall": (round(float(recall_score(y_true, y_pred, labels=["High"], average="macro",
                                                 zero_division=0)), 4)
                        if (pd.Series(y_true) == "High").any() else None),
        "confusion_matrix": {"labels": labels,
                             "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
    }


def live_metrics(log: pd.DataFrame, now: pd.Timestamp) -> dict:
    """Scores on verified live predictions, next to the persistence baseline on the same rows."""
    done = log[log["actual_risk"].notna()] if not log.empty else log
    result = {
        "generated_at": now.isoformat(),
        "predictions_logged": int(len(log)),
        "weeks_predicted": int(log["week_start"].nunique()) if not log.empty else 0,
        "predictions_verified": int(len(done)),
        "pending_verification": int(len(log) - len(done)),
        "note": "Only rows with history_complete=True are comparable with the validation scores; "
                "earlier rows lack 4 weeks of case history.",
    }
    for name, subset in [("all_verified", done),
                         ("history_complete", done[done["history_complete"].astype(bool)] if len(done) else done)]:
        if len(subset):
            result[name] = {"model": _scores(subset["actual_risk"], subset["predicted_risk"]),
                            "persistence_baseline": _scores(subset["actual_risk"], subset["persistence_risk"])}
        else:
            result[name] = None
    if len(done):
        weekly = []
        for week, g in done.groupby("week_start"):
            weekly.append({"week_start": pd.Timestamp(week).date().isoformat(),
                           "target_week": pd.Timestamp(g["target_week"].iloc[0]).date().isoformat(),
                           "rows": int(len(g)),
                           "history_complete": bool(g["history_complete"].astype(bool).all()),
                           "accuracy": round(float((g["actual_risk"] == g["predicted_risk"]).mean()), 4),
                           "baseline_accuracy": round(float((g["actual_risk"] == g["persistence_risk"]).mean()), 4)})
        result["by_week"] = weekly
    return result
