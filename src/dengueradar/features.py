"""Turn the area x week table into model features and labels.

The same function serves training and live prediction. A feature for week t only
uses cases up to week t and weather up to week t-1. All lags are by calendar week:
a week without a dengue snapshot stays empty and is never treated as zero.
"""
import numpy as np
import pandas as pd

from . import config


def _weekly_grid(area_week):
    """Every Monday between the first and last week, and every area."""
    starts = pd.DatetimeIndex(area_week["week_start"])
    if not (starts.dayofweek == 0).all():
        raise ValueError("week_start must always be a Monday")
    if area_week.duplicated(["area_id", "week_start"]).any():
        raise ValueError("more than one row for an area and week")
    return pd.date_range(starts.min(), starts.max(), freq="W-MON"), sorted(area_week["area_id"].unique())


def _wide(area_week, column, weeks, areas):
    """One column as a (week x area) table."""
    table = area_week.pivot(index="week_start", columns="area_id", values=column)
    return table.reindex(index=weeks, columns=areas).astype("float64")


def _window_mean(wide, first, last):
    """Mean of the values `first` to `last` weeks earlier; needs at least half of them."""
    shifted = [wide.shift(k) for k in range(first, last + 1)]
    count = sum(s.notna().astype(int) for s in shifted)
    total = sum(s.fillna(0) for s in shifted)
    return (total / count).where(count >= len(shifted) / 2)


def _long(columns, weeks, areas):
    index = pd.MultiIndex.from_product([weeks, areas], names=["week_start", "area_id"])
    return pd.DataFrame({name: table.to_numpy().ravel() for name, table in columns.items()},
                        index=index).reset_index()


def build_features(area_week, neighbours):
    """Features for every area and week.

    area_week: columns area_id, week_start, area_km2, cases, active_clusters,
               largest_cluster_cases, rain_mm, rain_days, temp_mean.
    neighbours: {area_id: [neighbouring area_id, ...]}
    """
    weeks, areas = _weekly_grid(area_week)
    cases = _wide(area_week, "cases", weeks, areas)

    columns = {"cases": cases}
    for k in config.CASE_LAGS:
        columns[f"cases_lag{k}"] = cases.shift(k)
    columns["cases_trend_2w"] = cases - cases.shift(2)
    for name in ["active_clusters", "largest_cluster_cases"]:
        columns[name] = _wide(area_week, name, weeks, areas)

    # Totals are only known when every area is known for that week.
    complete = cases.notna().all(axis=1)
    adjacency = pd.DataFrame(0.0, index=areas, columns=areas)
    for area in areas:
        adjacency.loc[neighbours.get(area, []), area] = 1.0
    columns["neighbour_cases"] = cases.fillna(0).dot(adjacency).where(complete, axis=0)
    island = cases.sum(axis=1).where(complete)
    columns["island_cases"] = pd.DataFrame({area: island for area in areas})

    for name in config.WEATHER_COLUMNS:
        weather = _wide(area_week, name, weeks, areas)
        for first, last in config.WEATHER_WINDOWS:
            columns[f"{name}_lag{first}_{last}"] = _window_mean(weather, first, last)

    angle = 2 * np.pi * weeks.isocalendar().week.to_numpy(dtype=float) / 52.1775
    for name, values in [("week_sin", np.sin(angle)), ("week_cos", np.cos(angle))]:
        columns[name] = pd.DataFrame({area: values for area in areas}, index=weeks)
    size = area_week.groupby("area_id")["area_km2"].first()
    columns["area_km2"] = pd.DataFrame({area: size[area] for area in areas}, index=weeks)

    table = _long(columns, weeks, areas)
    return table[["area_id", "week_start"] + config.FEATURES]


def risk_class(cases):
    """0 = Low, 1 = Medium, 2 = High; empty where cases are unknown."""
    cases = pd.Series(cases, dtype="float64")
    risk = (cases >= config.MEDIUM_FROM).astype(int) + (cases >= config.HIGH_FROM).astype(int)
    return risk.astype("Int8").where(cases.notna())


def build_labels(area_week):
    """Cases and risk class HORIZON_WEEKS after each week, matched by date."""
    weeks, areas = _weekly_grid(area_week)
    later = _wide(area_week, "cases", weeks, areas).shift(-config.HORIZON_WEEKS)
    labels = _long({"cases_next2w": later}, weeks, areas)
    labels["risk_next2w"] = risk_class(labels["cases_next2w"])
    return labels


def assign_split(week_start):
    """train / validate / test by date, or empty.

    A train or validate row is dropped if its label week falls in the next period,
    so no label is shared across a boundary.
    """
    week_start = pd.Series(week_start).reset_index(drop=True)
    label_week = week_start + pd.to_timedelta(7 * (config.HORIZON_WEEKS), unit="D")
    split = pd.Series(pd.NA, index=week_start.index, dtype="string")
    split[label_week <= config.TRAIN_END] = "train"
    split[(week_start > config.TRAIN_END) & (label_week <= config.VALIDATE_END)] = "validate"
    split[(week_start > config.VALIDATE_END) & (week_start <= config.TEST_END)] = "test"
    return split


def build_panel(area_week, neighbours):
    """The modelling table: rows with a snapshot at week t and at week t+2, inside a split."""
    panel = build_features(area_week, neighbours).merge(
        build_labels(area_week), on=["area_id", "week_start"], validate="one_to_one")
    panel["split"] = assign_split(panel["week_start"]).to_numpy()
    panel = panel.dropna(subset=["cases", "cases_next2w", "split"])
    panel = panel.astype({"cases_next2w": "int32", "risk_next2w": "int8", "split": "object"})
    return panel.sort_values(["week_start", "area_id"]).reset_index(drop=True)
