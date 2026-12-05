"""The target chosen on 2026-12-05 (T1): the highest risk level over the next two weeks.

cases_max_next2w = the higher of `cases` in weeks t+1 and t+2. It is known only when week t+2 has a
snapshot; if week t+1 has none, week t+2 alone is used. risk_max_next2w is its risk class.
cases_max_2w is the same quantity looking back (weeks t-1 and t), used by the persistence baseline.
Definitions follow DEPLOYMENT.md and scripts/predict_week.py.
"""
import numpy as np
import pandas as pd

from . import config
from .features import _long, _weekly_grid, _wide, _with_dates, build_panel, risk_class


def build_max_labels(area_week):
    """cases_max_next2w, risk_max_next2w and cases_max_2w for every area and week."""
    area_week = _with_dates(area_week)
    weeks, areas = _weekly_grid(area_week)
    cases = _wide(area_week, "cases", weeks, areas)
    later = np.fmax(cases.shift(-1), cases.shift(-2)).where(cases.shift(-2).notna())
    before = np.fmax(cases, cases.shift(1))
    table = _long({config.TARGET_CASES: later, config.TARGET_BASE_CASES: before}, weeks, areas)
    table[config.TARGET] = risk_class(table[config.TARGET_CASES])
    return table


def build_panel_v2(area_week, neighbours):
    """build_panel() plus the T1 target columns. Rows are the same as build_panel()."""
    panel = build_panel(area_week, neighbours).merge(
        build_max_labels(area_week), on=["area_id", "week_start"], how="left", validate="one_to_one")
    if panel[config.TARGET].isna().any():
        raise ValueError("a panel row has no T1 label, but week t+2 is known for every panel row")
    return panel.astype({config.TARGET_CASES: "int32", config.TARGET: "int8"})
