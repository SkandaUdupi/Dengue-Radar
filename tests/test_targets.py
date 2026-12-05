"""The training target (targets.py), the factor breakdown (final_model.py) and input checks in features.py."""
import numpy as np
import pandas as pd
import pytest

from dengueradar import config
from dengueradar.features import build_features, build_labels
from dengueradar.targets import build_max_labels, build_panel_v2
from test_features import CHANGING, real, tiny  # noqa: F401  (real is a fixture)


def one_area(cases):
    """One area with the given weekly cases (np.nan = no snapshot that week), from 2018-01-01."""
    dates = pd.date_range("2018-01-01", periods=len(cases), freq="W-MON")
    table = pd.DataFrame({"area_id": "A", "week_start": dates, "area_km2": 10.0})
    for column in CHANGING:
        table[column] = 1.0
    table["cases"] = cases
    return table


def test_target_is_the_higher_of_the_next_two_weeks():
    #            week: 0  1   2  3  4       5  6  7  8
    cases = np.array([0, 5, 12, 3, 0, np.nan, 7, 0, 0])
    labels = build_max_labels(one_area(cases))
    expected = [12, 12, 3, np.nan, 7, 7, 0, np.nan, np.nan]
    # week 3: t+2 (week 5) has no snapshot -> unknown. week 4: t+1 missing -> week 6 alone.
    np.testing.assert_array_equal(labels[config.TARGET_CASES].to_numpy(dtype=float), expected)
    risk = labels[config.TARGET].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    np.testing.assert_array_equal(risk, [2, 2, 1, np.nan, 1, 1, 0, np.nan, np.nan])


def test_baseline_input_is_the_higher_of_this_and_last_week():
    cases = np.array([0, 5, 12, 3, 0, np.nan, 7, 0, 0])
    labels = build_max_labels(one_area(cases))
    np.testing.assert_array_equal(labels[config.TARGET_BASE_CASES].to_numpy(dtype=float),
                                  [0, 5, 12, 12, 3, 0, 7, 7, 0])


def test_target_only_looks_forward_and_baseline_only_back():
    """Changing week k changes the target of weeks k-2, k-1 only, and the baseline input of weeks k, k+1 only."""
    cases = np.array([0, 5, 12, 3, 0, 4, 7, 0, 0, 2], dtype=float)
    changed = cases.copy()
    changed[5] = 100
    a, b = build_max_labels(one_area(cases)), build_max_labels(one_area(changed))

    def moved(column):   # empty in both counts as unchanged
        return set(np.flatnonzero(a[column].fillna(-1).ne(b[column].fillna(-1))))

    assert moved(config.TARGET_CASES) == {3, 4}
    assert moved(config.TARGET_BASE_CASES) == {5, 6}


def test_panel_v2_matches_build_panel_and_the_target_is_consistent(real):
    from dengueradar.features import build_panel
    old, panel = build_panel(*real), build_panel_v2(*real)
    pd.testing.assert_frame_equal(panel[old.columns], old)
    # The higher of weeks t+1 and t+2 can never be below week t+2 alone, nor the baseline below week t.
    assert (panel[config.TARGET_CASES] >= panel["cases_next2w"]).all()
    assert (panel[config.TARGET] >= panel["risk_next2w"]).all()
    assert (panel[config.TARGET_BASE_CASES] >= panel["cases"]).all()


def test_text_dates_give_the_same_features_and_labels():
    area_week, neighbours = tiny()
    as_text = area_week.assign(week_start=area_week["week_start"].dt.strftime("%Y-%m-%d"))
    pd.testing.assert_frame_equal(build_features(as_text, neighbours), build_features(area_week, neighbours))
    pd.testing.assert_frame_equal(build_labels(as_text), build_labels(area_week))
    pd.testing.assert_frame_equal(build_max_labels(as_text), build_max_labels(area_week))


@pytest.mark.parametrize("neighbours", [
    {"A": ["B"], "B": ["A", "C"]},                          # area C has no entry
    {"A": ["B"], "B": ["A", "C"], "C": ["B", "D"]},         # D is not in the table
])
def test_neighbour_lists_must_match_the_areas(neighbours):
    area_week, _ = tiny()
    with pytest.raises(ValueError, match="area_neighbours does not match"):
        build_features(area_week, neighbours)


def test_forest_contributions_add_up_to_the_probabilities():
    ensemble = pytest.importorskip("sklearn.ensemble")
    from dengueradar.final_model import forest_contributions, top_factors

    rng = np.random.default_rng(0)
    features = list(config.FEATURES)
    X = pd.DataFrame(rng.normal(size=(200, len(features))), columns=features)
    X.iloc[::7, features.index("rain_mm_lag1_2")] = np.nan          # empty values, as in real weather
    y = np.select([X["cases"] > 0.8, X["cases"] > -0.2], [2, 1], 0)
    model = ensemble.RandomForestClassifier(n_estimators=10, min_samples_leaf=5, random_state=0).fit(X, y)

    start, parts = forest_contributions(model, X)
    np.testing.assert_allclose(start + parts.sum(axis=1), model.predict_proba(X), atol=1e-6)

    table = X.assign(area_id=[f"A{i}" for i in range(len(X))], week_start=pd.Timestamp("2019-07-01"))
    factors = top_factors(model, table, features)
    assert factors.groupby("area_id")["rank"].max().le(3).all()
    assert (factors["contribution"] > 0).all()
    assert factors.groupby("area_id")["contribution"].apply(lambda c: c.is_monotonic_decreasing).all()
    assert factors["plain_text"].str.len().gt(0).all()
