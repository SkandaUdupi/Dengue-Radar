"""Predict every planning area's risk for the next two weeks from an area x week table.

    python scripts/predict_week.py                      # latest week in Data/processed/area_week.parquet
    python scripts/predict_week.py --week 2019-07-01
    python scripts/predict_week.py --area-week Data/processed/area_week_live.parquet

Writes Data/processed/predictions.parquet and area_factors.parquet. actual_class is filled in only
when the table already holds the weeks that were predicted.

The area_week table needs: area_id, week_start (Mondays), area_km2, cases, active_clusters,
largest_cluster_cases, rain_mm, rain_days, temp_mean. A week without a snapshot has empty case
columns (never 0). Give it at least 8 weeks before the week being predicted.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dengueradar import config                           # noqa: E402
from dengueradar import final_model as fm                # noqa: E402
from dengueradar.features import build_features, risk_class   # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--area-week", type=Path, default=config.PROCESSED / "area_week.parquet")
    p.add_argument("--week", help="Monday of week t; default: the latest week with case data")
    args = p.parse_args()

    area_week = pd.read_parquet(args.area_week)
    area_week["week_start"] = pd.to_datetime(area_week["week_start"])    # text dates would match nothing
    neighbours = json.loads((config.PROCESSED / "area_neighbours.json").read_text())
    features = json.loads((ROOT / "models" / "features.json").read_text())
    model = joblib.load(ROOT / fm.FOREST_FILE)

    week = pd.Timestamp(args.week) if args.week else area_week.loc[area_week["cases"].notna(), "week_start"].max()
    rows = build_features(area_week, neighbours)
    rows = rows[rows["week_start"] == week].reset_index(drop=True)
    if rows.empty or rows["cases"].isna().any():
        sys.exit(f"No complete case data for the week starting {week.date()}")

    # The same quantity for week t (baseline) and for weeks t+1, t+2 (actual outcome, if known).
    cases = area_week.pivot(index="week_start", columns="area_id", values="cases").astype(float)

    def at(offset):
        day = week + pd.to_timedelta(7 * offset, unit="D")
        return cases.reindex([day]).iloc[0].reindex(rows["area_id"]).to_numpy()

    before = np.fmax(at(0), at(-1))
    after = np.where(np.isnan(at(2)), np.nan, np.fmax(at(2), at(1)))

    probabilities = model.predict_proba(rows[features])
    out = rows[["area_id", "week_start"]].assign(
        model="random_forest", pred_class=probabilities.argmax(axis=1), p_low=probabilities[:, 0],
        p_med=probabilities[:, 1], p_high=probabilities[:, 2], baseline_class=risk_class(before).values,
        actual_class=risk_class(after).values)
    out.to_parquet(config.PROCESSED / "predictions.parquet", index=False)
    fm.top_factors(model, rows, features).to_parquet(config.PROCESSED / "area_factors.parquet", index=False)

    counts = {name: int((out["pred_class"] == i).sum()) for i, name in enumerate(config.RISK_LABELS)}
    print(f"week starting {week.date()}: {len(out)} areas, predicted {counts}")


if __name__ == "__main__":
    main()
