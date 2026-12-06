"""Weekly live loop: build the live table, predict, and check old predictions against real data.

    python scripts/fetch_dengue_live.py      # save today's NEA clusters
    python scripts/fetch_weather_api.py      # save recent daily weather
    python scripts/update_live.py            # this script

Reads the saved files in Data/external/live/ and writes to Data/live/:
  area_week_live.csv   area x week table built from the live files (same columns as area_week.parquet)
  predictions.csv      one row per area per week: the prediction and, 2 weeks later, what happened
  live_metrics.json    scores on verified predictions, next to the persistence baseline

Predictions for a week that has passed are never changed. Safe to run as often as you like.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengueradar import live  # noqa: E402


def read_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=live.PREDICTION_COLUMNS)
    log = pd.read_csv(path)
    for c in ["week_start", "target_week", "snapshot_date"]:
        log[c] = pd.to_datetime(log[c])
    log["actual_risk"] = log["actual_risk"].astype(object).where(log["actual_risk"].notna(), None)
    return log


def write_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]) and c in {"week_start", "target_week", "snapshot_date"}:
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, float_format="%.4f")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--live-dir", type=Path, default=ROOT / "Data" / "external" / "live")
    p.add_argument("--out", type=Path, default=ROOT / "Data" / "live")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    p.add_argument("--model", default=None, help="model id from models/registry.json (default: active model)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC").floor("s")

    area_week = live.build_live_area_week(args.live_dir, ROOT / "Data" / "processed" / "areas.geojson")
    if area_week.empty:
        print("No live files yet. Run the fetch scripts first.")
        return 1
    write_csv(area_week, args.out / "area_week_live.csv")
    snaps = area_week.loc[area_week["has_snapshot"], "week_start"].drop_duplicates().sort_values()
    print(f"live table: {area_week['week_start'].nunique()} weeks, "
          f"dengue snapshots in {len(snaps)} of them ({', '.join(d.date().isoformat() for d in snaps)})")

    registry = json.loads((args.models_dir / "registry.json").read_text(encoding="utf-8"))
    model_id = args.model or registry["active_model"]
    entry = registry["models"][model_id]
    model = joblib.load(args.models_dir / entry["artifact"])
    neighbours = json.loads((ROOT / "Data" / "processed" / "area_neighbours.json").read_text(encoding="utf-8"))

    log_path = args.out / "predictions.csv"
    log = read_log(log_path)
    new = live.predict_latest_week(area_week, neighbours, model, model_id, entry.get("trained_at", ""), now)
    before = len(log)
    log = live.merge_prediction_log(log, new)
    if not new.empty:
        week = new["week_start"].iloc[0].date()
        counts = new["predicted_risk"].value_counts().to_dict()
        print(f"predicted week {week} -> risk for week of {new['target_week'].iloc[0].date()}: {counts}"
              f" (history complete for {int(new['history_complete'].sum())} of {len(new)} areas)")

    pending = log["actual_risk"].isna().sum() if len(log) else 0
    log = live.verify_predictions(log, area_week, now)
    verified_now = pending - (log["actual_risk"].isna().sum() if len(log) else 0)
    write_csv(log, log_path)
    print(f"prediction log: {len(log)} rows ({len(log) - before:+d}), verified this run: {verified_now}")

    metrics = live.live_metrics(log, now)
    (args.out / "live_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if metrics["predictions_verified"]:
        m = metrics["all_verified"]
        print(f"live scores on {m['model']['rows']} verified rows: model macro-F1 {m['model']['macro_f1']}, "
              f"baseline {m['persistence_baseline']['macro_f1']}")
    else:
        print("no verified predictions yet (a prediction is checked 2 weeks after its week)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
