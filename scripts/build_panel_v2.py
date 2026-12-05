"""Build Data/processed/panel_v2.parquet, the modelling table, from area_week.parquet.

    python scripts/build_panel_v2.py

The rows and columns of build_panel() (21 features, cases_next2w, risk_next2w, split), plus
cases_max_next2w, risk_max_next2w (the training target, config.TARGET) and cases_max_2w
(the persistence baseline's input).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dengueradar import config                      # noqa: E402
from dengueradar.targets import build_panel_v2      # noqa: E402

area_week = pd.read_parquet(config.PROCESSED / "area_week.parquet")
neighbours = json.loads((config.PROCESSED / "area_neighbours.json").read_text())
panel = build_panel_v2(area_week, neighbours)
panel.to_parquet(config.PROCESSED / "panel_v2.parquet", index=False)

order = ["train", "validate", "test"]
mix = pd.crosstab(panel["split"], panel[config.TARGET]).loc[order]
mix.columns = list(config.RISK_LABELS)
print(f"panel_v2.parquet: {len(panel)} rows, target {config.TARGET}")
print(mix.to_string())
