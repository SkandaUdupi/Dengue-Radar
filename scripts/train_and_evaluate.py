"""Reproducible multi-model training, evaluation, and CI quality gate CLI.

Examples:
    python scripts/train_and_evaluate.py
    python scripts/train_and_evaluate.py --models random_forest hist_gradient_boosting
    python scripts/train_and_evaluate.py --check-gates
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dengueradar.registry import MODEL_CATALOG, train_and_register_models  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate DengueRadar models.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help=f"Subset of models to train. Available: {', '.join(MODEL_CATALOG.keys())}",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=ROOT / "Data" / "processed" / "panel.parquet",
        help="Path to panel.parquet dataset.",
    )
    parser.add_argument(
        "--check-gates",
        action="store_true",
        help="Fail with non-zero exit code if active model does not beat baseline on Macro-F1 or High Recall.",
    )
    args = parser.parse_args()

    registry = train_and_register_models(model_ids=args.models, panel_path=args.panel)
    print(f"Dataset: {registry['dataset']['rows']} rows, {registry['dataset']['areas']} areas "
          f"({registry['dataset']['date_min']} to {registry['dataset']['date_max']})")
    print("-" * 82)
    print(f"{'Model':<30} {'CV Macro-F1':>12} {'Val Macro-F1':>13} {'Test Macro-F1':>14} {'Test High Rec':>14}")
    print("-" * 82)
    for model_id, info in registry["models"].items():
        cv_mean = info.get("cv_macro_f1_mean")
        val_f1 = (info.get("validation") or {}).get("macro_f1")
        test_f1 = (info.get("test") or {}).get("macro_f1")
        test_hr = (info.get("test") or {}).get("high_recall")
        marker = " *" if model_id == registry.get("active_model") else ""
        print(
            f"{(info['display_name'] + marker):<30} "
            f"{str(cv_mean):>12} {str(val_f1):>13} {str(test_f1):>14} {str(test_hr):>14}"
        )
    print("-" * 82)
    print(f"Active model: {registry['active_model']}")

    if args.check_gates:
        baseline = registry["models"].get("persistence_baseline", {}).get("test")
        active = registry["models"].get(registry["active_model"], {}).get("test")
        if not active:
            print("GATE FAILED: Active model has no test metrics.", file=sys.stderr)
            return 1
        if active["macro_f1"] < 0.55 or active["high_recall"] < 0.65:
            print(
                f"GATE FAILED: Active model metrics below floor "
                f"(macro_f1={active['macro_f1']}, high_recall={active['high_recall']}).",
                file=sys.stderr,
            )
            return 1
        if baseline and active["macro_f1"] < baseline["macro_f1"]:
            print(
                f"GATE FAILED: Active model macro_f1 ({active['macro_f1']}) "
                f"< persistence baseline ({baseline['macro_f1']}).",
                file=sys.stderr,
            )
            return 1
        print("QUALITY GATES PASSED.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
