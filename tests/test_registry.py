from pathlib import Path

import pandas as pd

from dengueradar.registry import MODEL_CATALOG, train_and_register_models

DATA = Path(__file__).resolve().parents[1] / "Data" / "processed" / "panel.parquet"


def test_train_and_register_subset(tmp_path):
    models_dir = tmp_path / "models"
    registry_path = models_dir / "registry.json"

    registry = train_and_register_models(
        model_ids=["persistence_baseline", "hist_gradient_boosting"],
        panel_path=DATA,
        models_dir=models_dir,
        registry_path=registry_path,
    )

    assert registry_path.exists()
    assert set(registry["models"].keys()) == {"persistence_baseline", "hist_gradient_boosting"}
    for model_id in ["persistence_baseline", "hist_gradient_boosting"]:
        assert (models_dir / f"{model_id}.joblib").exists()
        metrics = registry["models"][model_id]["test"]
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        assert 0.0 <= metrics["high_recall"] <= 1.0
        assert len(metrics["confusion_matrix"]) == 3


def test_catalog_contains_expected_models():
    assert {"random_forest", "hist_gradient_boosting", "extra_trees", "persistence_baseline"}.issubset(
        MODEL_CATALOG.keys()
    )
