"""The final models, shared by train_model.py, the evaluation scripts and (later) deployment."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

from . import config
from .features import risk_class

CLASSES = [0, 1, 2]
SEED = 42
HIGH_WEIGHT_FACTOR = 0.8     # below 1 = fewer false High alarms (see reports/modelling_results.md)
FOREST_FILE = "models/random_forest_final.joblib"
BOOSTING_FILE = "models/gradient_boosting_final.joblib"


def class_weights(y):
    """Balanced class weights with the High class turned down."""
    weight = compute_class_weight("balanced", classes=np.array(CLASSES), y=y)
    weight[2] *= HIGH_WEIGHT_FACTOR
    return dict(zip(CLASSES, weight.tolist()))


def new_forest(y, seed=SEED):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight=class_weights(y),
                                  random_state=seed, n_jobs=-1)


def new_boosting(y, seed=SEED):
    return HistGradientBoostingClassifier(learning_rate=0.01, max_iter=100, max_leaf_nodes=7, min_samples_leaf=300,
                                          max_features=0.8, class_weight=class_weights(y), early_stopping=False,
                                          random_state=seed)


def baseline(table):
    """Persistence: the risk class of the highest cases in this week and last week."""
    return risk_class(table[config.TARGET_BASE_CASES]).astype(int).to_numpy()


def scores(y, predicted):
    y, predicted = np.asarray(y).astype(int), np.asarray(predicted).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=CLASSES, zero_division=0)
    matrix = confusion_matrix(y, predicted, labels=CLASSES)
    return {"rows": int(len(y)), "accuracy": float((y == predicted).mean()), "macro_f1": float(f1.mean()),
            "classes": {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                               "rows": int(support[i])} for i, name in enumerate(config.RISK_LABELS)},
            "missed_high": int(matrix[2, :2].sum()), "false_high": int(matrix[:2, 2].sum()),
            "confusion_matrix": matrix.tolist()}


def forest_contributions(model, X):
    """Split each Random Forest probability into a starting value plus one part per feature.

    Walking down each tree, the change in class probability at a split is credited to the split's
    feature (the "tree path" method; it is not SHAP). Returns (start[3], parts[rows, features, 3]),
    with start + parts.sum(axis=1) == model.predict_proba(X).
    """
    values = np.asarray(X, dtype=np.float32)
    start, parts = np.zeros(3), np.zeros((len(values), values.shape[1], 3))
    for estimator in model.estimators_:
        tree = estimator.tree_
        proba = tree.value[:, 0, :] / tree.value[:, 0, :].sum(axis=1, keepdims=True)
        path = np.zeros((tree.node_count, values.shape[1], 3))
        for node in range(tree.node_count):                  # parents come before children
            for child in (tree.children_left[node], tree.children_right[node]):
                if child >= 0:
                    path[child] = path[node]
                    path[child, tree.feature[node]] += proba[child] - proba[node]
        start += proba[0]
        parts += path[tree.apply(values)]
    n = len(model.estimators_)
    return start / n, parts / n


FEATURE_TEXT = {
    "cases": "cases this week", "cases_lag1": "cases 1 week ago", "cases_lag2": "cases 2 weeks ago",
    "cases_lag4": "cases 4 weeks ago", "cases_trend_2w": "change in cases over 2 weeks",
    "active_clusters": "active clusters", "largest_cluster_cases": "size of the largest cluster",
    "neighbour_cases": "cases in neighbouring areas", "island_cases": "cases across Singapore",
    "week_sin": "time of year", "week_cos": "time of year", "area_km2": "area size (km2)",
    **{f"{name}_lag{a}_{b}": f"{text}, {a}-{b} weeks ago"
       for a, b in config.WEATHER_WINDOWS
       for name, text in [("rain_mm", "weekly rainfall (mm)"), ("rain_days", "rainy days per week"),
                          ("temp_mean", "temperature (C)")]},
}


def top_factors(model, table, features, top=3):
    """For each row, the features that pushed most towards the predicted class."""
    probabilities = model.predict_proba(table[features])
    predicted = probabilities.argmax(axis=1)
    start, parts = forest_contributions(model, table[features])
    np.testing.assert_allclose(start + parts.sum(axis=1), probabilities, atol=1e-6)
    rows = []
    for i, (area, week) in enumerate(zip(table["area_id"], table["week_start"])):
        label, towards = config.RISK_LABELS[predicted[i]], parts[i, :, predicted[i]]
        for rank, j in enumerate(np.argsort(-towards)[:top], start=1):
            if towards[j] <= 0:
                break
            value = table[features[j]].iloc[i]
            shown = "not available" if pd.isna(value) else f"{value:.4g}"
            if features[j].startswith("week_"):
                text = f"Time of year raised the {label} score"
            else:
                name = FEATURE_TEXT[features[j]]
                text = f"{name[0].upper()}{name[1:]}: {shown} (raised the {label} score)"
            rows.append((area, week, rank, features[j], float(towards[j]), text))
    return pd.DataFrame(rows, columns=["area_id", "week_start", "rank", "feature", "contribution", "plain_text"])
