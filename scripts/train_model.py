
import json
import os
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import TimeSeriesSplit
import joblib

sys.path.insert(0, "src")
from dengueradar import config
from dengueradar.final_model import FOREST_FILE, class_weights

# Target: highest risk level over the next two weeks (risk_max_next2w, see config.TARGET)
TARGET = config.TARGET

# Load the prepared dataset (build it with: python scripts/build_panel_v2.py)
panel = pd.read_parquet("Data/processed/panel_v2.parquet")

# Load feature names
with open("Data/processed/feature_list.json", "r") as f:
    features = json.load(f)

# Separate train and validation data
train = panel[panel["split"] == "train"].copy()
validate = panel[panel["split"] == "validate"].copy()

# Create model (balanced class weights with High turned down to 0.8, from final_model.py)
def new_model(y):
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight=class_weights(y),
        random_state=42,
        n_jobs=-1
    )

# Time-based cross-validation
weeks = sorted(train["week_start"].unique())

cv = TimeSeriesSplit(n_splits=4, gap=2)

print("Cross-validation results:")

for fit_idx, check_idx in cv.split(weeks):

    fit_weeks = [weeks[i] for i in fit_idx]
    check_weeks = [weeks[i] for i in check_idx]

    fit = train[train["week_start"].isin(fit_weeks)]
    check = train[train["week_start"].isin(check_weeks)]

    model = new_model(fit[TARGET])

    model.fit(fit[features], fit[TARGET])

    predicted = model.predict(check[features])

    score = f1_score(
        check[TARGET],
        predicted,
        average="macro"
    )

    print("Fold Macro-F1:", round(score, 3))

# Train final model using training data
model = new_model(train[TARGET])

model.fit(train[features], train[TARGET])

# Evaluate on validation data
predicted = model.predict(validate[features])

print("\nValidation Results:")
print(
    classification_report(
        validate[TARGET],
        predicted,
        labels=[0, 1, 2],
        target_names=["Low", "Medium", "High"],
        digits=3,
        zero_division=0
    )
)

print("Confusion Matrix:")
print(confusion_matrix(
    validate[TARGET],
    predicted,
    labels=[0, 1, 2]
))

# Save model and feature list
os.makedirs("models", exist_ok=True)

joblib.dump(model, FOREST_FILE, compress=3)

with open("models/features.json", "w") as f:
    json.dump(features, f, indent=2)

print("\nModel saved successfully!")

