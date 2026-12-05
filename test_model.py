
import pandas as pd
import json
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)

# Load prepared data
panel = pd.read_parquet("Data/processed/panel.parquet")

# Load features
with open("Data/processed/feature_list.json", "r") as f:
    features = json.load(f)

# Load the trained model
model = joblib.load("models/random_forest.joblib")

# Select test data only
test = panel[panel["split"] == "test"].copy()

# Predict
predicted = model.predict(test[features])

# Display results
print("TEST RESULTS")

print(classification_report(
    test["risk_next2w"],
    predicted,
    labels=[0, 1, 2],
    target_names=["Low", "Medium", "High"],
    digits=3,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    test["risk_next2w"],
    predicted,
    labels=[0, 1, 2]
))

print("Test Accuracy:", round(
    accuracy_score(test["risk_next2w"], predicted), 3
))

print("Test Macro-F1:", round(
    f1_score(test["risk_next2w"], predicted, average="macro"), 3
))

print("Test High Recall:", round(
    f1_score(test["risk_next2w"], predicted, average=None)[2], 3
))
