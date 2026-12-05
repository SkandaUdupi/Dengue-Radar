
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# Load dataset
panel = pd.read_parquet("Data/processed/panel.parquet")

# Select test data
test = panel[panel["split"] == "test"].copy()

# Actual risk
actual = test["risk_next2w"]

# Persistence baseline:
# Predict future risk based on current cases
baseline_pred = (
    (test["cases"] >= 10).astype(int) * 2
    + ((test["cases"] >= 1) & (test["cases"] < 10)).astype(int)
)

print("BASELINE TEST RESULTS")

print(classification_report(
    actual,
    baseline_pred,
    labels=[0, 1, 2],
    target_names=["Low", "Medium", "High"],
    digits=3,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    actual,
    baseline_pred,
    labels=[0, 1, 2]
))

print("Baseline Accuracy:",
      round(accuracy_score(actual, baseline_pred), 3))

print("Baseline Macro-F1:",
      round(f1_score(actual, baseline_pred, average="macro"), 3))

print("Baseline High Recall:",
      round(f1_score(actual, baseline_pred, average=None)[2], 3))
