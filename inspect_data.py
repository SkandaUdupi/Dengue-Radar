import pandas as pd

# Load processed dataset
panel = pd.read_parquet("Data/processed/panel.parquet")

print("\nDATASET INFORMATION")
print("------------------")

print("Total rows:", len(panel))
print("Total columns:", len(panel.columns))

print("\nColumn names:")
print(panel.columns.tolist())

print("\nLatest available week:")
print(panel["week_start"].max())

print("\nPlanning areas:")
print(panel["area_id"].unique())

print("\nLatest 10 rows:")
print(panel.sort_values("week_start").tail(10)[["area_id", "week_start", "cases"]])