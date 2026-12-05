import json
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("models/random_forest.joblib")

# Load feature names
with open("models/features.json", "r") as f:
    features = json.load(f)


def predict_risk(data):

    data = pd.DataFrame(data)
    data = data[features]

    prediction = model.predict(data)
    probability = model.predict_proba(data)

    risk_levels = {
        0: "Low",
        1: "Medium",
        2: "High"
    }

    result = risk_levels[prediction[0]]

    return result, probability[0]


if __name__ == "__main__":

    # Load processed dataset
    panel = pd.read_parquet("Data/processed/panel.parquet")

    # Select one row containing all required features
    sample = panel.dropna(subset=features).iloc[[0]]

    # Send the data to the prediction function
    risk, probability = predict_risk(sample)

    print("\nDENGUERADAR PREDICTION")
    print("----------------------")
    print("Predicted Risk:", risk)

    print("\nRisk Probabilities:")
    print("Low:", round(probability[0] * 100, 2), "%")
    print("Medium:", round(probability[1] * 100, 2), "%")
    print("High:", round(probability[2] * 100, 2), "%")