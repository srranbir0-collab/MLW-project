"""
Inference Demo Script for Viva / External Evaluation.

Loads the frozen trained pipeline (outputs/best_model_pipeline.joblib) and predicts
hourly bicycle rental counts for realistic sample scenarios.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH
from src.features import engineer_features


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'python run_all.py' first."
        )

    pipeline = joblib.load(MODEL_PATH)

    sample_scenarios = pd.DataFrame(
        [
            {
                "scenario": "Weekday 8 AM Commute (Clear, Mild)",
                "season": 3,
                "yr": 1,
                "mnth": 9,
                "hr": 8,
                "holiday": 0,
                "weekday": 2,
                "workingday": 1,
                "weathersit": 1,
                "temp": 0.62,
                "atemp": 0.60,
                "hum": 0.55,
                "windspeed": 0.15,
            },
            {
                "scenario": "Weekday 2 AM Late Night (Cool, Humid)",
                "season": 1,
                "yr": 1,
                "mnth": 1,
                "hr": 2,
                "holiday": 0,
                "weekday": 3,
                "workingday": 1,
                "weathersit": 2,
                "temp": 0.24,
                "atemp": 0.24,
                "hum": 0.78,
                "windspeed": 0.20,
            },
            {
                "scenario": "Saturday 2 PM Leisure (Warm, Clear)",
                "season": 3,
                "yr": 1,
                "mnth": 8,
                "hr": 14,
                "holiday": 0,
                "weekday": 6,
                "workingday": 0,
                "weathersit": 1,
                "temp": 0.76,
                "atemp": 0.72,
                "hum": 0.48,
                "windspeed": 0.18,
            },
        ]
    )

    X_new = engineer_features(sample_scenarios)
    preds = np.maximum(0.0, pipeline.predict(X_new))

    print("\n=== Bike Rental Demand Inference Demo ===")
    for scenario, pred in zip(sample_scenarios["scenario"], preds):
        print(f"{scenario:<42} -> Predicted Demand: {pred:6.1f} bikes/hour")


if __name__ == "__main__":
    main()
