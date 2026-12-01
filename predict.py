"""
Inference Demo Script for Viva / External Evaluation.

Loads the decomposed (casual + registered) and quantile (P10, P50, P90) pipelines
to predict total hourly demand, rider-type breakdown, and 80% confidence interval.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import OUTPUTS_DIR
from src.features import engineer_features


def main() -> None:
    decomp_path = OUTPUTS_DIR / "decomposed_pipelines.joblib"
    uq_path = OUTPUTS_DIR / "quantile_pipelines.joblib"
    if not decomp_path.exists() or not uq_path.exists():
        raise FileNotFoundError("Trained pipelines not found. Run 'python run_all.py' first.")

    decomp = joblib.load(decomp_path)
    uq = joblib.load(uq_path)

    sample_scenarios = pd.DataFrame(
        [
            {
                "scenario": "Weekday 8 AM Commute (Clear, Mild)",
                "season": 3, "yr": 1, "mnth": 9, "hr": 8, "holiday": 0,
                "weekday": 2, "workingday": 1, "weathersit": 1,
                "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.15,
            },
            {
                "scenario": "Weekday 2 AM Late Night (Cool, Humid)",
                "season": 1, "yr": 1, "mnth": 1, "hr": 2, "holiday": 0,
                "weekday": 3, "workingday": 1, "weathersit": 2,
                "temp": 0.24, "atemp": 0.24, "hum": 0.78, "windspeed": 0.20,
            },
            {
                "scenario": "Saturday 2 PM Leisure (Warm, Clear)",
                "season": 3, "yr": 1, "mnth": 8, "hr": 14, "holiday": 0,
                "weekday": 6, "workingday": 0, "weathersit": 1,
                "temp": 0.76, "atemp": 0.72, "hum": 0.48, "windspeed": 0.18,
            },
        ]
    )

    X_new = engineer_features(sample_scenarios)
    casual_pred = np.maximum(0.0, decomp["casual"].predict(X_new))
    reg_pred = np.maximum(0.0, decomp["registered"].predict(X_new))
    total_pred = casual_pred + reg_pred

    q_hat = float(uq.get("q_hat", 0.0))
    p10 = np.maximum(0.0, np.minimum(total_pred, uq["p10"].predict(X_new)) - q_hat)
    p90 = np.maximum(total_pred, uq["p90"].predict(X_new) + q_hat)

    print("\n=== SmartRide Decomposed & Uncertainty-Aware Inference Demo ===")
    for i, scenario in enumerate(sample_scenarios["scenario"]):
        print(
            f"{scenario:<40} -> Total: {total_pred[i]:5.1f}/hr "
            f"(Casual: {casual_pred[i]:4.1f}, Registered: {reg_pred[i]:5.1f}) | "
            f"80% Interval: [{p10[i]:.0f}, {p90[i]:.0f}]"
        )


if __name__ == "__main__":
    main()
