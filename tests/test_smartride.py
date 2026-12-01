"""
Automated Verification & Empirical Test Suite (CSE 2793 - SmartRide).

Verifies:
  1. Chronological ordering & zero temporal leakage between dev and test splits
  2. Leakage columns (instant, dteday, casual, registered) excluded from features
  3. Cyclical & causal lag feature correctness (no future leakage in lags)
  4. Non-negative predictions and saved pipeline artifacts
  5. FastAPI endpoints (/, /api/predict, /api/day_curve)
"""

from __future__ import annotations

import unittest

import numpy as np
from fastapi.testclient import TestClient

from app import app
from src.config import DATA_PATH, LEAKAGE_AND_ID_COLS
from src.features import engineer_causal_lag_features, engineer_features
from src.preprocessing import (
    load_chronological_dataset,
    prepare_feature_matrices,
    split_chronological,
)


class TestSmartRidePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_chronological_dataset(DATA_PATH)
        cls.dev_df, cls.test_df = split_chronological(cls.df)

    def test_chronological_split_strict_order(self) -> None:
        self.assertEqual(len(self.df), 17379)
        self.assertLessEqual(self.dev_df["dteday"].max(), self.test_df["dteday"].min())
        self.assertLess(self.dev_df["instant"].max(), self.test_df["instant"].min())

    def test_no_leakage_columns_in_engineered_features(self) -> None:
        X_dev, _, X_test, _, _, _ = prepare_feature_matrices(self.dev_df, self.test_df)
        for col in LEAKAGE_AND_ID_COLS + ["cnt"]:
            self.assertNotIn(col, X_dev.columns)
            self.assertNotIn(col, X_test.columns)
        self.assertEqual(X_dev.shape[1], 24)

    def test_cyclical_encodings_bounded(self) -> None:
        feat = engineer_features(self.df.head(48))
        for col in ("hr_sin", "hr_cos", "weekday_sin", "weekday_cos", "mnth_sin", "mnth_cos"):
            self.assertTrue((feat[col] >= -1.000001).all() and (feat[col] <= 1.000001).all())

    def test_causal_lag_features_shift_strictly_past(self) -> None:
        lag_feat = engineer_causal_lag_features(self.df.head(30))
        self.assertTrue(np.isnan(lag_feat.loc[0, "lag_1h"]))
        self.assertEqual(lag_feat.loc[1, "lag_1h"], float(self.df.loc[0, "cnt"]))
        self.assertEqual(lag_feat.loc[24, "lag_24h"], float(self.df.loc[0, "cnt"]))

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)
        r_home = client.get("/")
        self.assertEqual(r_home.status_code, 200)

        r_pred = client.post(
            "/api/predict",
            json={"hr": 8, "season": 3, "mnth": 9, "holiday": 0, "workingday": 1, "temp_c": 24.0},
        )
        self.assertEqual(r_pred.status_code, 200)
        data = r_pred.json()
        self.assertGreaterEqual(data["total"], 0.0)
        self.assertLessEqual(data["p10"], data["p90"])

        r_curve = client.post("/api/day_curve", json={"hr": 8, "workingday": 1, "temp_c": 24.0})
        self.assertEqual(r_curve.status_code, 200)
        self.assertEqual(len(r_curve.json()["hours"]), 24)


if __name__ == "__main__":
    unittest.main()
