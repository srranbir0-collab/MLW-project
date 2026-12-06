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

from app import DECOMP_A, DECOMP_B, PredictRequest, app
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
        self.assertIn("page-code", r_home.text)
        self.assertIn("split('\\n')", r_home.text)

        r_pred = client.post(
            "/api/predict",
            json={"hr": 8, "season": 3, "mnth": 9, "holiday": 0, "workingday": 1, "temp_c": 24.0, "regime": "A", "fleet_capacity": 500},
        )
        self.assertEqual(r_pred.status_code, 200)
        data = r_pred.json()
        self.assertGreaterEqual(data["total"], 0.0)
        self.assertLessEqual(data["p10"], data["p90"])
        self.assertTrue(len(data["contribs"]) > 0)

        r_pred_b = client.post(
            "/api/predict",
            json={"hr": 8, "season": 3, "mnth": 9, "workingday": 1, "temp_c": 24.0, "regime": "B", "lag_1h": 300, "lag_24h": 550},
        )
        self.assertEqual(r_pred_b.status_code, 200)
        self.assertEqual(r_pred_b.json()["regime"], "B")
        self.assertGreaterEqual(r_pred_b.json()["total"], 0.0)

        r_curve = client.post("/api/day_curve", json={"hr": 8, "workingday": 1, "temp_c": 24.0, "fleet_capacity": 400})
        self.assertEqual(r_curve.status_code, 200)
        self.assertEqual(len(r_curve.json()["hours"]), 24)

        r_replay = client.get("/api/replay?date=2012-10-29")
        self.assertEqual(r_replay.status_code, 200)
        self.assertIn("actual", r_replay.json())

        r_sample = client.get("/api/sample_csv")
        self.assertEqual(r_sample.status_code, 200)
        r_batch = client.post("/api/predict_csv", files={"file": ("sample.csv", r_sample.content, "text/csv")})
        self.assertEqual(r_batch.status_code, 200)
        self.assertIn("predicted_cnt", r_batch.text)

        r_code = client.get("/api/code/features")
        self.assertEqual(r_code.status_code, 200)
        code_data = r_code.json()
        self.assertEqual(code_data["file"], "src/features.py")
        self.assertIn("engineer_causal_lag_features", code_data["code"])
        self.assertEqual(client.get("/api/code/unknown_mod").status_code, 404)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

    def test_fast_inference_matches_sklearn_pipeline(self) -> None:
        client = TestClient(app)
        req = PredictRequest(hr=8, season=3, mnth=9, workingday=1, temp_c=24.0, regime="B", lag_1h=300.0, lag_2h=270.0, lag_24h=520.0)
        import pandas as pd

        row = {
            "season": req.season, "yr": req.yr, "mnth": req.mnth, "hr": req.hr,
            "holiday": req.holiday, "weekday": req.weekday, "workingday": req.workingday,
            "weathersit": req.weathersit, "temp": req.temp_c / 41.0, "atemp": req.temp_c / 41.0,
            "hum": req.hum_pct / 100.0, "windspeed": req.wind_kmh / 67.0,
        }
        X_a = engineer_features(pd.DataFrame([row]))
        exp_a = float(np.maximum(0.0, DECOMP_A["casual"].predict(X_a)[0]) + np.maximum(0.0, DECOMP_A["registered"].predict(X_a)[0]))
        got_a = client.post("/api/predict", json={**req.model_dump(), "regime": "A"}).json()["total"]
        self.assertAlmostEqual(got_a, round(exp_a, 1), places=1)

        if DECOMP_B is not None:
            X_b = X_a.copy()
            vals = [req.lag_1h, req.lag_2h, req.lag_24h]
            X_b["lag_1h"] = req.lag_1h
            X_b["lag_2h"] = req.lag_2h
            X_b["lag_24h"] = req.lag_24h
            X_b["rolling_mean_3h"] = float(np.mean(vals))
            X_b["rolling_std_3h"] = float(np.std(vals, ddof=1))
            X_b["rolling_mean_24h"] = req.lag_24h
            exp_b = float(np.maximum(0.0, DECOMP_B["casual"].predict(X_b)[0]) + np.maximum(0.0, DECOMP_B["registered"].predict(X_b)[0]))
            got_b = client.post("/api/predict", json=req.model_dump()).json()["total"]
            self.assertAlmostEqual(got_b, round(exp_b, 1), places=1)


if __name__ == "__main__":
    unittest.main()
