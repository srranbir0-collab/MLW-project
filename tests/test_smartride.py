"""
Automated Verification & Empirical Test Suite (MLW1 Project 6 - SmartRide).

Verifies:
  1. Chronological ordering & zero temporal leakage between dev and test splits
  2. Leakage columns (instant, dteday, casual, registered) excluded from features
  3. Cyclical & causal lag feature correctness (no future leakage in lags)
  4. SmartRide_MLW1_Project6.ipynb JSON structure & valid Python AST in every code cell
"""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "SmartRide_MLW1_Project6.ipynb"


class TestNotebookStructure(unittest.TestCase):
    def test_notebook_valid_json_and_python_ast(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), f"Missing {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 8)
        for idx, cell in enumerate(code_cells, start=1):
            src_lines = [
                line for line in cell.get("source", []) if not line.lstrip().startswith("%")
            ]
            compile("".join(src_lines), f"cell_{idx}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


class TestSmartRidePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from src.config import DATA_PATH
        from src.preprocessing import load_chronological_dataset, split_chronological

        cls.df = load_chronological_dataset(DATA_PATH)
        cls.dev_df, cls.test_df = split_chronological(cls.df)

    def test_chronological_split_strict_order(self) -> None:
        self.assertEqual(len(self.df), 17379)
        self.assertLessEqual(self.dev_df["dteday"].max(), self.test_df["dteday"].min())
        self.assertLess(self.dev_df["instant"].max(), self.test_df["instant"].min())

    def test_no_leakage_columns_in_engineered_features(self) -> None:
        from src.config import LEAKAGE_AND_ID_COLS
        from src.preprocessing import prepare_feature_matrices

        X_dev, _, X_test, _, _, _ = prepare_feature_matrices(self.dev_df, self.test_df)
        for col in LEAKAGE_AND_ID_COLS + ["cnt"]:
            self.assertNotIn(col, X_dev.columns)
            self.assertNotIn(col, X_test.columns)
        self.assertEqual(X_dev.shape[1], 24)

    def test_cyclical_encodings_bounded(self) -> None:
        from src.features import engineer_features

        feat = engineer_features(self.df.head(48))
        for col in ("hr_sin", "hr_cos", "weekday_sin", "weekday_cos", "mnth_sin", "mnth_cos"):
            self.assertTrue((feat[col] >= -1.000001).all() and (feat[col] <= 1.000001).all())

    def test_causal_lag_features_shift_strictly_past(self) -> None:
        import numpy as np
        from src.features import engineer_causal_lag_features

        lag_feat = engineer_causal_lag_features(self.df.head(30))
        self.assertTrue(np.isnan(lag_feat.loc[0, "lag_1h"]))
        self.assertEqual(lag_feat.loc[1, "lag_1h"], float(self.df.loc[0, "cnt"]))
        self.assertEqual(lag_feat.loc[24, "lag_24h"], float(self.df.loc[0, "cnt"]))


if __name__ == "__main__":
    unittest.main()
