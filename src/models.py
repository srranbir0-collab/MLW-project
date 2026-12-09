"""
Member 3 Module: Candidate Regression Models.

Defines basic baseline models and advanced nonlinear/ensemble/neural regressors
wrapped cleanly inside leak-free scikit-learn pipelines.
"""

from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

try:
    from xgboost import XGBRegressor
except ImportError:  # Fallback for browser WASM / Pyodide (JupyterLite) where C++ xgboost wheel is absent
    from sklearn.base import BaseEstimator, RegressorMixin
    from sklearn.ensemble import HistGradientBoostingRegressor

    class XGBRegressor(BaseEstimator, RegressorMixin):  # type: ignore[no-redef]
        """Lightweight scikit-learn fallback when xgboost is unavailable (e.g. JupyterLite)."""

        def __init__(
            self,
            n_estimators=350,
            max_depth=5,
            learning_rate=0.055,
            subsample=0.88,
            colsample_bytree=0.92,
            reg_lambda=3.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=None,
        ):
            self.n_estimators = n_estimators
            self.max_depth = max_depth
            self.learning_rate = learning_rate
            self.subsample = subsample
            self.colsample_bytree = colsample_bytree
            self.reg_lambda = reg_lambda
            self.tree_method = tree_method
            self.n_jobs = n_jobs
            self.random_state = random_state

        def fit(self, X, y):
            self._est = HistGradientBoostingRegressor(
                max_iter=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                l2_regularization=self.reg_lambda,
                random_state=self.random_state,
            )
            self._est.fit(X, y)
            return self

        def predict(self, X):
            return self._est.predict(X)

from src.config import RANDOM_STATE
from src.preprocessing import build_preprocessor


def get_candidate_estimators() -> dict[str, object]:
    """
    Return the full progression of models required by the course guidelines:
    1. Baselines (Dummy mean, Linear Regression, Ridge)
    2. Nonlinear Tree & Ensembles (Decision Tree, Random Forest, Gradient Boosting, XGBoost)
    3. Deep/Neural tabular model (MLPRegressor)
    """
    return {
        "Mean Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=8, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=180,
            max_depth=18,
            min_samples_leaf=2,
            max_features=0.9,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=260,
            learning_rate=0.065,
            max_depth=3,
            subsample=0.9,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.055,
            subsample=0.88,
            colsample_bytree=0.92,
            reg_lambda=3.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            max_depth=8,
            learning_rate=0.06,
            random_state=RANDOM_STATE,
        ),
        "Ensemble (XGB + HistGB)": VotingRegressor(
            estimators=[
                (
                    "xgb",
                    XGBRegressor(
                        n_estimators=350,
                        max_depth=5,
                        learning_rate=0.055,
                        subsample=0.88,
                        colsample_bytree=0.92,
                        reg_lambda=3.0,
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
                (
                    "hgb",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        max_depth=8,
                        learning_rate=0.06,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Neural Network (MLP)": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=0.01,
            learning_rate_init=0.002,
            max_iter=350,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=RANDOM_STATE,
        ),
    }


def make_model_pipeline(estimator, feature_columns: list[str], use_categorical: bool = True) -> Pipeline:
    """Wrap an estimator with train-fitted preprocessing inside a single Pipeline."""
    preprocessor = build_preprocessor(feature_columns, use_categorical=use_categorical)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
