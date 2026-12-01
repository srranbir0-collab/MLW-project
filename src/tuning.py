"""
Member 3 Module: Time-Series Cross-Validation & Hyperparameter Tuning.

Evaluates all candidates via expanding-window TimeSeriesSplit on development data,
performs systematic GridSearchCV and RandomizedSearchCV tuning without touching the
held-out test set, and records fold-level stability.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import CV_SPLITS, RANDOM_STATE, TABLES_DIR
from src.models import get_candidate_estimators, make_model_pipeline


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R^2 after clipping negative rental predictions to 0."""
    preds = np.maximum(0.0, y_pred)
    mae = float(mean_absolute_error(y_true, preds))
    mse = float(mean_squared_error(y_true, preds))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, preds))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def run_timeseries_cv_benchmark(X_dev: pd.DataFrame, y_dev: np.ndarray):
    """
    Evaluate all candidate models across 5 expanding chronological folds inside X_dev.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (summary_df, fold_details_df)
    """
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    feature_cols = list(X_dev.columns)
    estimators = get_candidate_estimators()

    summary_rows = []
    fold_rows = []

    for name, est in estimators.items():
        t0 = time.perf_counter()
        fold_maes, fold_mses, fold_rmses, fold_r2s = [], [], [], []

        for fold_idx, (tr_idx, val_idx) in enumerate(tscv.split(X_dev), start=1):
            pipe = make_model_pipeline(est, feature_cols, use_categorical=True)
            pipe.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            val_pred = pipe.predict(X_dev.iloc[val_idx])
            m = compute_metrics(y_dev[val_idx], val_pred)

            fold_maes.append(m["MAE"])
            fold_mses.append(m["MSE"])
            fold_rmses.append(m["RMSE"])
            fold_r2s.append(m["R2"])
            fold_rows.append(
                {
                    "Model": name,
                    "Fold": fold_idx,
                    "Train Rows": len(tr_idx),
                    "Val Rows": len(val_idx),
                    **{k: round(v, 4) for k, v in m.items()},
                }
            )

        elapsed = time.perf_counter() - t0
        summary_rows.append(
            {
                "Model": name,
                "CV Mean MAE": round(float(np.mean(fold_maes)), 4),
                "CV Std MAE": round(float(np.std(fold_maes)), 4),
                "CV Mean MSE": round(float(np.mean(fold_mses)), 2),
                "CV Mean RMSE": round(float(np.mean(fold_rmses)), 4),
                "CV Mean R2": round(float(np.mean(fold_r2s)), 4),
                "CV Time (s)": round(elapsed, 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("CV Mean MAE").reset_index(drop=True)
    fold_df = pd.DataFrame(fold_rows)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(TABLES_DIR / "cv_model_comparison.csv", index=False)
    fold_df.to_csv(TABLES_DIR / "cv_fold_details.csv", index=False)
    return summary_df, fold_df


def run_hyperparameter_tuning(X_dev: pd.DataFrame, y_dev: np.ndarray) -> dict:
    """
    Tune Decision Tree (GridSearchCV) and XGBoost (RandomizedSearchCV) using
    5-fold TimeSeriesSplit strictly inside development data.
    """
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    feature_cols = list(X_dev.columns)

    # 1. Decision Tree GridSearchCV
    dt_pipe = make_model_pipeline(
        DecisionTreeRegressor(random_state=RANDOM_STATE), feature_cols, use_categorical=True
    )
    dt_grid = {
        "model__max_depth": [6, 10, 12, 16],
        "model__min_samples_leaf": [4, 8, 16],
    }
    dt_search = GridSearchCV(
        estimator=dt_pipe,
        param_grid=dt_grid,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    dt_search.fit(X_dev, y_dev)
    dt_time = time.perf_counter() - t0

    # 2. XGBoost RandomizedSearchCV
    xgb_pipe = make_model_pipeline(
        XGBRegressor(tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE),
        feature_cols,
        use_categorical=True,
    )
    xgb_dist = {
        "model__n_estimators": [200, 300, 350, 450],
        "model__max_depth": [4, 5, 6, 7],
        "model__learning_rate": [0.035, 0.055, 0.08, 0.1],
        "model__subsample": [0.8, 0.88, 0.95],
        "model__colsample_bytree": [0.8, 0.9, 0.95],
        "model__reg_lambda": [1.0, 3.0, 6.0],
    }
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=xgb_dist,
        n_iter=12,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    t1 = time.perf_counter()
    xgb_search.fit(X_dev, y_dev)
    xgb_time = time.perf_counter() - t1

    tuning_summary = {
        "decision_tree_grid": {
            "best_cv_mae": round(float(-dt_search.best_score_), 4),
            "best_params": {k.replace("model__", ""): v for k, v in dt_search.best_params_.items()},
            "candidates_evaluated": len(dt_search.cv_results_["params"]),
            "duration_sec": round(dt_time, 2),
        },
        "xgboost_random_search": {
            "best_cv_mae": round(float(-xgb_search.best_score_), 4),
            "best_params": {k.replace("model__", ""): v for k, v in xgb_search.best_params_.items()},
            "candidates_evaluated": len(xgb_search.cv_results_["params"]),
            "duration_sec": round(xgb_time, 2),
        },
    }

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(tuning_summary, f, indent=2)

    tuning_rows = [
        {
            "Model": "Decision Tree (GridSearchCV)",
            "Candidates": tuning_summary["decision_tree_grid"]["candidates_evaluated"],
            "Best CV MAE": tuning_summary["decision_tree_grid"]["best_cv_mae"],
            "Best Parameters": json.dumps(tuning_summary["decision_tree_grid"]["best_params"]),
            "Tuning Time (s)": tuning_summary["decision_tree_grid"]["duration_sec"],
        },
        {
            "Model": "XGBoost (RandomizedSearchCV)",
            "Candidates": tuning_summary["xgboost_random_search"]["candidates_evaluated"],
            "Best CV MAE": tuning_summary["xgboost_random_search"]["best_cv_mae"],
            "Best Parameters": json.dumps(tuning_summary["xgboost_random_search"]["best_params"]),
            "Tuning Time (s)": tuning_summary["xgboost_random_search"]["duration_sec"],
        },
    ]
    pd.DataFrame(tuning_rows).to_csv(TABLES_DIR / "tuning_summary.csv", index=False)

    return {
        "tuning_summary": tuning_summary,
        "best_dt_params": tuning_summary["decision_tree_grid"]["best_params"],
        "best_xgb_params": tuning_summary["xgboost_random_search"]["best_params"],
    }
