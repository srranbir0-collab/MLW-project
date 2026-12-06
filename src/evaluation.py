"""
Member 4 Module: Final Test Evaluation, Ablation, Interpretability & Diagnostic Plots.

Evaluates all candidate models and the CV-selected winner on the held-out test window
using MAE, MSE, RMSE, and R^2, runs feature ablation and permutation importance,
and generates all Ch. 7 diagnostic figures.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit, learning_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import (
    CV_SPLITS,
    FIGURES_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    SEASON_LABELS,
    TABLES_DIR,
)
from src.models import get_candidate_estimators, make_model_pipeline
from src.preprocessing import build_preprocessor
from src.tuning import compute_metrics

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_all_models_on_test(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    best_xgb_params: dict,
    cv_summary_df: pd.DataFrame,
):
    """
    Refit every candidate (plus tuned XGBoost) on full development data and evaluate
    once on the chronological held-out test set. Select best model strictly by CV MAE.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    feature_cols = list(X_dev.columns)
    estimators = get_candidate_estimators()
    estimators["XGBoost (Tuned)"] = XGBRegressor(
        tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE, **best_xgb_params
    )

    # Also compute CV MAE for Tuned XGBoost on the exact same 5 folds for fair comparison
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    tuned_fold_maes = []
    for tr_idx, val_idx in tscv.split(X_dev):
        p = make_model_pipeline(estimators["XGBoost (Tuned)"], feature_cols)
        p.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        m = compute_metrics(y_dev[val_idx], p.predict(X_dev.iloc[val_idx]))
        tuned_fold_maes.append(m["MAE"])
    tuned_cv_mae = float(np.mean(tuned_fold_maes))

    cv_mae_lookup = dict(zip(cv_summary_df["Model"], cv_summary_df["CV Mean MAE"]))
    cv_mae_lookup["XGBoost (Tuned)"] = round(tuned_cv_mae, 4)

    rows = []
    fitted_pipelines = {}
    test_predictions = {}

    for name, est in estimators.items():
        pipe = make_model_pipeline(est, feature_cols, use_categorical=True)
        pipe.fit(X_dev, y_dev)

        train_pred = np.maximum(0.0, pipe.predict(X_dev))
        test_pred = np.maximum(0.0, pipe.predict(X_test))

        tr_m = compute_metrics(y_dev, train_pred)
        te_m = compute_metrics(y_test, test_pred)

        fitted_pipelines[name] = pipe
        test_predictions[name] = test_pred

        rows.append(
            {
                "Model": name,
                "CV Mean MAE": cv_mae_lookup.get(name, np.nan),
                "Train MAE": round(tr_m["MAE"], 4),
                "Train R2": round(tr_m["R2"], 4),
                "Test MAE": round(te_m["MAE"], 4),
                "Test MSE": round(te_m["MSE"], 2),
                "Test RMSE": round(te_m["RMSE"], 4),
                "Test R2": round(te_m["R2"], 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values("CV Mean MAE").reset_index(drop=True)
    results_df.to_csv(TABLES_DIR / "model_comparison_results.csv", index=False)

    # Select final winner strictly by lowest CV Mean MAE (no test-set leakage!)
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)

    return results_df, best_model_name, best_pipeline, test_predictions[best_model_name]


def run_feature_ablation(
    X_dev_raw: pd.DataFrame,
    X_dev_eng: pd.DataFrame,
    y_dev: np.ndarray,
    best_xgb_params: dict,
) -> pd.DataFrame:
    """
    Compare 5-fold CV MAE across raw features, full engineered features, and
    fold-local SelectKBest(k=12, k=18) subsets using the same XGBoost configuration.
    """
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    xgb_est = lambda: XGBRegressor(
        tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE, **best_xgb_params
    )

    variants = [
        ("Raw Features Only (12 cols)", X_dev_raw, False, None),
        ("Engineered + SelectKBest(k=12)", X_dev_eng, True, 12),
        ("Engineered + SelectKBest(k=18)", X_dev_eng, True, 18),
        ("Full Engineered Feature Set", X_dev_eng, True, None),
    ]

    ablation_rows = []
    for label, X_variant, use_cat, k_best in variants:
        fold_maes, fold_rmses, fold_r2s = [], [], []
        feat_cols = list(X_variant.columns)
        for tr_idx, val_idx in tscv.split(X_variant):
            steps = [("preprocessor", build_preprocessor(feat_cols, use_categorical=use_cat))]
            if k_best is not None:
                steps.append(("select", SelectKBest(score_func=f_regression, k=k_best)))
            steps.append(("model", xgb_est()))
            pipe = Pipeline(steps)
            pipe.fit(X_variant.iloc[tr_idx], y_dev[tr_idx])
            m = compute_metrics(y_dev[val_idx], pipe.predict(X_variant.iloc[val_idx]))
            fold_maes.append(m["MAE"])
            fold_rmses.append(m["RMSE"])
            fold_r2s.append(m["R2"])

        ablation_rows.append(
            {
                "Feature Variant": label,
                "CV Mean MAE": round(float(np.mean(fold_maes)), 4),
                "CV Mean RMSE": round(float(np.mean(fold_rmses)), 4),
                "CV Mean R2": round(float(np.mean(fold_r2s)), 4),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(TABLES_DIR / "feature_ablation.csv", index=False)
    return ablation_df


def run_diagnostics_and_plots(
    best_model_name: str,
    best_pipeline: Pipeline,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_df: pd.DataFrame,
    y_test_pred: np.ndarray,
    results_df: pd.DataFrame,
    fold_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute permutation importance, error slices, and generate all 6 Ch. 7 plots."""
    # 1. Permutation importance on held-out test set
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "Feature": list(X_test.columns),
            "MAE Increase Mean": perm.importances_mean,
            "MAE Increase Std": perm.importances_std,
        }
    ).sort_values("MAE Increase Mean", ascending=False)
    perm_df.to_csv(TABLES_DIR / "permutation_importance.csv", index=False)

    # 2. Stratified error profiles (hour of day + weekday x hour + season)
    err_df = test_df[["hr", "weekday", "season"]].copy()
    err_df["y_true"] = y_test
    err_df["y_pred"] = y_test_pred
    err_df["abs_err"] = np.abs(y_test - y_test_pred)
    err_df["residual"] = y_test - y_test_pred

    wd_hr = err_df.groupby(["weekday", "hr"], as_index=False).agg(
        Test_MAE=("abs_err", "mean"),
        Count=("abs_err", "count"),
    )
    wd_hr["Test_MAE"] = wd_hr["Test_MAE"].round(2)
    wd_hr.to_csv(TABLES_DIR / "weekday_hour_error_matrix.csv", index=False)

    hourly_err = err_df.groupby("hr", as_index=False).agg(
        Test_MAE=("abs_err", "mean"),
        Test_Median_AE=("abs_err", "median"),
        Mean_Observed=("y_true", "mean"),
        Mean_Predicted=("y_pred", "mean"),
        Count=("abs_err", "count"),
    )
    hourly_err.to_csv(TABLES_DIR / "hourly_error_profile.csv", index=False)

    season_err = err_df.groupby("season", as_index=False).agg(
        Test_MAE=("abs_err", "mean"),
        Count=("abs_err", "count"),
    )
    season_err["Season"] = season_err["season"].map(SEASON_LABELS)
    season_err.to_csv(TABLES_DIR / "seasonal_error_profile.csv", index=False)

    # 3. Generate Figures 7-12
    _plot_model_comparison(results_df)
    _plot_actual_vs_predicted_series(y_test, y_test_pred, best_model_name)
    _plot_actual_vs_predicted_scatter(y_test, y_test_pred, best_model_name)
    _plot_residuals_and_hourly_mae(err_df, hourly_err, best_model_name)
    _plot_permutation_importance(perm_df, best_model_name)
    _plot_cv_stability_and_learning_curve(best_pipeline, best_model_name, X_dev, y_dev, fold_df)

    return perm_df


def _plot_model_comparison(results_df: pd.DataFrame) -> None:
    plot_df = results_df.sort_values("Test MAE", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    sns.barplot(data=plot_df, y="Model", x="Test MAE", hue="Model", palette="crest", legend=False, ax=axes[0])
    for patch in axes[0].patches:
        w = patch.get_width()
        axes[0].text(w + 2, patch.get_y() + patch.get_height() / 2, f"{w:.2f}", va="center", fontsize=8.5)
    axes[0].set_title("Held-Out Test MAE (Lower is Better)")
    axes[0].set_xlabel("MAE (Rentals / Hour)")
    axes[0].set_ylabel("")

    sns.barplot(data=plot_df, y="Model", x="Test R2", hue="Model", palette="viridis", legend=False, ax=axes[1])
    for patch in axes[1].patches:
        w = patch.get_width()
        axes[1].text(max(w, 0) + 0.01, patch.get_y() + patch.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5)
    axes[1].set_title("Held-Out Test R² (Higher is Better)")
    axes[1].set_xlabel("Coefficient of Determination (R²)")
    axes[1].set_ylabel("")
    axes[1].set_xlim(min(-0.15, plot_df["Test R2"].min() - 0.05), 1.08)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_model_comparison.png", dpi=200)
    plt.close(fig)


def _plot_actual_vs_predicted_series(y_test: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    window = slice(0, min(168, len(y_test)))  # First 7 days (168 consecutive test hours)
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.plot(y_test[window], label="Actual Rentals (cnt)", color="#1d3557", linewidth=1.8)
    ax.plot(y_pred[window], label=f"Predicted ({model_name})", color="#e07a5f", linewidth=1.6, linestyle="--")
    ax.set_title(f"Actual vs. Predicted Hourly Demand (First 168 Held-Out Test Hours) - {model_name}")
    ax.set_xlabel("Consecutive Test Hour Index")
    ax.set_ylabel("Hourly Rentals (cnt)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_actual_vs_predicted_series.png", dpi=200)
    plt.close(fig)


def _plot_actual_vs_predicted_scatter(y_test: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.scatter(y_test, y_pred, alpha=0.28, s=16, color="#1f6f8b", edgecolors="none")
    max_val = max(float(y_test.max()), float(y_pred.max()))
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.6, label="Ideal 1:1 Line")
    ax.set_title(f"Observed vs. Predicted Parity Plot ({model_name})")
    ax.set_xlabel("Observed Hourly Rentals")
    ax.set_ylabel("Predicted Hourly Rentals")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_actual_vs_predicted_scatter.png", dpi=200)
    plt.close(fig)


def _plot_residuals_and_hourly_mae(err_df: pd.DataFrame, hourly_err: pd.DataFrame, model_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].scatter(err_df["y_pred"], err_df["residual"], alpha=0.25, s=14, color="#2a9d8f", edgecolors="none")
    axes[0].axhline(0, color="#e63946", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residuals vs. Predicted Demand ({model_name})")
    axes[0].set_xlabel("Predicted Hourly Rentals")
    axes[0].set_ylabel("Residual (Observed - Predicted)")

    colors = ["#e07a5f" if h in [7, 8, 9, 16, 17, 18, 19] else "#1f6f8b" for h in hourly_err["hr"]]
    axes[1].bar(hourly_err["hr"], hourly_err["Test_MAE"], color=colors)
    axes[1].set_title("Held-Out Test MAE by Hour (Rush Hours Highlighted)")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Mean Absolute Error (Rentals)")
    axes[1].set_xticks(range(0, 24, 2))

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "10_residuals_and_hourly_mae.png", dpi=200)
    plt.close(fig)


def _plot_permutation_importance(perm_df: pd.DataFrame, model_name: str) -> None:
    top_df = perm_df.head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.barh(top_df["Feature"], top_df["MAE Increase Mean"], xerr=top_df["MAE Increase Std"], color="#1f6f8b")
    ax.set_title(f"Top Feature Importances via Permutation on Held-Out Test ({model_name})")
    ax.set_xlabel("Mean Increase in Test MAE When Feature is Shuffled")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "11_permutation_importance.png", dpi=200)
    plt.close(fig)


def _plot_cv_stability_and_learning_curve(
    best_pipeline: Pipeline,
    best_model_name: str,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    fold_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: 5-fold TimeSeriesSplit MAE across top models
    top_models = ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost"]
    sub_fold = fold_df[fold_df["Model"].isin(top_models)]
    sns.lineplot(data=sub_fold, x="Fold", y="MAE", hue="Model", marker="o", ax=axes[0])
    axes[0].set_title("5-Fold Chronological CV MAE Stability")
    axes[0].set_xlabel("Expanding TimeSeriesSplit Fold")
    axes[0].set_ylabel("Validation MAE (Rentals / Hour)")
    axes[0].set_xticks(range(1, CV_SPLITS + 1))

    # Right: Learning curve of selected model family inside development set
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS)
    train_sizes, train_scores, val_scores = learning_curve(
        best_pipeline,
        X_dev,
        y_dev,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        train_sizes=np.linspace(0.25, 1.0, 5),
        n_jobs=-1,
    )
    train_mae = -train_scores.mean(axis=1)
    val_mae = -val_scores.mean(axis=1)
    axes[1].plot(train_sizes, train_mae, "o-", color="#1f6f8b", label="Training MAE")
    axes[1].plot(train_sizes, val_mae, "s--", color="#e07a5f", label="CV Validation MAE")
    axes[1].set_title(f"Learning Curve ({best_model_name})")
    axes[1].set_xlabel("Development Training Rows")
    axes[1].set_ylabel("Mean Absolute Error")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "12_cv_stability_and_learning_curve.png", dpi=200)
    plt.close(fig)
