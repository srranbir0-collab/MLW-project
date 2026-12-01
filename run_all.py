"""
Master Reproducible Execution Script - CSE 2793 (MLW 1) Project 6.

Runs the complete pipeline end-to-end:
  1. Chronological data loading & EDA (Member 1)
  2. Leakage-safe preprocessing & feature engineering (Member 2)
  3. 5-fold TimeSeriesSplit CV & hyperparameter tuning (Member 3)
  4. Held-out test evaluation (MAE, MSE, RMSE, R^2), ablation, & diagnostics (Member 4)
  5. Advanced differentiators: Decomposed casual+registered, Regime B causal lags,
     Efficiency Pareto benchmark, and 80% Quantile Prediction Intervals.

All console output is tee-logged to outputs/execution_log.txt for Appendix B.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")

from src.advanced_modeling import (
    run_decomposition_and_regime_experiments,
    run_efficiency_benchmark,
    run_uncertainty_quantification,
)
from src.config import DATA_PATH, LOG_PATH, OUTPUTS_DIR, TABLES_DIR
from src.eda import run_eda
from src.evaluation import (
    evaluate_all_models_on_test,
    run_diagnostics_and_plots,
    run_feature_ablation,
)
from src.features import get_engineered_feature_catalog
from src.preprocessing import (
    export_preprocessing_artifacts,
    load_chronological_dataset,
    prepare_feature_matrices,
    split_chronological,
)
from src.tuning import run_hyperparameter_tuning, run_timeseries_cv_benchmark


class _TeeStream:
    """Mirror stdout writes to both console and execution_log.txt."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for s in self.streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()
    with open(LOG_PATH, "w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = _TeeStream(original_stdout, log_file)
        try:
            print("=" * 74)
            print("CSE 2793 (MLW 1) | Project 6: SmartRide Bike Rental Demand Framework")
            print(f"Run started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("=" * 74)

            # Stage 1: Load & EDA (Member 1)
            print("\n[Stage 1/5] Loading chronological UCI dataset & running EDA...")
            df = load_chronological_dataset(DATA_PATH)
            eda_info = run_eda(df, DATA_PATH)
            print(
                f"Loaded {eda_info['n_rows']} rows x {eda_info['n_cols']} cols | "
                f"cnt mean={eda_info['cnt_mean']:.2f}, median={eda_info['cnt_median']:.1f}, "
                f"mode={eda_info['cnt_mode']:.0f}, std={eda_info['cnt_std']:.2f}, "
                f"var={eda_info['cnt_var']:.2f}"
            )

            # Stage 2: Split, Feature Engineering & Preprocessing (Member 2)
            print("\n[Stage 2/5] Splitting chronologically & engineering leak-free features...")
            dev_df, test_df = split_chronological(df)
            print(
                f"Development window: {len(dev_df)} rows ({dev_df['dteday'].min()} to {dev_df['dteday'].max()})"
            )
            print(
                f"Held-out test window: {len(test_df)} rows ({test_df['dteday'].min()} to {test_df['dteday'].max()})"
            )
            X_dev, y_dev, X_test, y_test, X_dev_raw, _ = prepare_feature_matrices(dev_df, test_df)
            get_engineered_feature_catalog().to_csv(
                TABLES_DIR / "engineered_feature_catalog.csv", index=False
            )
            export_preprocessing_artifacts(X_dev, y_dev)
            print(f"Engineered {X_dev.shape[1]} Regime-A predictors prior to OneHotEncoding.")

            # Stage 3: 5-Fold TimeSeriesSplit CV & Tuning (Member 3)
            print("\n[Stage 3/5] Running 5-fold TimeSeriesSplit benchmark & hyperparameter search...")
            cv_summary_df, fold_df = run_timeseries_cv_benchmark(X_dev, y_dev)
            print("\n--- 5-Fold Chronological CV Summary (Development Data Only) ---")
            print(cv_summary_df.to_string(index=False))

            tuning_out = run_hyperparameter_tuning(X_dev, y_dev)
            print("\n--- Hyperparameter Search Summary ---")
            print(f"Decision Tree GridSearch Best Params : {tuning_out['best_dt_params']}")
            print(f"XGBoost RandomSearch Best Params     : {tuning_out['best_xgb_params']}")

            # Stage 4: Final Held-Out Test Evaluation, Ablation & Plots (Member 4)
            print("\n[Stage 4/5] Evaluating baseline-to-ensemble models on held-out test window...")
            results_df, best_model_name, best_pipeline, y_test_pred = evaluate_all_models_on_test(
                X_dev,
                y_dev,
                X_test,
                y_test,
                best_xgb_params=tuning_out["best_xgb_params"],
                cv_summary_df=cv_summary_df,
            )
            print("\n--- Final Model Performance Comparison ---")
            print(results_df.to_string(index=False))
            print(f"\nSelected Base Winner (via CV Mean MAE): {best_model_name}")

            ablation_df = run_feature_ablation(
                X_dev_raw=X_dev_raw,
                X_dev_eng=X_dev,
                y_dev=y_dev,
                best_xgb_params=tuning_out["best_xgb_params"],
            )
            print("\n--- Feature Engineering & Selection Ablation (5-Fold CV) ---")
            print(ablation_df.to_string(index=False))

            perm_df = run_diagnostics_and_plots(
                best_model_name=best_model_name,
                best_pipeline=best_pipeline,
                X_dev=X_dev,
                y_dev=y_dev,
                X_test=X_test,
                y_test=y_test,
                test_df=test_df,
                y_test_pred=y_test_pred,
                results_df=results_df,
                fold_df=fold_df,
            )
            print("\n--- Top 8 Predictors (Permutation Importance on Held-Out Test) ---")
            print(perm_df.head(8).to_string(index=False))

            # Stage 5: Advanced Modeling, Efficiency & Uncertainty Quantification
            print("\n[Stage 5/5] Running decomposed, lagged-regime, efficiency & quantile extensions...")
            comp_df, sub_maes = run_decomposition_and_regime_experiments(
                df, X_dev, y_dev, X_test, y_test, dev_df, test_df
            )
            print("\n--- Strategy Progression: Direct vs Log vs Decomposed vs Operational Lags ---")
            print(comp_df.to_string(index=False))
            print(
                f"Decomposed sub-model MAEs -> casual: {sub_maes['casual_mae']:.2f}, "
                f"registered: {sub_maes['registered_mae']:.2f}"
            )

            eff_df = run_efficiency_benchmark(X_dev, y_dev, X_test, y_test)
            print("\n--- Accuracy vs. Compute & Memory Efficiency Benchmark ---")
            print(eff_df.to_string(index=False))

            uq_df = run_uncertainty_quantification(X_dev, y_dev, X_test, y_test)
            print("\n--- Uncertainty Quantification (80% Quantile Prediction Intervals) ---")
            print(uq_df.to_string(index=False))

            elapsed = time.perf_counter() - start_time
            print(f"\nCompleted successfully in {elapsed:.2f}s.")
            print("Saved tables  -> outputs/tables/")
            print("Saved figures -> outputs/figures/ (15 figures)")
            print("Saved models  -> outputs/best_model_pipeline.joblib, decomposed_pipelines.joblib, quantile_pipelines.joblib")
            print("=" * 74)
        finally:
            sys.stdout = original_stdout


if __name__ == "__main__":
    main()
