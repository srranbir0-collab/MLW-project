"""
Advanced Modeling & Efficiency Innovations (Project 6 Differentiators).

Implements four high-impact extensions beyond standard baselines:
  1. Target Transformation & Dual-Component Decomposition (Direct cnt vs log1p(cnt) vs casual+registered)
  2. Operational Forecasting Regimes (Regime A: Calendar+Weather vs Regime B: Causal Lagged Dispatch)
  3. Compute & Memory Efficiency Benchmark (Train Time, Inference Latency ms/1k, Serialized KB)
  4. Uncertainty Quantification via Quantile Regression (80% Prediction Intervals: P10-P90)
"""

from __future__ import annotations

import os
import tempfile
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

from src.config import FIGURES_DIR, OUTPUTS_DIR, RANDOM_STATE, TABLES_DIR, TRAIN_DEV_RATIO
from src.features import engineer_causal_lag_features
from src.models import get_candidate_estimators, make_model_pipeline
from src.tuning import compute_metrics

sns.set_theme(style="whitegrid", context="notebook")


def _xgb_base() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.055,
        subsample=0.88,
        colsample_bytree=0.92,
        reg_lambda=3.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def run_decomposition_and_regime_experiments(
    full_sorted_df: pd.DataFrame,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """
    Compare:
      - Direct XGBoost on cnt (Regime A)
      - Log-transformed XGBoost on log1p(cnt) (Regime A)
      - Decomposed XGBoost predicting log1p(casual) + log1p(registered) (Regime A)
      - Short-Term Operational Regime B (Causal Lags + Decomposed XGBoost)
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    feat_cols_a = list(X_dev.columns)

    # 1. Direct cnt (Regime A)
    direct_pipe = make_model_pipeline(_xgb_base(), feat_cols_a)
    direct_pipe.fit(X_dev, y_dev)
    pred_direct = np.maximum(0.0, direct_pipe.predict(X_test))
    m_direct = compute_metrics(y_test, pred_direct)

    # 2. Log1p(cnt) (Regime A)
    log_xgb = TransformedTargetRegressor(
        regressor=_xgb_base(), func=np.log1p, inverse_func=np.expm1
    )
    log_pipe = make_model_pipeline(log_xgb, feat_cols_a)
    log_pipe.fit(X_dev, y_dev)
    pred_log = np.maximum(0.0, log_pipe.predict(X_test))
    m_log = compute_metrics(y_test, pred_log)

    # 3. Decomposed casual + registered (Regime A)
    casual_pipe = make_model_pipeline(
        TransformedTargetRegressor(regressor=_xgb_base(), func=np.log1p, inverse_func=np.expm1),
        feat_cols_a,
    )
    reg_pipe = make_model_pipeline(
        TransformedTargetRegressor(regressor=_xgb_base(), func=np.log1p, inverse_func=np.expm1),
        feat_cols_a,
    )
    casual_pipe.fit(X_dev, dev_df["casual"].to_numpy(dtype=float))
    reg_pipe.fit(X_dev, dev_df["registered"].to_numpy(dtype=float))

    pred_casual = np.maximum(0.0, casual_pipe.predict(X_test))
    pred_reg = np.maximum(0.0, reg_pipe.predict(X_test))
    pred_decomp = pred_casual + pred_reg
    m_decomp = compute_metrics(y_test, pred_decomp)

    # Save decomposed Regime A pipelines for live dashboard & inference
    joblib.dump(
        {"casual": casual_pipe, "registered": reg_pipe},
        OUTPUTS_DIR / "decomposed_pipelines.joblib",
        compress=3,
    )

    # 4. Regime B: Causal Lagged Operational Dispatch (drop initial 24 warmup rows)
    full_lag_X = engineer_causal_lag_features(full_sorted_df)
    split_idx = int(len(full_sorted_df) * TRAIN_DEV_RATIO)

    valid_dev = slice(24, split_idx)  # exclude first 24h warmup in dev
    valid_test = slice(split_idx, len(full_sorted_df))

    X_dev_b = full_lag_X.iloc[valid_dev].reset_index(drop=True)
    y_dev_b_casual = full_sorted_df["casual"].iloc[valid_dev].to_numpy(dtype=float)
    y_dev_b_reg = full_sorted_df["registered"].iloc[valid_dev].to_numpy(dtype=float)

    X_test_b = full_lag_X.iloc[valid_test].reset_index(drop=True)
    y_test_b = full_sorted_df["cnt"].iloc[valid_test].to_numpy(dtype=float)

    feat_cols_b = list(X_dev_b.columns)
    b_casual_pipe = make_model_pipeline(
        TransformedTargetRegressor(regressor=_xgb_base(), func=np.log1p, inverse_func=np.expm1),
        feat_cols_b,
    )
    b_reg_pipe = make_model_pipeline(
        TransformedTargetRegressor(regressor=_xgb_base(), func=np.log1p, inverse_func=np.expm1),
        feat_cols_b,
    )
    b_casual_pipe.fit(X_dev_b, y_dev_b_casual)
    b_reg_pipe.fit(X_dev_b, y_dev_b_reg)

    joblib.dump(
        {"casual": b_casual_pipe, "registered": b_reg_pipe},
        OUTPUTS_DIR / "decomposed_regime_b.joblib",
        compress=3,
    )

    pred_b = np.maximum(0.0, b_casual_pipe.predict(X_test_b)) + np.maximum(
        0.0, b_reg_pipe.predict(X_test_b)
    )
    m_regime_b = compute_metrics(y_test_b, pred_b)

    # Export 2011 -> 2012 monthly ridership shift / drift table
    yr_mnth = (
        full_sorted_df.groupby(["yr", "mnth"], as_index=False)["cnt"]
        .mean()
        .pivot(index="mnth", columns="yr", values="cnt")
        .reset_index()
    )
    yr_mnth.columns = ["Month", "Mean_2011", "Mean_2012"]
    yr_mnth["YoY_Growth_Pct"] = ((yr_mnth["Mean_2012"] - yr_mnth["Mean_2011"]) / yr_mnth["Mean_2011"] * 100.0).round(1)
    yr_mnth["Mean_2011"] = yr_mnth["Mean_2011"].round(1)
    yr_mnth["Mean_2012"] = yr_mnth["Mean_2012"].round(1)
    yr_mnth.to_csv(TABLES_DIR / "drift_2011_vs_2012.csv", index=False)

    # Store Regime A & B test predictions on test_df for Time-Machine Replay
    replay_base = test_df[["dteday", "hr", "weekday", "workingday", "weathersit", "temp", "hum"]].copy()
    replay_base["actual_cnt"] = y_test.astype(int)
    replay_base["pred_regime_a"] = np.round(pred_decomp, 1)
    replay_base["pred_regime_b"] = np.round(pred_b, 1)
    replay_base.to_csv(TABLES_DIR / "test_replay_series.csv", index=False)

    comp_rows = [
        {"Strategy": "Regime A: Direct XGBoost (cnt)", **{k: round(v, 4) for k, v in m_direct.items()}},
        {"Strategy": "Regime A: Log-Target XGBoost (log1p)", **{k: round(v, 4) for k, v in m_log.items()}},
        {"Strategy": "Regime A: Decomposed (casual + registered)", **{k: round(v, 4) for k, v in m_decomp.items()}},
        {"Strategy": "Regime B: Operational Lags + Decomposed", **{k: round(v, 4) for k, v in m_regime_b.items()}},
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(TABLES_DIR / "decomposition_and_regime_comparison.csv", index=False)

    # Plot Figure 13
    _plot_decomposition_and_regimes(comp_df)

    return comp_df, {"casual_mae": compute_metrics(test_df["casual"].to_numpy(), pred_casual)["MAE"],
                     "registered_mae": compute_metrics(test_df["registered"].to_numpy(), pred_reg)["MAE"]}


def run_efficiency_benchmark(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """
    Benchmark accuracy vs. compute efficiency:
      - Training time (s)
      - Inference latency (ms per 1,000 records, averaged over 10 runs)
      - Serialized model size (KB)
    """
    feature_cols = list(X_dev.columns)
    estimators = get_candidate_estimators()

    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, est in estimators.items():
            pipe = make_model_pipeline(est, feature_cols)
            t0 = time.perf_counter()
            pipe.fit(X_dev, y_dev)
            train_sec = time.perf_counter() - t0

            # Measure inference latency across 10 repeats
            lat_samples = []
            preds = None
            for _ in range(10):
                t1 = time.perf_counter()
                preds = np.maximum(0.0, pipe.predict(X_test))
                lat_samples.append((time.perf_counter() - t1) * 1000.0 / (len(X_test) / 1000.0))
            ms_per_1k = float(np.median(lat_samples))

            tmp_path = os.path.join(tmpdir, f"{name}.joblib")
            joblib.dump(pipe, tmp_path, compress=3)
            size_kb = os.path.getsize(tmp_path) / 1024.0

            m = compute_metrics(y_test, preds)
            rows.append(
                {
                    "Model": name,
                    "Test MAE": round(m["MAE"], 4),
                    "Test R2": round(m["R2"], 4),
                    "Train Time (s)": round(train_sec, 3),
                    "Inference Latency (ms/1k)": round(ms_per_1k, 3),
                    "Model Size (KB)": round(size_kb, 1),
                }
            )

    eff_df = pd.DataFrame(rows).sort_values("Test MAE").reset_index(drop=True)
    eff_df.to_csv(TABLES_DIR / "efficiency_benchmark.csv", index=False)
    _plot_efficiency_pareto(eff_df)
    return eff_df


def run_uncertainty_quantification(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """
    Train quantile HistGradientBoosting models (P10, P50, P90) and apply
    Conformalized Quantile Regression (CQR) calibration on the latest 20% of
    development data to produce calibrated 80% prediction intervals.
    """
    feature_cols = list(X_dev.columns)
    quantiles = {"p10": 0.10, "p50": 0.50, "p90": 0.90}

    # Chronological split inside dev for CQR calibration (never touches test)
    cal_split = int(len(X_dev) * 0.80)
    X_sub, y_sub = X_dev.iloc[:cal_split], y_dev[:cal_split]
    X_cal, y_cal = X_dev.iloc[cal_split:], y_dev[cal_split:]

    cal_preds = {}
    for key in ("p10", "p90"):
        est = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantiles[key],
            max_iter=300,
            max_depth=7,
            learning_rate=0.06,
            random_state=RANDOM_STATE,
        )
        pipe = make_model_pipeline(est, feature_cols)
        pipe.fit(X_sub, y_sub)
        cal_preds[key] = np.maximum(0.0, pipe.predict(X_cal))

    scores = np.maximum(cal_preds["p10"] - y_cal, y_cal - cal_preds["p90"])
    n_cal = len(scores)
    q_level = min(1.0, 0.80 * (1.0 + 1.0 / n_cal))
    q_hat = float(np.quantile(scores, q_level))

    # Refit final quantile models on full development data
    q_pipes = {"q_hat": q_hat}
    q_preds = {}
    for key, q in quantiles.items():
        est = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=300,
            max_depth=7,
            learning_rate=0.06,
            random_state=RANDOM_STATE,
        )
        pipe = make_model_pipeline(est, feature_cols)
        pipe.fit(X_dev, y_dev)
        q_pipes[key] = pipe
        q_preds[key] = np.maximum(0.0, pipe.predict(X_test))

    joblib.dump(q_pipes, OUTPUTS_DIR / "quantile_pipelines.joblib", compress=3)

    p50 = q_preds["p50"]
    raw_p10 = np.minimum(q_preds["p10"], p50)
    raw_p90 = np.maximum(q_preds["p90"], p50)
    raw_cov = float(np.mean((y_test >= raw_p10) & (y_test <= raw_p90)) * 100.0)
    raw_width = float(np.mean(raw_p90 - raw_p10))

    cqr_p10 = np.maximum(0.0, raw_p10 - q_hat)
    cqr_p90 = np.maximum(p50, raw_p90 + q_hat)
    cqr_cov = float(np.mean((y_test >= cqr_p10) & (y_test <= cqr_p90)) * 100.0)
    cqr_width = float(np.mean(cqr_p90 - cqr_p10))

    m_p50 = compute_metrics(y_test, p50)
    uq_df = pd.DataFrame(
        [
            {
                "Method": "Raw Quantile (P10 - P90)",
                "Empirical Coverage (%)": round(raw_cov, 2),
                "Mean Interval Width (Bikes)": round(raw_width, 2),
                "Median (P50) MAE": round(m_p50["MAE"], 4),
                "Median (P50) R2": round(m_p50["R2"], 4),
            },
            {
                "Method": f"Conformalized CQR (q_hat={q_hat:.1f})",
                "Empirical Coverage (%)": round(cqr_cov, 2),
                "Mean Interval Width (Bikes)": round(cqr_width, 2),
                "Median (P50) MAE": round(m_p50["MAE"], 4),
                "Median (P50) R2": round(m_p50["R2"], 4),
            },
        ]
    )
    uq_df.to_csv(TABLES_DIR / "uncertainty_coverage.csv", index=False)
    _plot_prediction_intervals(y_test, cqr_p10, p50, cqr_p90, cqr_cov)

    # Attach CQR bounds to test_replay_series.csv if already generated
    replay_path = TABLES_DIR / "test_replay_series.csv"
    if replay_path.exists():
        replay_df = pd.read_csv(replay_path)
        replay_df["p10_cqr"] = np.round(cqr_p10, 1)
        replay_df["p90_cqr"] = np.round(cqr_p90, 1)
        replay_df.to_csv(replay_path, index=False)

    return uq_df


def _plot_decomposition_and_regimes(comp_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    short_labels = [
        "Direct XGBoost\n(Regime A)",
        "Log1p XGBoost\n(Regime A)",
        "Decomposed\ncasual+registered",
        "Operational Lags\n(Regime B)",
    ]
    plot_df = comp_df.copy()
    plot_df["Label"] = short_labels

    sns.barplot(data=plot_df, x="Label", y="MAE", hue="Label", palette="crest", legend=False, ax=axes[0])
    for patch in axes[0].patches:
        h = patch.get_height()
        axes[0].text(patch.get_x() + patch.get_width() / 2, h + 0.8, f"{h:.2f}", ha="center", fontsize=9)
    axes[0].set_title("Strategy Progression: Held-Out Test MAE (Lower is Better)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("MAE (Rentals / Hour)")

    sns.barplot(data=plot_df, x="Label", y="R2", hue="Label", palette="viridis", legend=False, ax=axes[1])
    for patch in axes[1].patches:
        h = patch.get_height()
        axes[1].text(patch.get_x() + patch.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", fontsize=9)
    axes[1].set_title("Strategy Progression: Held-Out Test R² (Higher is Better)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("R² Score")
    axes[1].set_ylim(0.85, 1.0)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "13_decomposition_and_regime_comparison.png", dpi=200)
    plt.close(fig)


def _plot_efficiency_pareto(eff_df: pd.DataFrame) -> None:
    sub = eff_df[eff_df["Model"] != "Mean Baseline"].copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    sizes = np.clip(sub["Model Size (KB)"] * 0.25, 45, 900)
    scatter = ax.scatter(
        sub["Inference Latency (ms/1k)"],
        sub["Test MAE"],
        s=sizes,
        c=sub["Train Time (s)"],
        cmap="viridis_r",
        alpha=0.82,
        edgecolors="#222222",
        linewidth=1.0,
    )
    offsets = {
        "Linear Regression": (8, -14),
        "Ridge Regression": (10, 4),
        "Decision Tree": (-8, -22),
        "Neural Network (MLP)": (8, 4),
        "Gradient Boosting": (8, 4),
        "XGBoost": (8, -6),
        "HistGradientBoosting": (8, 4),
        "Random Forest": (-88, 18),
    }
    for _, row in sub.iterrows():
        dx, dy = offsets.get(row["Model"], (6, 4))
        ax.annotate(
            f"{row['Model']}\n({row['Model Size (KB)']:.0f} KB)",
            (row["Inference Latency (ms/1k)"], row["Test MAE"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    ax.set_xlim(0, sub["Inference Latency (ms/1k)"].max() * 1.15)
    ax.set_ylim(sub["Test MAE"].min() - 4, sub["Test MAE"].max() + 8)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Training Time (seconds)")
    ax.set_title("Accuracy vs. Inference Efficiency Pareto Frontier (Bubble = Model Size)")
    ax.set_xlabel("Inference Latency (ms per 1,000 predictions — lower is faster)")
    ax.set_ylabel("Held-Out Test MAE (Rentals / Hour — lower is better)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "14_efficiency_pareto.png", dpi=200)
    plt.close(fig)


def _plot_prediction_intervals(
    y_test: np.ndarray, p10: np.ndarray, p50: np.ndarray, p90: np.ndarray, coverage_pct: float
) -> None:
    w = slice(0, min(120, len(y_test)))
    x = np.arange(120)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.fill_between(x, p10[w], p90[w], color="#a8dadc", alpha=0.55, label=f"80% Prediction Interval (Empirical: {coverage_pct:.1f}%)")
    ax.plot(x, y_test[w], color="#1d3557", linewidth=1.7, label="Observed Rentals (cnt)")
    ax.plot(x, p50[w], color="#e63946", linestyle="--", linewidth=1.4, label="Median Forecast (P50)")
    ax.set_title("Uncertainty-Aware Hourly Demand Forecast (First 120 Held-Out Hours)")
    ax.set_xlabel("Consecutive Test Hour Index")
    ax.set_ylabel("Hourly Rentals (cnt)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "15_prediction_intervals_ribbon.png", dpi=200)
    plt.close(fig)
