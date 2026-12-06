"""
SmartRide Glassmorphism ML Studio & Presentation Hub (FastAPI + Uvicorn).

Full-featured 4-person presentation & live ML workbench:
  - Dedicated Glassmorphism Landing Hub (00) + Keyboard Presenter Mode (ArrowLeft/Right)
    + Collapsible Speaker Cue Bar per stage
  - Page 01: Data Audit, Leakage Guard & Feature Engineering
  - Page 02: 3-Pane Visual ML Studio + Live Simulator with:
      * Regime A (Planning) vs Regime B (1h-Ahead Causal Lags) toggle
      * Local TreeSHAP Waterfall (XGBoost pred_contribs=True)
      * Fleet Capacity & Shortage Risk Alert Calculator
      * Batch CSV Scoring upload/download (/api/predict_csv)
  - Page 03: Benchmarks, Efficiency, Ablation, CQR, Historical Time-Machine Replay
    (including Hurricane Sandy 2012-10-29), Interactive 7x24 Error Heatmap,
    and 2011 -> 2012 Distribution-Shift Inspector
  - Page 04: 15-Figure Explorer, 4-Member Ownership Cards & Examiner Viva Q&A

Run with:
    python app.py
"""

from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import uvicorn
import xgboost as xgb
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import FIGURES_DIR, OUTPUTS_DIR, PROJECT_ROOT, TABLES_DIR, WEEKDAY_LABELS
from src.features import RAW_PREDICTOR_COLS, engineer_features

CODE_MODULES: dict[str, dict] = {
    "run_all": {
        "file": "run_all.py",
        "owner": "All 4 Members",
        "role": "End-to-End Orchestrator",
        "stage": "Orchestration",
        "viva_note": "Single entry point running all 5 ML stages deterministically (seed=42) and tee-logging console metrics to outputs/execution_log.txt.",
        "highlights": [
            {"fn": "_TeeStream", "desc": "Mirrors stdout to both console and execution_log.txt for reproducibility."},
            {"fn": "main()", "desc": "Sequences Stage 1 EDA -> Stage 2 Features -> Stage 3 CV/Tuning -> Stage 4 Eval -> Stage 5 Advanced."},
        ],
    },
    "config": {
        "file": "src/config.py",
        "owner": "Swattik & Priti",
        "role": "Central Paths & Leakage Rules",
        "stage": "Stage 01",
        "viva_note": "Centralizes RANDOM_STATE=42, TRAIN_DEV_RATIO=0.80, CV_SPLITS=5, and LEAKAGE_AND_ID_COLS so no module hardcodes paths or drops inconsistently.",
        "highlights": [
            {"fn": "LEAKAGE_AND_ID_COLS", "desc": "Explicitly blocks instant, dteday, casual, and registered from direct model features."},
            {"fn": "TRAIN_DEV_RATIO", "desc": "Fixes the strict 80% chronological dev / 20% future held-out test split."},
        ],
    },
    "eda": {
        "file": "src/eda.py",
        "owner": "Swattik Bhattacharjee (25E102B55)",
        "role": "Member 1 · Data Audit & EDA",
        "stage": "Stage 01",
        "viva_note": "Hashes hour.csv (SHA-256), audits missing/duplicate values + IQR outliers, computes mean/median/mode/variance, and generates Figures 01-06.",
        "highlights": [
            {"fn": "_sha256_file()", "desc": "Cryptographic checksum proving dataset immutability in dataset_summary.csv."},
            {"fn": "run_eda()", "desc": "Outputs attribute_schema.csv (dtypes), target_statistics.csv (mode=5, var=32901.46), and 6 plots."},
        ],
    },
    "preprocessing": {
        "file": "src/preprocessing.py",
        "owner": "Priti Pragya Pradhan (25E116D30)",
        "role": "Member 2 · Leak-Free Splitting",
        "stage": "Stage 01",
        "viva_note": "Guarantees strict chronological ordering before slicing and isolates StandardScaler + OneHotEncoder inside fold-local ColumnTransformers.",
        "highlights": [
            {"fn": "split_chronological()", "desc": "Slices first 80% dev and last 20% future test without random shuffling."},
            {"fn": "build_preprocessor()", "desc": "Applies StandardScaler to numerics and OneHotEncoder to time_period strictly on .fit() data."},
        ],
    },
    "features": {
        "file": "src/features.py",
        "owner": "Priti Pragya Pradhan (25E116D30)",
        "role": "Member 2 · Feature Engineering",
        "stage": "Stage 01",
        "viva_note": "Engineers 24 Regime A predictors (sin/cos wrap-around, rush hour, thermal interactions) and 6 strictly past (>=1h) causal lags for Regime B.",
        "highlights": [
            {"fn": "engineer_features()", "desc": "Builds hr_sin/cos, weekday_sin/cos, mnth_sin/cos, is_rush_hour, and weather interactions."},
            {"fn": "engineer_causal_lag_features()", "desc": "Applies cnt.shift(1), shift(2), shift(24), and shifted rolling stats with zero future leakage."},
        ],
    },
    "models": {
        "file": "src/models.py",
        "owner": "Pratyush Biswal (25E102B91)",
        "role": "Member 3 · Model Progression",
        "stage": "Stage 02",
        "viva_note": "Defines all 10 estimators from Dummy Mean & Linear/Ridge baselines through Decision Tree, RF, GBR, XGBoost, HistGB, Voting Ensemble, and MLP.",
        "highlights": [
            {"fn": "get_candidate_estimators()", "desc": "Returns baseline, bagging, boosting, ensemble, and neural network regressors with fixed seeds."},
            {"fn": "make_model_pipeline()", "desc": "Couples ColumnTransformer + estimator cleanly inside sklearn Pipeline to prevent leakage."},
        ],
    },
    "tuning": {
        "file": "src/tuning.py",
        "owner": "Pratyush Biswal (25E102B91)",
        "role": "Member 3 · TimeSeries CV & Search",
        "stage": "Stage 02",
        "viva_note": "Runs 5-fold expanding TimeSeriesSplit CV inside dev data, plus Decision Tree GridSearchCV and XGBoost RandomizedSearchCV without seeing test rows.",
        "highlights": [
            {"fn": "run_timeseries_cv_benchmark()", "desc": "Evaluates all 10 models on expanding past->future windows, logging CV fold stability."},
            {"fn": "run_hyperparameter_tuning()", "desc": "Tunes DT (12 candidates) and XGBoost (12 random configs) using neg_mean_absolute_error."},
        ],
    },
    "advanced": {
        "file": "src/advanced_modeling.py",
        "owner": "Pratyush & Soumyajyoti",
        "role": "Regime B, Pareto & Conformal CQR",
        "stage": "Stage 02 / 03",
        "viva_note": "Implements target decomposition (log1p(casual)+log1p(registered)), Regime B (R2 0.9474), latency/KB Pareto benchmark, and CQR prediction intervals.",
        "highlights": [
            {"fn": "run_decomposition_and_regime_experiments()", "desc": "Saves Regime A/B joblib pipelines + test_replay_series.csv + 2011->2012 drift stats."},
            {"fn": "run_uncertainty_quantification()", "desc": "Computes CQR calibration offset q_hat=9.1 on latest 20% of dev data, raising coverage to 71.49%."},
        ],
    },
    "evaluation": {
        "file": "src/evaluation.py",
        "owner": "Soumyajyoti Ranbir (25E118A71)",
        "role": "Member 4 · Test Eval & Diagnostics",
        "stage": "Stage 03 / 04",
        "viva_note": "Selects winner strictly by CV Mean MAE (Ensemble XGB+HistGB), runs SelectKBest ablation (proving why k=12 loses), and writes 7x24 error heatmap + Figures 07-12.",
        "highlights": [
            {"fn": "evaluate_all_models_on_test()", "desc": "Single-pass held-out test evaluation selecting final winner strictly from CV Mean MAE."},
            {"fn": "run_feature_ablation()", "desc": "Proves full 24 engineered features beat raw predictors and linear SelectKBest pruning."},
        ],
    },
    "app": {
        "file": "app.py",
        "owner": "Soumyajyoti Ranbir (25E118A71)",
        "role": "FastAPI Backend & Glass Studio",
        "stage": "Stage 02 / 05",
        "viva_note": "Serves live Regime A/B inference, XGBoost TreeSHAP (pred_contribs=True) attributions, Fleet Shortage Alerts, Batch CSV scoring, and Time-Machine Replay.",
        "highlights": [
            {"fn": "_compute_local_contribs()", "desc": "Extracts exact XGBoost TreeSHAP per-feature contributions scaled into bikes/hr."},
            {"fn": "predict_csv() / get_historical_replay()", "desc": "Powers batch CSV upload/download and real Hurricane Sandy (2012-10-29) replay."},
        ],
    },
    "predict": {
        "file": "predict.py",
        "owner": "Soumyajyoti Ranbir (25E118A71)",
        "role": "CLI Inference Demo",
        "stage": "Verification",
        "viva_note": "Standalone command-line demo loading saved joblib pipelines to score commute, late-night, and leisure scenarios with 80% CQR intervals.",
        "highlights": [
            {"fn": "main()", "desc": "Loads decomposed_pipelines.joblib + quantile_pipelines.joblib for repeatable CLI scoring."},
        ],
    },
    "tests": {
        "file": "tests/test_smartride.py",
        "owner": "Soumyajyoti Ranbir (25E118A71)",
        "role": "Automated Regression Suite",
        "stage": "Verification",
        "viva_note": "Verifies chronological ordering, bounded sin/cos encodings, strict causal shift(1) lags, zero leakage columns, and all FastAPI JSON/CSV endpoints.",
        "highlights": [
            {"fn": "test_causal_lag_features_shift_strictly_past()", "desc": "Confirms modifying row t never alters row t lag features (zero look-ahead bug)."},
            {"fn": "test_fastapi_endpoints()", "desc": "Tests /, /api/predict (Regimes A/B + SHAP), /api/day_curve, /api/replay, CSV, and /api/code."},
        ],
    },
}


class CachedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        resp = await super().get_response(path, scope)
        if resp.status_code == 200:
            resp.headers["Cache-Control"] = "public, max-age=3600"
        return resp


app = FastAPI(title="SmartRide — Glassmorphism ML Studio")
app.add_middleware(GZipMiddleware, minimum_size=800)
if FIGURES_DIR.exists():
    app.mount("/figures", CachedStaticFiles(directory=str(FIGURES_DIR)), name="figures")


@lru_cache(maxsize=32)
def _load_code_module_cached(module_key: str) -> dict:
    meta = CODE_MODULES.get(module_key)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Unknown code module '{module_key}'.")
    target_path = (PROJECT_ROOT / meta["file"]).resolve()
    if not target_path.exists() or target_path.parent not in {PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "tests"}:
        raise HTTPException(status_code=404, detail="Module file unavailable.")
    source_lines = target_path.read_text(encoding="utf-8").splitlines()
    return {
        "key": module_key,
        "file": meta["file"],
        "owner": meta["owner"],
        "role": meta["role"],
        "stage": meta["stage"],
        "viva_note": meta["viva_note"],
        "highlights": meta["highlights"],
        "line_count": len(source_lines),
        "code": "\n".join(source_lines),
    }


@app.get("/api/code/{module_key}")
def get_code_module(module_key: str):
    """Return cached repository source code and viva notes for an allowlisted module."""
    return _load_code_module_cached(module_key)


@app.get("/health")
def health_check():
    """Lightweight health endpoint for cloud readiness checks."""
    return {"status": "ok", "regime_b_loaded": DECOMP_B is not None}


DECOMP_A = joblib.load(OUTPUTS_DIR / "decomposed_pipelines.joblib")
DECOMP_B_PATH = OUTPUTS_DIR / "decomposed_regime_b.joblib"
DECOMP_B = joblib.load(DECOMP_B_PATH) if DECOMP_B_PATH.exists() else None
UQ = joblib.load(OUTPUTS_DIR / "quantile_pipelines.joblib")


def _extract_decomp_bundle(pipes: dict) -> dict:
    prep = pipes["casual"].named_steps["preprocessor"]
    scaler = prep.named_transformers_["num"]
    cats = list(prep.named_transformers_["cat"].categories_[0])
    cat_index = {c: i for i, c in enumerate(cats)}
    clean_names = []
    for raw in prep.get_feature_names_out():
        c = raw.replace("num__", "").replace("cat__", "")
        clean_names.append("time_period" if c.startswith("time_period_") else c)
    return {
        "mean": scaler.mean_.astype(np.float64),
        "scale": scaler.scale_.astype(np.float64),
        "cat_index": cat_index,
        "n_cats": len(cats),
        "clean_names": clean_names,
        "boosters": {
            "casual": pipes["casual"].named_steps["model"].regressor_.get_booster(),
            "registered": pipes["registered"].named_steps["model"].regressor_.get_booster(),
        },
    }


_BUNDLE_A = _extract_decomp_bundle(DECOMP_A)
_BUNDLE_B = _extract_decomp_bundle(DECOMP_B) if DECOMP_B is not None else None
_UQ_MODELS = {
    "p10": UQ["p10"].named_steps["model"],
    "p90": UQ["p90"].named_steps["model"],
    "q_hat": float(UQ.get("q_hat", 0.0)),
}


def _build_replay_cache() -> tuple[dict[str, dict], tuple[str, str]]:
    replay_path = TABLES_DIR / "test_replay_series.csv"
    if not replay_path.exists():
        return {}, ("", "")
    df = pd.read_csv(replay_path)
    dates = sorted(df["dteday"].unique().tolist())
    cache: dict[str, dict] = {}
    has_p10 = "p10_cqr" in df.columns
    has_p90 = "p90_cqr" in df.columns
    for d, sub in df.groupby("dteday", sort=False):
        sub_s = sub.sort_values("hr")
        actual = sub_s["actual_cnt"].to_numpy()
        reg_a = sub_s["pred_regime_a"].to_numpy()
        reg_b = sub_s["pred_regime_b"].to_numpy()
        cache[str(d)] = {
            "date": str(d),
            "hours": sub_s["hr"].astype(int).tolist(),
            "actual": actual.astype(int).tolist(),
            "regime_a": np.round(reg_a, 1).tolist(),
            "regime_b": np.round(reg_b, 1).tolist(),
            "p10": np.round(sub_s["p10_cqr"].to_numpy(), 1).tolist() if has_p10 else [],
            "p90": np.round(sub_s["p90_cqr"].to_numpy(), 1).tolist() if has_p90 else [],
            "mae_a": round(float(np.mean(np.abs(actual - reg_a))), 2),
            "mae_b": round(float(np.mean(np.abs(actual - reg_b))), 2),
        }
    return cache, (dates[0], dates[-1])


_REPLAY_BY_DATE, _REPLAY_RANGE = _build_replay_cache()
_SAMPLE_CSV_BYTES = pd.DataFrame(
    [
        {"season": 3, "yr": 1, "mnth": 9, "hr": 8, "holiday": 0, "weekday": 2, "workingday": 1, "weathersit": 1, "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.15},
        {"season": 3, "yr": 1, "mnth": 9, "hr": 12, "holiday": 0, "weekday": 2, "workingday": 1, "weathersit": 1, "temp": 0.72, "atemp": 0.68, "hum": 0.45, "windspeed": 0.18},
        {"season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0, "weekday": 2, "workingday": 1, "weathersit": 2, "temp": 0.68, "atemp": 0.65, "hum": 0.58, "windspeed": 0.22},
        {"season": 3, "yr": 1, "mnth": 9, "hr": 22, "holiday": 0, "weekday": 2, "workingday": 1, "weathersit": 1, "temp": 0.56, "atemp": 0.54, "hum": 0.65, "windspeed": 0.12},
        {"season": 3, "yr": 1, "mnth": 9, "hr": 14, "holiday": 0, "weekday": 6, "workingday": 0, "weathersit": 1, "temp": 0.76, "atemp": 0.72, "hum": 0.48, "windspeed": 0.16},
    ]
).to_csv(index=False).encode("utf-8")


class PredictRequest(BaseModel):
    season: int = 3
    yr: int = 1
    mnth: int = 9
    hr: int = 8
    holiday: int = 0
    weekday: int = 2
    workingday: int = 1
    weathersit: int = 1
    temp_c: float = 25.0
    hum_pct: float = 55.0
    wind_kmh: float = 12.0
    regime: str = "A"
    lag_1h: float = 220.0
    lag_2h: float = 195.0
    lag_24h: float = 410.0
    fleet_capacity: int = 500


_RUSH_HOURS = {7, 8, 9, 16, 17, 18, 19}


def _time_period_str(hour: int) -> str:
    if 6 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 16:
        return "afternoon"
    if 17 <= hour <= 20:
        return "evening"
    return "night"


def _build_transformed_matrices(req: PredictRequest, hours: list[int], use_b: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact preprocessed feature matrices for Regime A (27 cols) and optional Regime B (33 cols)
    in vectorized NumPy without DataFrame / ColumnTransformer allocation overhead.
    """
    n = len(hours)
    hr_arr = np.asarray(hours, dtype=np.float64)
    workingday = 0.0 if req.holiday == 1 else float(req.workingday)
    temp_norm = float(np.clip(req.temp_c / 41.0, 0.0, 1.0))
    hum_norm = float(np.clip(req.hum_pct / 100.0, 0.0, 1.0))
    wind_norm = float(np.clip(req.wind_kmh / 67.0, 0.0, 1.0))

    hr_ang = (2.0 * np.pi / 24.0) * hr_arr
    wd_ang = (2.0 * np.pi / 7.0) * float(req.weekday)
    mn_ang = (2.0 * np.pi / 12.0) * float(req.mnth - 1)

    num_a = np.empty((n, 23), dtype=np.float64)
    num_a[:, 0] = float(req.season)
    num_a[:, 1] = float(req.yr)
    num_a[:, 2] = float(req.mnth)
    num_a[:, 3] = hr_arr
    num_a[:, 4] = float(req.holiday)
    num_a[:, 5] = float(req.weekday)
    num_a[:, 6] = workingday
    num_a[:, 7] = float(req.weathersit)
    num_a[:, 8] = temp_norm
    num_a[:, 9] = temp_norm
    num_a[:, 10] = hum_norm
    num_a[:, 11] = wind_norm
    num_a[:, 12] = np.sin(hr_ang)
    num_a[:, 13] = np.cos(hr_ang)
    num_a[:, 14] = float(np.sin(wd_ang))
    num_a[:, 15] = float(np.cos(wd_ang))
    num_a[:, 16] = float(np.sin(mn_ang))
    num_a[:, 17] = float(np.cos(mn_ang))
    num_a[:, 18] = 1.0 if req.weekday in (0, 6) else 0.0
    if workingday == 1.0:
        num_a[:, 19] = np.array([1.0 if h in _RUSH_HOURS else 0.0 for h in hours], dtype=np.float64)
    else:
        num_a[:, 19] = 0.0
    num_a[:, 20] = temp_norm * hum_norm
    num_a[:, 21] = temp_norm * wind_norm
    num_a[:, 22] = 0.0  # temp - atemp

    ohe = np.zeros((n, _BUNDLE_A["n_cats"]), dtype=np.float64)
    cat_idx = _BUNDLE_A["cat_index"]
    for i, h in enumerate(hours):
        col_i = cat_idx.get(_time_period_str(h))
        if col_i is not None:
            ohe[i, col_i] = 1.0

    X_a_np = np.hstack([(num_a - _BUNDLE_A["mean"]) / _BUNDLE_A["scale"], ohe])
    if not use_b or _BUNDLE_B is None:
        return X_a_np, X_a_np

    roll_vals = (float(req.lag_1h), float(req.lag_2h), float(req.lag_24h))
    num_b = np.empty((n, 29), dtype=np.float64)
    num_b[:, :23] = num_a
    num_b[:, 23] = float(req.lag_1h)
    num_b[:, 24] = float(req.lag_2h)
    num_b[:, 25] = float(req.lag_24h)
    num_b[:, 26] = float(np.mean(roll_vals))
    num_b[:, 27] = float(np.std(roll_vals, ddof=1))
    num_b[:, 28] = float(req.lag_24h)
    X_b_np = np.hstack([(num_b - _BUNDLE_B["mean"]) / _BUNDLE_B["scale"], ohe])
    return X_a_np, X_b_np


def _compute_local_contribs(bundle: dict, X_np: np.ndarray, casual_val: float, reg_val: float) -> list[dict]:
    """
    Compute exact XGBoost TreeSHAP (pred_contribs=True) attributions for casual + registered
    and map log-space Shapley values proportionally into bikes/hour contributions.
    """
    agg: dict[str, float] = {}
    pred_map = {"casual": casual_val, "registered": reg_val}
    dmat = xgb.DMatrix(X_np)
    clean_names = bundle["clean_names"]

    for key in ("casual", "registered"):
        contribs = bundle["boosters"][key].predict(dmat, pred_contribs=True)[0]
        feat_c = contribs[:-1]
        base_val = float(np.expm1(float(contribs[-1])))
        delta = pred_map[key] - base_val
        sum_c = float(np.sum(feat_c))
        scale = (delta / sum_c) if abs(sum_c) > 1e-6 else 0.0

        for clean, val in zip(clean_names, feat_c):
            agg[clean] = agg.get(clean, 0.0) + float(val) * scale

    ranked = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:7]
    return [{"feature": k, "impact": round(v, 1)} for k, v in ranked]


@app.post("/api/predict")
def predict_demand(req: PredictRequest):
    use_b = req.regime.upper() == "B" and _BUNDLE_B is not None
    X_a_np, X_in_np = _build_transformed_matrices(req, [req.hr], use_b)
    bundle = _BUNDLE_B if use_b and _BUNDLE_B is not None else _BUNDLE_A

    casual = float(np.maximum(0.0, np.expm1(bundle["boosters"]["casual"].inplace_predict(X_in_np)[0])))
    registered = float(np.maximum(0.0, np.expm1(bundle["boosters"]["registered"].inplace_predict(X_in_np)[0])))
    total = casual + registered

    q_hat = _UQ_MODELS["q_hat"]
    p10_raw = float(_UQ_MODELS["p10"].predict(X_a_np)[0])
    p90_raw = float(_UQ_MODELS["p90"].predict(X_a_np)[0])
    p10 = float(np.maximum(0.0, min(total, p10_raw) - q_hat))
    p90 = float(np.maximum(total, p90_raw + q_hat))

    contribs = _compute_local_contribs(bundle, X_in_np, casual, registered)

    shortage_gap = round(p90 - req.fleet_capacity, 1)
    if p90 > req.fleet_capacity:
        advisory = f"Shortage Alert: P90 upper demand ({p90:.0f}) exceeds dock capacity ({req.fleet_capacity}) by +{shortage_gap:.0f} bikes."
        status_level = "surge"
    elif total >= 180:
        advisory = f"Balanced Fleet: Demand ({total:.0f}) within {req.fleet_capacity}-bike dock capacity."
        status_level = "moderate"
    else:
        advisory = "Low-Demand Window: Ideal time for fleet maintenance & dock battery balancing."
        status_level = "low"

    return {
        "regime": "B" if use_b else "A",
        "total": round(total, 1),
        "casual": round(casual, 1),
        "registered": round(registered, 1),
        "p10": round(p10),
        "p90": round(p90),
        "shortage_risk": bool(p90 > req.fleet_capacity),
        "advisory": advisory,
        "status_level": status_level,
        "contribs": contribs,
    }


@app.post("/api/day_curve")
def predict_day_curve(req: PredictRequest):
    """Predict all 24 hours (0-23) for Regime A or Regime B plus CQR envelope."""
    use_b = req.regime.upper() == "B" and _BUNDLE_B is not None
    hours = list(range(24))
    X_day_a, X_day_b = _build_transformed_matrices(req, hours, use_b)

    total_a = np.maximum(0.0, np.expm1(_BUNDLE_A["boosters"]["casual"].inplace_predict(X_day_a))) + np.maximum(
        0.0, np.expm1(_BUNDLE_A["boosters"]["registered"].inplace_predict(X_day_a))
    )
    q_hat = _UQ_MODELS["q_hat"]
    p10 = np.maximum(0.0, np.minimum(total_a, _UQ_MODELS["p10"].predict(X_day_a)) - q_hat)
    p90 = np.maximum(total_a, _UQ_MODELS["p90"].predict(X_day_a) + q_hat)

    if use_b and _BUNDLE_B is not None:
        total_out = np.maximum(0.0, np.expm1(_BUNDLE_B["boosters"]["casual"].inplace_predict(X_day_b))) + np.maximum(
            0.0, np.expm1(_BUNDLE_B["boosters"]["registered"].inplace_predict(X_day_b))
        )
    else:
        total_out = total_a

    shortage_hours = [int(h) for h, hi in enumerate(p90) if hi > req.fleet_capacity]

    return {
        "hours": hours,
        "total": [round(float(v), 1) for v in total_out],
        "p10": [round(float(v), 1) for v in p10],
        "p90": [round(float(v), 1) for v in p90],
        "shortage_hours": shortage_hours,
        "fleet_capacity": req.fleet_capacity,
    }


@app.get("/api/replay")
def get_historical_replay(date: str = Query("2012-10-29")):
    """Return pre-indexed actual vs Regime A vs Regime B vs CQR for any held-out test date."""
    if not _REPLAY_BY_DATE:
        raise HTTPException(status_code=404, detail="Replay table not generated yet.")
    payload = _REPLAY_BY_DATE.get(date)
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"Date {date} not in test window ({_REPLAY_RANGE[0]} to {_REPLAY_RANGE[1]}).",
        )
    return payload


@app.get("/api/sample_csv")
def download_sample_csv():
    """Serve pre-built 5-row sample input CSV template."""
    return Response(
        content=_SAMPLE_CSV_BYTES,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=SmartRide_sample_input.csv"},
    )


@app.post("/api/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    """Batch-score an uploaded CSV with decomposed Regime A predictions + 80% CQR bounds."""
    raw_bytes = await file.read()
    try:
        in_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    missing = [c for c in RAW_PREDICTOR_COLS if c not in in_df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {', '.join(missing)}. Download the sample CSV template first.",
        )

    X_feat = engineer_features(in_df)
    casual = np.maximum(0.0, DECOMP_A["casual"].predict(X_feat))
    reg = np.maximum(0.0, DECOMP_A["registered"].predict(X_feat))
    total = casual + reg
    q_hat = float(UQ.get("q_hat", 0.0))
    p10 = np.maximum(0.0, np.minimum(total, UQ["p10"].predict(X_feat)) - q_hat)
    p90 = np.maximum(total, UQ["p90"].predict(X_feat) + q_hat)

    out_df = in_df.copy()
    out_df["predicted_casual"] = np.round(casual, 1)
    out_df["predicted_registered"] = np.round(reg, 1)
    out_df["predicted_cnt"] = np.round(total, 1)
    out_df["p10_cqr"] = np.round(p10, 1)
    out_df["p90_cqr"] = np.round(p90, 1)

    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=SmartRide_scored.csv"},
    )


def _read_table_rows(filename: str) -> list[dict]:
    path = TABLES_DIR / filename
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict(orient="records")


def _build_heatmap_html() -> str:
    rows = _read_table_rows("weekday_hour_error_matrix.csv")
    if not rows:
        return "<p>Heatmap matrix not available yet.</p>"
    lookup = {(int(r["weekday"]), int(r["hr"])): (float(r["Test_MAE"]), int(r["Count"])) for r in rows}
    max_mae = max((v[0] for v in lookup.values()), default=100.0)

    header_cells = "<th>Day \\ Hr</th>" + "".join(f"<th>{h:02d}</th>" for h in range(24))
    body_rows = ""
    for wd in range(7):
        cells = f"<td class='hm-day'>{WEEKDAY_LABELS[wd]}</td>"
        for h in range(24):
            mae, cnt = lookup.get((wd, h), (0.0, 0))
            intensity = min(1.0, mae / max(1.0, max_mae))
            alpha = 0.08 + intensity * 0.78
            txt_color = "#ffffff" if intensity > 0.56 else "#0f172a"
            cells += (
                f"<td class='hm-cell' style='background:rgba(15,76,129,{alpha:.2f}); color:{txt_color};' "
                f"title='{WEEKDAY_LABELS[wd]} {h:02d}:00 — Test MAE: {mae:.1f} bikes (n={cnt})'>"
                f"{mae:.0f}</td>"
            )
        body_rows += f"<tr>{cells}</tr>"
    return f"<table class='hm-table'><thead><tr>{header_cells}</tr></thead><tbody>{body_rows}</tbody></table>"


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return HTMLResponse(content=_render_dashboard_html())


@lru_cache(maxsize=1)
def _render_dashboard_html() -> str:
    dataset_rows = _read_table_rows("dataset_summary.csv")
    dataset_html = "".join(
        f"<tr><td>{r['Property']}</td><td class='mono'>{r['Value']}</td></tr>"
        for r in dataset_rows
    )
    target_rows = _read_table_rows("target_statistics.csv")
    target_html = "".join(
        f"<tr><td>{r['Statistic']}</td><td class='num'>{r['Value']}</td></tr>"
        for r in target_rows
    )
    feat_cat_rows = _read_table_rows("engineered_feature_catalog.csv")
    feat_cat_html = "".join(
        f"<tr><td><strong>{r['Feature Family']}</strong></td>"
        f"<td class='mono' style='font-size:11.5px;'>{r['Predictors']}</td>"
        f"<td class='num'>{r['Count']}</td><td>{r['Method']}</td></tr>"
        for r in feat_cat_rows
    )
    comp_rows = _read_table_rows("decomposition_and_regime_comparison.csv")
    comp_rows_html = "".join(
        f"<tr><td>{r['Strategy']}</td><td class='num'>{r['MAE']:.2f}</td>"
        f"<td class='num'>{r['MSE']:.1f}</td><td class='num'>{r['RMSE']:.2f}</td>"
        f"<td class='num'>{r['R2']:.4f}</td></tr>"
        for r in comp_rows
    )
    model_rows = _read_table_rows("model_comparison_results.csv")
    model_rows_html = "".join(
        f"<tr><td>{r['Model']}</td><td class='num'>{r['CV Mean MAE']:.2f}</td>"
        f"<td class='num'>{r['Test MAE']:.2f}</td><td class='num'>{r['Test MSE']:.1f}</td>"
        f"<td class='num'>{r['Test RMSE']:.2f}</td><td class='num'>{r['Test R2']:.4f}</td></tr>"
        for r in model_rows
    )
    eff_rows = _read_table_rows("efficiency_benchmark.csv")
    eff_rows_html = "".join(
        f"<tr><td>{r['Model']}</td><td class='num'>{r['Test MAE']:.2f}</td>"
        f"<td class='num'>{r['Test R2']:.4f}</td>"
        f"<td class='num'>{r['Train Time (s)']:.2f}&nbsp;s</td>"
        f"<td class='num'>{r['Inference Latency (ms/1k)']:.2f}&nbsp;ms</td>"
        f"<td class='num'>{r['Model Size (KB)']:.1f}&nbsp;KB</td></tr>"
        for r in eff_rows[:8]
    )
    ablation_rows = _read_table_rows("feature_ablation.csv")
    ablation_html = "".join(
        f"<tr><td>{r['Feature Variant']}</td><td class='num'>{r['CV Mean MAE']:.2f}</td>"
        f"<td class='num'>{r['CV Mean RMSE']:.2f}</td><td class='num'>{r['CV Mean R2']:.4f}</td></tr>"
        for r in ablation_rows
    )
    uq_rows = _read_table_rows("uncertainty_coverage.csv")
    uq_html = "".join(
        f"<tr><td>{r['Method']}</td><td class='num'>{r['Empirical Coverage (%)']:.2f}%</td>"
        f"<td class='num'>{r['Mean Interval Width (Bikes)']:.1f}</td>"
        f"<td class='num'>{r['Median (P50) R2']:.4f}</td></tr>"
        for r in uq_rows
    )
    drift_rows = _read_table_rows("drift_2011_vs_2012.csv")
    drift_html = "".join(
        f"<tr><td>Month {int(r['Month']):02d}</td><td class='num'>{r['Mean_2011']:.1f}</td>"
        f"<td class='num'>{r['Mean_2012']:.1f}</td>"
        f"<td class='num' style='color:var(--emerald); font-weight:600;'>+{r['YoY_Growth_Pct']:.1f}%</td></tr>"
        for r in drift_rows
    )
    perm_rows = _read_table_rows("permutation_importance.csv")[:8]
    max_imp = max((float(r["MAE Increase Mean"]) for r in perm_rows), default=1.0)
    perm_html = "".join(
        f"<div class='imp-row'>"
        f"<span class='imp-name' translate='no'>{r['Feature']}</span>"
        f"<div class='imp-track'><div class='imp-fill' style='width:{min(100.0, float(r['MAE Increase Mean']) / max_imp * 100):.1f}%'></div></div>"
        f"<span class='imp-val'>+{float(r['MAE Increase Mean']):.1f}</span>"
        f"</div>"
        for r in perm_rows
    )

    heatmap_html = _build_heatmap_html()

    fig_files = sorted(p.name for p in FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    fig_thumbs_html = "".join(
        f"<button type='button' class='fig-chip{' is-active' if idx == 0 else ''}' "
        f"onclick=\"selectFigure('/figures/{name}', this)\">{name[:2]} · {name[3:-4].replace('_', ' ').title()}</button>"
        for idx, name in enumerate(fig_files)
    )
    first_fig = f"/figures/{fig_files[0]}" if fig_files else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#eef3f8" />
  <title>SmartRide — Glassmorphism ML Studio &amp; Presentation Hub</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #dce8f5;
      --glass: linear-gradient(135deg, rgba(255, 255, 255, 0.56) 0%, rgba(255, 255, 255, 0.30) 100%);
      --glass-sub: rgba(255, 255, 255, 0.44);
      --glass-strong: rgba(255, 255, 255, 0.64);
      --glass-border: rgba(255, 255, 255, 0.70);
      --glass-highlight: rgba(255, 255, 255, 0.96);
      --line: rgba(15, 76, 129, 0.14);
      --ink: #0f172a;
      --ink-muted: #334155;
      --cobalt: #0f4c81;
      --sky: #0284c7;
      --sky-soft: rgba(2, 132, 199, 0.14);
      --emerald: #059669;
      --emerald-soft: rgba(5, 150, 105, 0.14);
      --amber: #d97706;
      --amber-soft: rgba(217, 119, 6, 0.15);
      --rose: #dc2626;
      --rose-soft: rgba(220, 38, 38, 0.13);
      --shadow: 0 20px 48px rgba(15, 42, 82, 0.11), inset 0 1.5px 0 rgba(255, 255, 255, 0.96), inset 0 -1px 0 rgba(15, 76, 129, 0.06);
      --shadow-sub: 0 8px 24px rgba(15, 42, 82, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.90);
      --radius: 18px;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; min-height: 100%;
      color: var(--ink);
      font-family: 'Instrument Sans', system-ui, -apple-system, sans-serif;
      background-color: var(--bg);
      -webkit-font-smoothing: antialiased;
      overflow-x: hidden;
    }}
    :focus-visible {{ outline: 2px solid var(--sky); outline-offset: 2px; }}

    .ambient-bg {{
      position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden;
      background:
        radial-gradient(75% 65% at 10% 8%, rgba(56, 189, 248, 0.34), transparent 60%),
        radial-gradient(65% 60% at 90% 14%, rgba(16, 185, 129, 0.24), transparent 60%),
        radial-gradient(65% 65% at 78% 88%, rgba(37, 99, 235, 0.25), transparent 62%),
        linear-gradient(145deg, #d7e7f8 0%, #e4edf8 48%, #d4e4f4 100%);
    }}
    .glass-orb {{
      position: absolute; border-radius: 50%; filter: blur(64px); will-change: transform;
      animation: orbFloat 18s ease-in-out infinite alternate;
    }}
    .orb-1 {{ width: 520px; height: 520px; top: -110px; left: -90px; background: radial-gradient(circle, rgba(14, 165, 233, 0.50), rgba(56, 189, 248, 0.08)); }}
    .orb-2 {{ width: 460px; height: 460px; top: 18%; right: -100px; background: radial-gradient(circle, rgba(16, 185, 129, 0.40), rgba(52, 211, 153, 0.06)); animation-delay: -5s; }}
    .orb-3 {{ width: 540px; height: 540px; bottom: -160px; left: 26%; background: radial-gradient(circle, rgba(59, 130, 246, 0.38), rgba(99, 102, 241, 0.06)); animation-delay: -9s; }}
    .orb-4 {{ width: 340px; height: 340px; bottom: 14%; right: 22%; background: radial-gradient(circle, rgba(245, 158, 11, 0.24), rgba(251, 191, 36, 0.04)); animation-delay: -13s; }}
    @keyframes orbFloat {{
      0% {{ transform: translate3d(0, 0, 0) scale(1); }}
      100% {{ transform: translate3d(38px, -28px, 0) scale(1.07); }}
    }}
    @media (prefers-reduced-motion: reduce) {{ .glass-orb {{ animation: none; }} }}
    .ambient-contours {{ position: absolute; inset: -4%; width: 108%; height: 108%; opacity: 0.55; }}
    .ambient-grain {{
      position: fixed; inset: 0; z-index: 0; pointer-events: none; opacity: 0.032;
      background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
    }}

    .glass-panel {{
      position: relative;
      background: var(--glass);
      backdrop-filter: blur(26px) saturate(185%);
      -webkit-backdrop-filter: blur(26px) saturate(185%);
      border: 1px solid var(--glass-border);
      border-top-color: var(--glass-highlight);
      border-left-color: rgba(255, 255, 255, 0.88);
      box-shadow: var(--shadow);
      border-radius: var(--radius);
    }}
    .glass-interactive {{
      overflow: hidden;
      transition: transform 220ms cubic-bezier(.2,.8,.2,1), box-shadow 220ms ease, border-color 220ms ease, background 220ms ease;
    }}
    .glass-interactive::after {{
      content: "";
      position: absolute; top: -40%; left: -120%; width: 70%; height: 180%;
      background: linear-gradient(110deg, transparent 20%, rgba(255,255,255,0.68) 50%, transparent 80%);
      transform: skewX(-18deg); transition: left 640ms ease; pointer-events: none;
    }}
    .glass-interactive:hover {{
      transform: translateY(-3px); border-color: rgba(255, 255, 255, 0.95);
      background: linear-gradient(135deg, rgba(255, 255, 255, 0.68) 0%, rgba(255, 255, 255, 0.42) 100%);
      box-shadow: 0 24px 52px rgba(15, 76, 129, 0.16), inset 0 1.5px 0 rgba(255,255,255,1);
    }}
    .glass-interactive:hover::after {{ left: 150%; }}

    .topbar {{
      position: sticky; top: 0; z-index: 60;
      background: rgba(255, 255, 255, 0.46);
      backdrop-filter: blur(28px) saturate(190%);
      -webkit-backdrop-filter: blur(28px) saturate(190%);
      border-bottom: 1px solid rgba(255, 255, 255, 0.75);
      box-shadow: 0 8px 28px rgba(15, 42, 82, 0.06), inset 0 -1px 0 rgba(15, 76, 129, 0.08);
    }}
    .topbar-inner {{
      width: min(96vw, 1600px); margin: 0 auto;
      height: 58px; display: flex; align-items: center; justify-content: space-between; gap: 14px;
    }}
    .brand-btn {{
      appearance: none; border: none; background: transparent; cursor: pointer;
      display: inline-flex; align-items: center; gap: 10px; padding: 4px 8px 4px 2px;
      border-radius: 10px; color: var(--ink); font-family: inherit;
    }}
    .brand-btn:hover {{ background: rgba(2, 132, 199, 0.08); }}
    .brand-mark {{
      width: 32px; height: 32px; border-radius: 9px;
      background: linear-gradient(135deg, var(--cobalt), var(--sky));
      color: #fff; display: grid; place-items: center;
      font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 13px;
    }}
    .brand-text {{ text-align: left; }}
    .brand-name {{ font-size: 14.5px; font-weight: 700; line-height: 1.1; display: block; }}
    .brand-sub {{ font-size: 11px; color: var(--ink-muted); font-family: 'JetBrains Mono', monospace; }}

    .pill-nav {{
      position: relative; display: inline-flex; align-items: center; gap: 2px;
      padding: 4px; border-radius: 999px;
      background: rgba(255, 255, 255, 0.42); backdrop-filter: blur(16px);
      border: 1px solid rgba(255, 255, 255, 0.82);
      box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.88);
    }}
    .pill-bg {{
      position: absolute; top: 4px; left: 4px; height: calc(100% - 8px); width: 0;
      border-radius: 999px; background: linear-gradient(135deg, var(--cobalt), var(--sky));
      box-shadow: 0 4px 16px rgba(15, 76, 129, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.35);
      pointer-events: none; z-index: 0; will-change: transform, width;
    }}
    .pill-btn {{
      position: relative; z-index: 1; appearance: none; border: none; background: transparent;
      color: var(--ink-muted); font-family: inherit; font-size: 12.5px; font-weight: 600;
      padding: 6px 13px; border-radius: 999px; cursor: pointer; white-space: nowrap;
      transition: color 160ms ease;
    }}
    .pill-btn:hover:not(.is-active) {{ color: var(--cobalt); }}
    .pill-btn.is-active {{ color: #ffffff; }}
    @media (max-width: 1080px) {{ .pill-nav {{ display: none; }} }}

    .nav-actions {{ display: flex; align-items: center; gap: 8px; }}
    .kbd-hint {{
      font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--ink-muted);
      background: rgba(255,255,255,0.7); border: 1px solid var(--line); padding: 4px 8px; border-radius: 6px;
    }}
    @media (max-width: 720px) {{ .kbd-hint {{ display: none; }} }}
    .btn-ghost {{
      appearance: none; border: 1px solid var(--line); background: var(--glass-strong);
      color: var(--ink); font-family: inherit; font-size: 12.5px; font-weight: 600;
      padding: 7px 12px; border-radius: 999px; cursor: pointer;
    }}
    .btn-ghost:hover {{ background: #fff; border-color: var(--sky); }}
    .btn-primary {{
      appearance: none; border: none;
      background: linear-gradient(135deg, var(--cobalt), var(--sky));
      color: #fff; font-family: inherit; font-size: 12.5px; font-weight: 600;
      padding: 8px 15px; border-radius: 999px; cursor: pointer;
      box-shadow: 0 6px 16px rgba(2, 132, 199, 0.24);
    }}
    .btn-primary:hover {{ transform: translateY(-1px); }}

    .app-main {{ position: relative; z-index: 2; width: min(96vw, 1600px); margin: 0 auto; padding: 22px 0 74px; }}
    .page {{ display: none; }}
    .page.is-active {{ display: block; }}

    /* HUB */
    .hub-hero {{
      padding: 34px 36px; margin-bottom: 20px;
      display: grid; grid-template-columns: 1.25fr 0.75fr; gap: 26px; align-items: center;
    }}
    @media (max-width: 980px) {{ .hub-hero {{ grid-template-columns: 1fr; padding: 24px; }} }}
    .eyebrow {{
      display: inline-flex; align-items: center; gap: 8px;
      font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.08em; color: var(--cobalt);
      background: var(--sky-soft); border: 1px solid rgba(2,132,199,0.22);
      padding: 5px 12px; border-radius: 999px; margin-bottom: 12px;
    }}
    .pulse-dot {{ width: 7px; height: 7px; border-radius: 50%; background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }}
    .hub-title {{
      font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
      font-size: clamp(36px, 4.4vw, 60px); line-height: 1.02; margin: 0 0 12px; text-wrap: balance;
    }}
    .hub-desc {{ font-size: 15px; color: var(--ink-muted); max-width: 62ch; margin: 0 0 20px; line-height: 1.55; }}
    .hub-kpis {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
    .hub-kpi {{ background: var(--glass-sub); backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,0.82); border-top-color: var(--glass-highlight); box-shadow: var(--shadow-sub); border-radius: 14px; padding: 14px 16px; }}
    .hub-kpi .val {{ font-family: 'JetBrains Mono', monospace; font-size: 25px; font-weight: 700; color: var(--cobalt); font-variant-numeric: tabular-nums; }}
    .hub-kpi .lbl {{ font-size: 12px; color: var(--ink-muted); margin-top: 2px; }}

    .stage-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 20px; }}
    @media (max-width: 1180px) {{ .stage-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 640px) {{ .stage-grid {{ grid-template-columns: 1fr; }} }}
    .stage-card {{ padding: 20px; display: flex; flex-direction: column; justify-content: space-between; cursor: pointer; text-align: left; font-family: inherit; }}
    .stage-step {{ display: flex; justify-content: space-between; width: 100%; margin-bottom: 10px; font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 600; }}
    .step-pill {{ padding: 3px 9px; border-radius: 999px; background: var(--sky-soft); color: var(--cobalt); }}
    .stage-card h3 {{ font-size: 18px; font-weight: 700; margin: 0 0 8px; line-height: 1.2; }}
    .stage-card p {{ font-size: 13px; color: var(--ink-muted); margin: 0 0 14px; line-height: 1.5; }}
    .stage-meta {{ border-top: 1px solid var(--line); padding-top: 10px; display: flex; justify-content: space-between; font-size: 12px; font-weight: 600; color: var(--cobalt); }}

    .presenter-strip {{ padding: 18px 22px; }}
    .presenter-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 10px; }}
    @media (max-width: 980px) {{ .presenter-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 580px) {{ .presenter-grid {{ grid-template-columns: 1fr; }} }}
    .p-chip {{
      background: var(--glass-sub); backdrop-filter: blur(14px);
      border: 1px solid rgba(255,255,255,0.78); border-top-color: var(--glass-highlight);
      box-shadow: var(--shadow-sub); border-radius: 12px;
      padding: 12px 14px; cursor: pointer; text-align: left; font-family: inherit;
      transition: border-color 160ms ease, background-color 160ms ease, transform 150ms ease;
    }}
    .p-chip:hover {{ background: rgba(255,255,255,0.72); border-color: rgba(255,255,255,0.98); transform: translateY(-2px); }}
    .p-chip .id {{ font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--sky); font-weight: 600; }}
    .p-chip .name {{ font-size: 15px; font-weight: 700; margin: 2px 0; }}
    .p-chip .part {{ font-size: 12px; color: var(--ink-muted); }}

    /* SHARED */
    .page-head {{
      padding: 18px 24px; margin-bottom: 18px;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
    }}
    .page-head h2 {{ font-family: 'Instrument Serif', serif; font-size: 32px; font-weight: 400; margin: 0; line-height: 1.05; }}
    .page-head p {{ margin: 4px 0 0; font-size: 13.5px; color: var(--ink-muted); }}
    details.explainer {{
      background: var(--glass-sub); backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.75); border-top-color: var(--glass-highlight);
      border-radius: 12px; padding: 10px 14px; margin-top: 10px;
    }}
    details.explainer summary {{
      cursor: pointer; font-size: 13px; font-weight: 600; color: var(--cobalt);
      list-style: none; display: flex; justify-content: space-between; align-items: center;
    }}
    details.explainer summary::after {{ content: "+"; font-family: 'JetBrains Mono', monospace; font-size: 15px; }}
    details.explainer[open] summary::after {{ content: "−"; }}
    details.explainer p {{ margin: 8px 0 0; font-size: 13px; color: var(--ink-muted); line-height: 1.55; }}

    .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 18px; }}
    .grid-asym {{ display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 18px; margin-bottom: 18px; }}
    @media (max-width: 980px) {{ .grid-2, .grid-asym {{ grid-template-columns: 1fr; }} }}
    .pad {{ padding: 20px 22px; overflow-x: auto; }}
    .sec-label {{
      font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.07em; color: var(--cobalt); margin: 0 0 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.6px; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 7.5px 9px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-muted); }}
    th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    td.mono {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    tbody tr:last-child td {{ border-bottom: none; }}

    .imp-row {{ display: grid; grid-template-columns: 105px 1fr 56px; align-items: center; gap: 10px; margin-bottom: 8px; }}
    .imp-name {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; }}
    .imp-track {{ height: 8px; border-radius: 999px; background: rgba(148,163,184,0.22); overflow: hidden; }}
    .imp-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--cobalt), var(--sky)); }}
    .imp-val {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; text-align: right; color: var(--cobalt); }}

    /* STUDIO WORKBENCH */
    .studio-frame {{
      display: grid; grid-template-columns: 225px 1fr 435px;
      height: calc(100vh - 240px); min-height: 580px; overflow: hidden;
    }}
    @media (max-width: 1220px) {{ .studio-frame {{ grid-template-columns: 1fr; height: auto; }} }}
    .palette {{ border-right: 1px solid rgba(255,255,255,0.65); padding: 12px; overflow-y: auto; background: rgba(255,255,255,0.28); backdrop-filter: blur(16px); }}
    .search-box {{ width: 100%; padding: 7px 10px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.8); background: rgba(255,255,255,0.52); font-family: inherit; font-size: 12.5px; margin-bottom: 10px; }}
    .pal-group {{ font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); margin: 10px 0 5px; }}
    .pal-item {{
      width: 100%; text-align: left; border: 1px solid transparent; background: transparent;
      border-radius: 7px; padding: 7px 9px; font-family: inherit; font-size: 12.5px; color: var(--ink);
      cursor: pointer; display: flex; justify-content: space-between; align-items: center;
    }}
    .pal-item:hover {{ background: rgba(255,255,255,0.55); border-color: rgba(255,255,255,0.85); }}
    .pal-item.is-selected {{ background: var(--sky-soft); border-color: rgba(2,132,199,0.4); color: var(--cobalt); font-weight: 600; }}
    .pal-tag {{ font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--ink-muted); }}

    .canvas-wrap {{
      position: relative; overflow: hidden; min-height: 620px;
      background-color: rgba(255, 255, 255, 0.16);
      background-image:
        radial-gradient(circle, rgba(15,76,129,0.22) 1px, transparent 1px),
        linear-gradient(to right, rgba(255,255,255,0.35) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(255,255,255,0.35) 1px, transparent 1px);
      background-size: 24px 24px, 96px 96px, 96px 96px;
    }}
    .canvas-toolbar {{ position: absolute; top: 10px; left: 12px; right: 12px; z-index: 15; display: flex; justify-content: space-between; pointer-events: none; }}
    .canvas-pill {{ pointer-events: auto; background: rgba(255,255,255,0.55); backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,0.85); border-radius: 999px; padding: 4px 12px; font-size: 11px; color: var(--ink-muted); font-family: 'JetBrains Mono', monospace; }}
    .canvas-stage {{ position: relative; width: 100%; height: 100%; transform-origin: 0 0; }}
    svg.wires-svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }}
    .wire-path {{ fill: none; stroke: #64748b; stroke-width: 1.8; transition: stroke 200ms ease; }}
    .wire-path.is-active {{ stroke: var(--sky); stroke-width: 2.5; }}
    .wire-pulse {{ fill: var(--sky); filter: drop-shadow(0 0 4px rgba(2,132,199,0.6)); }}

    .dag-node {{
      position: absolute; width: 208px;
      background: linear-gradient(135deg, rgba(255, 255, 255, 0.68), rgba(255, 255, 255, 0.42));
      backdrop-filter: blur(18px) saturate(165%); -webkit-backdrop-filter: blur(18px) saturate(165%);
      border: 1px solid rgba(255, 255, 255, 0.85); border-top-color: rgba(255,255,255,0.98); border-radius: 12px;
      box-shadow: 0 10px 26px rgba(15, 42, 82, 0.09), inset 0 1px 0 rgba(255,255,255,0.95);
      padding: 9px 11px; cursor: grab; user-select: none;
    }}
    .dag-node:hover {{ border-color: var(--sky); }}
    .dag-node.is-selected {{ border: 2px solid var(--sky); box-shadow: 0 0 0 4px rgba(2,132,199,0.14); }}
    .dag-node.is-running {{ border-color: var(--amber); box-shadow: 0 0 0 4px rgba(217,119,6,0.2); }}
    .node-top {{ display: flex; justify-content: space-between; margin-bottom: 3px; }}
    .node-kind {{ font-family: 'JetBrains Mono', monospace; font-size: 9.5px; font-weight: 700; text-transform: uppercase; color: var(--cobalt); }}
    .node-status {{ font-family: 'JetBrains Mono', monospace; font-size: 9.5px; color: var(--emerald); background: var(--emerald-soft); padding: 1px 6px; border-radius: 999px; }}
    .node-title {{ font-size: 12.5px; font-weight: 700; line-height: 1.2; }}
    .node-sub {{ font-size: 11px; color: var(--ink-muted); margin-top: 2px; }}
    .port-in, .port-out {{ position: absolute; left: 50%; transform: translateX(-50%); width: 9px; height: 9px; border-radius: 50%; background: #fff; border: 2px solid #64748b; }}
    .port-in {{ top: -5px; }}
    .port-out {{ bottom: -5px; }}

    .minimap-box {{ position: absolute; left: 14px; bottom: 14px; z-index: 15; background: rgba(255,255,255,0.58); backdrop-filter: blur(16px); border: 1px solid rgba(255,255,255,0.85); border-radius: 12px; padding: 8px; width: 168px; }}
    .minimap-title {{ font-size: 10.5px; font-weight: 700; color: var(--ink-muted); margin-bottom: 4px; display: flex; justify-content: space-between; }}
    .zoom-row {{ display: flex; justify-content: space-between; gap: 4px; margin-top: 6px; }}
    .zoom-btn {{ border: 1px solid rgba(255,255,255,0.85); background: rgba(255,255,255,0.55); border-radius: 5px; font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 2px 7px; cursor: pointer; }}

    .inspector {{ border-left: 1px solid rgba(255,255,255,0.65); padding: 14px; overflow-y: auto; background: rgba(255,255,255,0.34); backdrop-filter: blur(18px); }}
    .insp-tabs {{ display: flex; gap: 6px; margin-bottom: 10px; }}
    .itab {{ flex: 1; border: 1px solid rgba(255,255,255,0.75); background: rgba(255,255,255,0.44); border-radius: 8px; padding: 6px 6px; font-size: 11.5px; font-weight: 600; color: var(--ink-muted); cursor: pointer; }}
    .itab.is-active {{ background: var(--sky-soft); border-color: rgba(2,132,199,0.4); color: var(--cobalt); }}
    .regime-switch {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 10px; padding: 3px; background: rgba(255,255,255,0.36); border: 1px solid rgba(255,255,255,0.75); border-radius: 9px; }}
    .rbtn {{ border: none; background: transparent; border-radius: 6px; padding: 5px 8px; font-size: 11.5px; font-weight: 600; color: var(--ink-muted); cursor: pointer; }}
    .rbtn.is-active {{ background: rgba(255,255,255,0.78); color: var(--cobalt); box-shadow: 0 2px 8px rgba(15,42,82,0.08); }}
    .kpi-mini-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin-bottom: 9px; }}
    .kpi-mini {{ background: rgba(255,255,255,0.48); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.82); border-radius: 10px; padding: 8px 9px; box-shadow: var(--shadow-sub); }}
    .kpi-mini .lbl {{ font-size: 10px; color: var(--ink-muted); }}
    .kpi-mini .num {{ font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .kpi-mini .sub {{ font-size: 10px; color: var(--ink-muted); }}
    .advisory {{ padding: 8px 10px; border-radius: 8px; font-size: 11.5px; font-weight: 600; background: var(--emerald-soft); border: 1px solid rgba(5,150,105,0.3); color: #065f46; margin-bottom: 10px; }}
    .advisory.surge {{ background: var(--rose-soft); border-color: rgba(220,38,38,0.35); color: #991b1b; }}
    .chart-box {{ border: 1px solid rgba(255,255,255,0.82); border-radius: 10px; padding: 8px 9px; background: rgba(255,255,255,0.48); backdrop-filter: blur(12px); margin-bottom: 10px; }}
    .shap-box {{ border: 1px solid rgba(255,255,255,0.82); border-radius: 10px; padding: 9px; background: rgba(255,255,255,0.48); backdrop-filter: blur(12px); margin-bottom: 10px; }}
    .shap-row {{ display: grid; grid-template-columns: 92px 1fr 48px; align-items: center; gap: 6px; margin-bottom: 5px; font-size: 11px; }}
    .shap-track {{ height: 7px; border-radius: 999px; background: rgba(148,163,184,0.2); overflow: hidden; }}
    .shap-bar {{ height: 100%; border-radius: 999px; }}
    .presets-mini {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 10px; }}
    .preset-chip {{ border: 1px solid var(--line); background: #fff; border-radius: 999px; font-size: 11px; font-weight: 600; padding: 4px 9px; cursor: pointer; }}
    .preset-chip:hover {{ background: var(--sky-soft); border-color: var(--sky); }}
    .field {{ margin-bottom: 8px; }}
    .field-head {{ display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 600; margin-bottom: 2px; }}
    .val-readout {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--cobalt); }}
    input[type="range"] {{ width: 100%; accent-color: var(--cobalt); cursor: pointer; }}
    select {{ width: 100%; padding: 6px 8px; border-radius: 7px; border: 1px solid var(--line); background: #fff; font-size: 12.5px; font-family: inherit; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}

    /* HEATMAP + REPLAY */
    .hm-table {{ font-size: 10.5px; border-collapse: collapse; width: 100%; }}
    .hm-table th {{ padding: 4px 2px; text-align: center; font-size: 9.5px; }}
    .hm-day {{ font-weight: 700; font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 4px 6px; }}
    .hm-cell {{ text-align: center; font-family: 'JetBrains Mono', monospace; font-size: 9.5px; padding: 5px 2px; border: 1px solid rgba(255,255,255,0.4); border-radius: 3px; cursor: default; }}

    /* GALLERY & TEAM */
    .fig-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
    .fig-chip {{ border: 1px solid rgba(255,255,255,0.78); background: var(--glass-sub); backdrop-filter: blur(10px); border-radius: 999px; padding: 5px 11px; font-size: 11.5px; font-weight: 500; cursor: pointer; color: var(--ink); }}
    .fig-chip.is-active {{ background: linear-gradient(135deg, var(--cobalt), var(--sky)); color: #fff; border-color: transparent; }}
    .team-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 18px; }}
    @media (max-width: 1100px) {{ .team-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 600px) {{ .team-grid {{ grid-template-columns: 1fr; }} }}
    .team-card {{ padding: 20px; }}
    .m-badge {{ display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600; background: var(--sky-soft); color: var(--cobalt); padding: 3px 9px; border-radius: 999px; margin-bottom: 10px; }}
    .m-name {{ font-family: 'Instrument Serif', serif; font-size: 26px; margin: 0 0 4px; }}
    .m-role {{ font-size: 12.5px; font-weight: 600; color: var(--sky); margin-bottom: 8px; }}
    .m-tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
    .m-tag {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; background: var(--glass-sub); border: 1px solid rgba(255,255,255,0.82); padding: 2px 7px; border-radius: 5px; }}

    /* COLLAPSIBLE SPEAKER CUE BAR */
    .cue-bar {{
      position: fixed; bottom: 12px; left: 50%; transform: translateX(-50%);
      width: min(94vw, 1180px); z-index: 70;
      background: rgba(15, 23, 42, 0.72); color: #f8fafc;
      backdrop-filter: blur(22px) saturate(165%); -webkit-backdrop-filter: blur(22px) saturate(165%);
      border: 1px solid rgba(255,255,255,0.26); border-top-color: rgba(255,255,255,0.42);
      border-radius: 14px; padding: 9px 16px; box-shadow: 0 18px 40px rgba(15,23,42,0.28);
    }}
    .cue-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12px; }}
    .cue-toggle {{ border: 1px solid rgba(255,255,255,0.25); background: rgba(255,255,255,0.1); color: #fff; border-radius: 999px; padding: 3px 10px; font-size: 11px; cursor: pointer; }}
    .cue-points {{ margin: 8px 0 0; padding-left: 18px; font-size: 12px; color: #cbd5e1; display: none; }}
    .cue-bar.is-open .cue-points {{ display: block; }}

    /* CODE WALKTHROUGH STUDIO (STAGE 05) */
    .code-shell {{
      display: grid; grid-template-columns: 280px 1fr; min-height: 620px; overflow: hidden;
    }}
    @media (max-width: 980px) {{ .code-shell {{ grid-template-columns: 1fr; }} }}
    .code-nav {{
      border-right: 1px solid rgba(255,255,255,0.65); padding: 14px; background: rgba(255,255,255,0.26); backdrop-filter: blur(16px);
      display: flex; flex-direction: column; gap: 7px; max-height: 720px; overflow-y: auto;
    }}
    .code-file-btn {{
      border: 1px solid rgba(255,255,255,0.75); border-top-color: var(--glass-highlight); background: var(--glass-sub); border-radius: 10px;
      padding: 9px 11px; text-align: left; cursor: pointer; font-family: inherit;
      transition: background-color 150ms ease, border-color 150ms ease, transform 130ms ease;
    }}
    .code-file-btn:hover {{ background: rgba(255,255,255,0.68); border-color: rgba(255,255,255,0.96); transform: translateX(2px); }}
    .code-file-btn.is-active {{ background: rgba(2, 132, 199, 0.16); border-color: rgba(2,132,199,0.48); box-shadow: inset 0 1px 0 rgba(255,255,255,0.8); }}
    .code-file-btn .cf-name {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 700; color: var(--cobalt); }}
    .code-file-btn .cf-meta {{ font-size: 11px; color: var(--ink-muted); margin-top: 2px; }}
    .code-main {{ padding: 16px 18px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }}
    .code-filters {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
    .filter-pill {{
      border: 1px solid rgba(255,255,255,0.78); background: rgba(255,255,255,0.45); backdrop-filter: blur(12px); border-radius: 999px;
      padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; color: var(--ink-muted);
    }}
    .filter-pill.is-active {{ background: linear-gradient(135deg, var(--cobalt), var(--sky)); color: #fff; border-color: transparent; box-shadow: 0 6px 16px rgba(15,76,129,0.22); }}
    .viva-note {{
      background: rgba(2,132,199,0.10); backdrop-filter: blur(12px); border: 1px solid rgba(2,132,199,0.24);
      border-radius: 12px; padding: 11px 14px; font-size: 13px; line-height: 1.5;
    }}
    .fn-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 8px; }}
    .fn-card {{
      background: var(--glass-sub); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.8); border-top-color: var(--glass-highlight); border-radius: 10px; padding: 8px 11px;
    }}
    .fn-card code {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; font-weight: 700; color: var(--cobalt); }}
    .fn-card p {{ margin: 3px 0 0; font-size: 12px; color: var(--ink-muted); line-height: 1.4; }}
    .code-viewer-wrap {{
      background: rgba(15, 23, 42, 0.80); backdrop-filter: blur(22px) saturate(160%); -webkit-backdrop-filter: blur(22px) saturate(160%);
      color: #e2e8f0; border-radius: 14px; border: 1px solid rgba(255,255,255,0.22);
      box-shadow: 0 18px 40px rgba(15, 23, 42, 0.24), inset 0 1px 0 rgba(255,255,255,0.22);
      overflow: hidden; display: flex; flex-direction: column;
    }}
    .code-viewer-bar {{
      display: flex; justify-content: space-between; align-items: center; gap: 10px;
      padding: 8px 14px; background: rgba(30,41,59,0.72); border-bottom: 1px solid rgba(255,255,255,0.14);
      font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #cbd5e1;
    }}
    .code-scroll {{
      max-height: 460px; overflow: auto; padding: 10px 0;
      font-family: 'JetBrains Mono', monospace; font-size: 12px; line-height: 1.55;
    }}
    .code-line {{ display: grid; grid-template-columns: 48px 1fr; padding: 0 14px 0 6px; }}
    .code-line:hover {{ background: rgba(56,189,248,0.1); }}
    .ln {{ text-align: right; padding-right: 12px; color: #64748b; user-select: none; }}
    .lc {{ white-space: pre; overflow-wrap: normal; }}
  </style>
</head>
<body>
  <div class="ambient-bg" aria-hidden="true">
    <div class="glass-orb orb-1"></div>
    <div class="glass-orb orb-2"></div>
    <div class="glass-orb orb-3"></div>
    <div class="glass-orb orb-4"></div>
    <svg class="ambient-contours" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
      <path fill="none" stroke="rgba(15,76,129,0.14)" stroke-width="1.2" d="M-80 220 C 260 110, 520 340, 880 220 C 1180 120, 1340 60, 1540 160" />
      <path fill="none" stroke="rgba(2,132,199,0.12)" stroke-width="1.1" d="M-80 340 C 280 230, 560 440, 920 320 C 1220 220, 1380 160, 1540 260" />
      <path fill="none" stroke="rgba(5,150,105,0.11)" stroke-width="1.1" d="M-80 480 C 310 380, 610 560, 980 440 C 1250 350, 1400 300, 1540 390" />
    </svg>
  </div>
  <div class="ambient-grain" aria-hidden="true"></div>

  <header class="topbar">
    <div class="topbar-inner">
      <button type="button" class="brand-btn" onclick="goPage('hub')" title="Back to Landing Hub">
        <span class="brand-mark">SR</span>
        <span class="brand-text">
          <span class="brand-name">SmartRide Studio</span>
          <span class="brand-sub">CSE 2793 · MLW 1 · Project 6</span>
        </span>
      </button>

      <nav class="pill-nav" id="pill-nav" aria-label="Dedicated sections">
        <div class="pill-bg" id="pill-bg" aria-hidden="true"></div>
        <button type="button" class="pill-btn is-active" data-page="hub" onclick="goPage('hub')">00 · Hub</button>
        <button type="button" class="pill-btn" data-page="data" onclick="goPage('data')">01 · Data</button>
        <button type="button" class="pill-btn" data-page="studio" onclick="goPage('studio')">02 · Studio</button>
        <button type="button" class="pill-btn" data-page="benchmarks" onclick="goPage('benchmarks')">03 · Benchmarks</button>
        <button type="button" class="pill-btn" data-page="diagnostics" onclick="goPage('diagnostics')">04 · Gallery</button>
        <button type="button" class="pill-btn" data-page="code" onclick="goPage('code')">05 · Code</button>
      </nav>

      <div class="nav-actions">
        <span class="kbd-hint" title="Use Left and Right Arrow keys to step through stages">← / → Presenter</span>
        <button type="button" class="btn-ghost" id="hub-back-btn" onclick="goPage('hub')" style="display:none;">← Hub</button>
        <button type="button" class="btn-primary" id="next-stage-btn" onclick="nextPage()">Start Walkthrough →</button>
      </div>
    </div>
  </header>

  <main class="app-main">
    <!-- ==================== PAGE 0: LANDING HUB ==================== -->
    <section id="page-hub" class="page is-active">
      <div class="glass-panel hub-hero">
        <div>
          <div class="eyebrow"><span class="pulse-dot"></span>4-Person Interactive Walkthrough Hub</div>
          <h1 class="hub-title">Intelligent Bike Rental Demand Prediction</h1>
          <p class="hub-desc">
            A leak-free, reproducible ML framework built on <strong>17,379</strong> hourly Capital Bikeshare records featuring
            <strong>TreeSHAP local explainability</strong>, <strong>Regime A/B forecasting</strong>, <strong>Conformalized Quantile Intervals</strong>,
            and <strong>Historical Time-Machine Replay</strong>.
          </p>
          <div style="display:flex; gap:10px; flex-wrap:wrap;">
            <button type="button" class="btn-primary" onclick="goPage('studio')">Launch Visual ML Studio →</button>
            <button type="button" class="btn-ghost" onclick="goPage('benchmarks')">Open Hurricane Sandy Replay</button>
            <button type="button" class="btn-ghost" onclick="goPage('code')">&lt;/&gt; Explain Code</button>
          </div>
        </div>

        <div class="hub-kpis">
          <div class="hub-kpi glass-interactive">
            <div class="val" data-count="0.9474" data-decimals="4">0.9474</div>
            <div class="lbl">Regime B Test R² (Causal Lags)</div>
          </div>
          <div class="hub-kpi glass-interactive">
            <div class="val" data-count="31.10" data-decimals="2">31.10</div>
            <div class="lbl">Regime B Test MAE (bikes/hr)</div>
          </div>
          <div class="hub-kpi glass-interactive">
            <div class="val" data-count="40.08" data-decimals="2">40.08</div>
            <div class="lbl">Best Regime A MAE (HistGB)</div>
          </div>
          <div class="hub-kpi glass-interactive">
            <div class="val" data-count="71.49" data-decimals="2" data-suffix="%">71.49%</div>
            <div class="lbl">CQR Calibrated 80% Coverage</div>
          </div>
        </div>
      </div>

      <div class="stage-grid">
        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('data')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 01</span><span>Ch. 1, 3, 4 &amp; 5</span></div>
            <h3>Data Audit, EDA &amp; Leak-Free Features</h3>
            <p>17,379-row schema, target stats (mode 5, mean 189.46), chronological 80/20 split, sin/cos encodings, and causal lags.</p>
          </div>
          <div class="stage-meta"><span>Swattik &amp; Priti</span><span>Open Stage →</span></div>
        </button>

        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('studio')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 02</span><span>Ch. 6 &amp; Live App</span></div>
            <h3>Visual ML Studio, SHAP &amp; Fleet Sim</h3>
            <p>Interactive DAG, Regime A/B toggle, TreeSHAP local waterfall, Dock Capacity shortage alerts, and Batch CSV scoring.</p>
          </div>
          <div class="stage-meta"><span>Pratyush &amp; Soumyajyoti</span><span>Open Studio →</span></div>
        </button>

        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('benchmarks')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 03</span><span>Ch. 7 &amp; Replay</span></div>
            <h3>Benchmarks, Time-Machine &amp; Error Map</h3>
            <p>10-model comparison, Efficiency Pareto, Hurricane Sandy replay, interactive 7×24 error heatmap, and 2011→2012 drift.</p>
          </div>
          <div class="stage-meta"><span>Empirical Proof</span><span>Open Metrics →</span></div>
        </button>

        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('diagnostics')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 04</span><span>Ch. 8 &amp; Viva</span></div>
            <h3>15-Figure Gallery, Team &amp; Viva Q&amp;A</h3>
            <p>Browse all 15 diagnostic PNGs, module ownership for all 4 members, and expandable examiner defense answers.</p>
          </div>
          <div class="stage-meta"><span>All 4 Presenters</span><span>Open Gallery →</span></div>
        </button>
      </div>

      <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('code')" style="width:100%; margin-bottom:20px; flex-direction:row; align-items:center; gap:18px; flex-wrap:wrap;">
        <div style="flex:1; min-width:260px;">
          <div class="stage-step" style="width:auto; justify-content:flex-start; gap:10px;"><span class="step-pill">STAGE 05 · CODE</span><span>Live Repository Walkthrough</span></div>
          <h3 style="margin-bottom:4px;">Interactive Python Source &amp; Architecture Inspector</h3>
          <p style="margin:0;">Inspect every live source file (<code>run_all.py</code>, <code>src/*.py</code>, <code>app.py</code>, <code>tests/test_smartride.py</code>) line-by-line with examiner talking points divided across all 4 presenters.</p>
        </div>
        <div class="stage-meta" style="border-top:none; padding-top:0; gap:16px;"><span>12 Verified Files · 4 Owners</span><span>Open Code Stage →</span></div>
      </button>

      <div class="glass-panel presenter-strip">
        <div class="sec-label" style="margin-bottom:2px;">4-Person Viva Walkthrough — Click Any Presenter to Open Their Section</div>
        <div class="presenter-grid">
          <button type="button" class="p-chip" onclick="goPage('data')">
            <div class="id">MEMBER 01 · 25E102B55</div>
            <div class="name decrypt-name" data-text="Swattik Bhattacharjee">Swattik Bhattacharjee</div>
            <div class="part">Stage 01 · Problem &amp; EDA (`src/eda.py`)</div>
          </button>
          <button type="button" class="p-chip" onclick="goPage('data')">
            <div class="id">MEMBER 02 · 25E116D30</div>
            <div class="name decrypt-name" data-text="Priti Pragya Pradhan">Priti Pragya Pradhan</div>
            <div class="part">Stage 01 · Features &amp; Split (`src/features.py`)</div>
          </button>
          <button type="button" class="p-chip" onclick="goPage('studio')">
            <div class="id">MEMBER 03 · 25E102B91</div>
            <div class="name decrypt-name" data-text="Pratyush Biswal">Pratyush Biswal</div>
            <div class="part">Stage 02 · Models &amp; Regimes (`src/models.py`)</div>
          </button>
          <button type="button" class="p-chip" onclick="goPage('benchmarks')">
            <div class="id">TEAM LEAD · 25E118A71</div>
            <div class="name decrypt-name" data-text="Soumyajyoti Ranbir">Soumyajyoti Ranbir</div>
            <div class="part">Stage 03/04 · CQR, SHAP &amp; Studio (`app.py`)</div>
          </button>
        </div>
      </div>
    </section>

    <!-- ==================== PAGE 1: DATA AUDIT & FEATURES ==================== -->
    <section id="page-data" class="page">
      <div class="glass-panel page-head">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">Stage 01 of 04 · Swattik Bhattacharjee &amp; Priti Pragya Pradhan</div>
          <h2>Data Audit, Leakage Guard &amp; Feature Engineering</h2>
          <p>How 17 raw columns from UCI `hour.csv` become 24 Regime-A and 30 Regime-B leak-free model predictors.</p>
        </div>
        <button type="button" class="btn-primary" onclick="goPage('studio')">Next: Visual ML Studio →</button>
      </div>

      <div class="grid-2">
        <div class="glass-panel pad">
          <h3 class="sec-label">1.1 · Dataset Profile &amp; Integrity Audit</h3>
          <table><tbody>{dataset_html}</tbody></table>
          <details class="explainer">
            <summary>Why exclude casual &amp; registered from input features?</summary>
            <p>Because <code>cnt = casual + registered</code> identically on every row. Keeping either component as a predictor causes 100% target leakage. Instead, SmartRide drops them from inputs and—in Branch B—learns separate models for <code>casual</code> and <code>registered</code> from strictly calendar/weather/past lags.</p>
          </details>
          <details class="explainer">
            <summary>Why use a chronological 80/20 split instead of random shuffling?</summary>
            <p>Random splitting leaks future 2012 ridership levels and adjacent-hour weather into 2011 training rows. Sorting by <code>(dteday, hr, instant)</code> keeps all 13,903 training rows strictly earlier than all 3,476 held-out test rows.</p>
          </details>
        </div>

        <div class="glass-panel pad">
          <h3 class="sec-label">1.2 · Target Variable Statistics (cnt)</h3>
          <table>
            <thead><tr><th>Statistic</th><th class="num">Observed Value</th></tr></thead>
            <tbody>{target_html}</tbody>
          </table>
          <details class="explainer">
            <summary>What does mean (189.46) &gt; median (142.0) tell us?</summary>
            <p>Hourly demand is strongly right-skewed (skewness 1.2774): quiet overnight hours (mode = 5) coexist with commuting spikes up to 977 bikes/hr, motivating our <code>log1p</code> target transformation.</p>
          </details>
        </div>
      </div>

      <div class="glass-panel pad">
        <h3 class="sec-label">1.3 · Engineered Predictor Taxonomy (Regime A + Causal Regime B)</h3>
        <table>
          <thead><tr><th>Feature Family</th><th>Predictors</th><th class="num">Count</th><th>Method</th></tr></thead>
          <tbody>{feat_cat_html}</tbody>
        </table>
      </div>
    </section>

    <!-- ==================== PAGE 2: VISUAL ML STUDIO & LIVE SIMULATOR ==================== -->
    <section id="page-studio" class="page">
      <div class="glass-panel page-head">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">Stage 02 of 04 · Pratyush Biswal &amp; Soumyajyoti Ranbir</div>
          <h2>Visual ML Studio, TreeSHAP, Fleet Alerts &amp; Batch Scoring</h2>
          <p>Drag pipeline nodes, switch Regime A / Regime B, inspect local TreeSHAP drivers, test dock capacity alerts, or score a CSV batch.</p>
        </div>
        <div style="display:flex; gap:8px;">
          <button type="button" class="btn-primary" onclick="animatePipelineExecution()">▶ Run Pipeline Wave</button>
          <button type="button" class="btn-ghost" onclick="goPage('benchmarks')">Next: Benchmarks &amp; Replay →</button>
        </div>
      </div>

      <div class="glass-panel studio-frame">
        <aside class="palette" aria-label="Pipeline module palette">
          <input type="search" class="search-box" placeholder="Search modules…" oninput="filterPalette(this.value)" />
          <div class="pal-group">Saved Dataset</div>
          <button type="button" class="pal-item is-selected" data-node="n-data" onclick="selectNode('n-data')"><span>UCI hour.csv</span><span class="pal-tag">17,379</span></button>
          <div class="pal-group">Transformation</div>
          <button type="button" class="pal-item" data-node="n-split" onclick="selectNode('n-split')"><span>Chronological Split</span><span class="pal-tag">80/20</span></button>
          <button type="button" class="pal-item" data-node="n-feat" onclick="selectNode('n-feat')"><span>Feature Engineering</span><span class="pal-tag">24+6</span></button>
          <div class="pal-group">Model Branches</div>
          <button type="button" class="pal-item" data-node="n-track-a" onclick="selectNode('n-track-a')"><span>XGB + HistGB</span><span class="pal-tag">Regime A</span></button>
          <button type="button" class="pal-item" data-node="n-track-b" onclick="selectNode('n-track-b')"><span>Decomposed + Lags</span><span class="pal-tag">Regime B</span></button>
          <div class="pal-group">Score &amp; Deploy</div>
          <button type="button" class="pal-item" data-node="n-score-a" onclick="selectNode('n-score-a')"><span>Efficiency Audit</span><span class="pal-tag">2.55ms</span></button>
          <button type="button" class="pal-item" data-node="n-score-b" onclick="selectNode('n-score-b')"><span>Conformal CQR</span><span class="pal-tag">71.5%</span></button>
          <button type="button" class="pal-item" data-node="n-eval" onclick="selectNode('n-eval')"><span>Evaluate &amp; FastAPI</span><span class="pal-tag">R² 0.95</span></button>
        </aside>

        <div class="canvas-wrap">
          <div class="canvas-toolbar">
            <span class="canvas-pill">Drag nodes · Click node to inspect</span>
            <span class="canvas-pill" id="active-node-pill">Selected: UCI hour.csv</span>
          </div>
          <div class="canvas-stage" id="canvas-stage">
            <svg class="wires-svg" id="wires-svg"></svg>

            <div class="dag-node is-selected" id="n-data" style="left:235px; top:46px;">
              <div class="node-top"><span class="node-kind">Dataset</span><span class="node-status">✓ Loaded</span></div>
              <div class="node-title">UCI Bike Sharing (hour.csv)</div>
              <div class="node-sub">17,379 rows × 17 cols</div>
              <div class="port-out"></div>
            </div>
            <div class="dag-node" id="n-split" style="left:235px; top:140px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Sanitizer</span><span class="node-status">✓ Leak-Free</span></div>
              <div class="node-title">Chronological Split &amp; Guard</div>
              <div class="node-sub">13,903 Dev / 3,476 Test</div>
              <div class="port-out"></div>
            </div>
            <div class="dag-node" id="n-feat" style="left:235px; top:234px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Transforms</span><span class="node-status">✓ 24+6 Cols</span></div>
              <div class="node-title">Feature Engineering &amp; Scale</div>
              <div class="node-sub">Sin/Cos, rush flags, causal lags</div>
              <div class="port-out"></div>
            </div>
            <div class="dag-node" id="n-track-a" style="left:38px; top:340px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Branch A</span><span class="node-status">✓ CV 46.36</span></div>
              <div class="node-title">XGB + HistGB Ensemble</div>
              <div class="node-sub">Regime A (Calendar + Weather)</div>
              <div class="port-out"></div>
            </div>
            <div class="dag-node" id="n-track-b" style="left:428px; top:340px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Branch B</span><span class="node-status">✓ R² 0.9474</span></div>
              <div class="node-title">Decomposed + Causal Lags</div>
              <div class="node-sub">log1p(casual) + log1p(reg)</div>
              <div class="port-out"></div>
            </div>
            <div class="dag-node" id="n-score-a" style="left:38px; top:444px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Score A</span><span class="node-status">✓ 40.08 MAE</span></div>
              <div class="node-title">Efficiency &amp; Pareto Audit</div>
              <div class="node-sub">HistGB 438 KB · XGB 2.55 ms</div>
              <div class="port-out"></div>
            </div>
            <div class="dag-node" id="n-score-b" style="left:428px; top:444px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Score B</span><span class="node-status">✓ CQR 71.5%</span></div>
              <div class="node-title">Conformal CQR Intervals</div>
              <div class="node-sub">P10–P90 calibrated (q_hat=9.1)</div>
              <div class="port-out"></div>
            </div>
            <div class="dag-node" id="n-eval" style="left:235px; top:546px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Web Service</span><span class="node-status">✓ Live</span></div>
              <div class="node-title">Evaluate &amp; FastAPI Service</div>
              <div class="node-sub">TreeSHAP + Fleet + Batch CSV</div>
            </div>
          </div>

          <div class="minimap-box">
            <div class="minimap-title"><span>Mini Map</span><span id="zoom-label">100%</span></div>
            <svg id="minimap-svg" viewBox="0 0 690 640" width="150" height="90" style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:4px;"></svg>
            <div class="zoom-row">
              <button type="button" class="zoom-btn" onclick="setZoom(zoomLevel - 0.1)">−</button>
              <button type="button" class="zoom-btn" onclick="setZoom(1)">1:1</button>
              <button type="button" class="zoom-btn" onclick="setZoom(zoomLevel + 0.1)">+</button>
              <button type="button" class="zoom-btn" onclick="resetPositions()">Reset</button>
            </div>
          </div>
        </div>

        <aside class="inspector">
          <div class="insp-tabs">
            <button type="button" class="itab is-active" id="itab-sim" onclick="switchInspector('sim')">Simulator</button>
            <button type="button" class="itab" id="itab-batch" onclick="switchInspector('batch')">Batch CSV</button>
            <button type="button" class="itab" id="itab-props" onclick="switchInspector('props')">Node Info</button>
          </div>

          <!-- TAB 1: LIVE SIMULATOR + TREESHAP + FLEET CAPACITY -->
          <div id="insp-sim">
            <div class="regime-switch" role="group" aria-label="Forecasting regime">
              <button type="button" class="rbtn is-active" id="reg-btn-a" onclick="setRegime('A')">Regime A (Plan)</button>
              <button type="button" class="rbtn" id="reg-btn-b" onclick="setRegime('B')">Regime B (1h Lags)</button>
            </div>

            <div class="kpi-mini-grid" aria-live="polite">
              <div class="kpi-mini">
                <div class="lbl">Total Demand</div>
                <div class="num" id="total">—</div>
                <div class="sub" id="interval">CQR: —</div>
              </div>
              <div class="kpi-mini">
                <div class="lbl">Registered</div>
                <div class="num" id="registered" style="color:var(--emerald);">—</div>
                <div class="sub" id="reg_share">—</div>
              </div>
              <div class="kpi-mini">
                <div class="lbl">Casual</div>
                <div class="num" id="casual" style="color:var(--sky);">—</div>
                <div class="sub" id="cas_share">—</div>
              </div>
            </div>

            <div class="advisory" id="advisory-box"><span id="advisory">Loading forecast…</span></div>

            <div class="chart-box">
              <div style="display:flex; justify-content:space-between; font-size:11px; font-weight:600; margin-bottom:4px;">
                <span>24h Profile + CQR + Fleet Capacity</span>
                <span id="shortage-badge" style="color:var(--cobalt);">08:00</span>
              </div>
              <svg id="day-svg" viewBox="0 0 360 130" style="width:100%; height:auto; display:block;"></svg>
            </div>

            <div class="shap-box">
              <div style="font-size:11px; font-weight:700; color:var(--cobalt); margin-bottom:6px;">Local TreeSHAP Drivers (pred_contribs=True)</div>
              <div id="shap-list"></div>
            </div>

            <div class="presets-mini">
              <button type="button" class="preset-chip" onclick="applyPreset(8, 3, 9, 1, 0, 1, 24, 55, 10)">8:00 Rush</button>
              <button type="button" class="preset-chip" onclick="applyPreset(14, 3, 8, 0, 0, 1, 28, 48, 12)">14:00 Weekend</button>
              <button type="button" class="preset-chip" onclick="applyPreset(17, 4, 10, 1, 0, 3, 14, 86, 22)">17:00 Rain</button>
              <button type="button" class="preset-chip" onclick="applyPreset(2, 1, 1, 1, 0, 2, 6, 78, 14)">02:00 Night</button>
            </div>

            <div class="field">
              <div class="field-head"><label for="fleet_capacity">Dock / Fleet Capacity Alert Threshold</label><span class="val-readout" id="cap_v">500 bikes</span></div>
              <input type="range" id="fleet_capacity" min="100" max="900" step="25" value="500" oninput="onInputChange(false)" onchange="onInputChange(true)" />
            </div>

            <div id="regime-b-lags" style="display:none; padding:8px; border:1px dashed var(--sky); border-radius:8px; margin-bottom:8px; background:var(--sky-soft);">
              <div class="field">
                <div class="field-head"><label for="lag_1h">Previous Hour Demand (lag_1h)</label><span class="val-readout" id="l1_v">220</span></div>
                <input type="range" id="lag_1h" min="0" max="950" step="10" value="220" oninput="onInputChange(false)" onchange="onInputChange(true)" />
              </div>
              <div class="field" style="margin-bottom:0;">
                <div class="field-head"><label for="lag_24h">Same Hour Yesterday (lag_24h)</label><span class="val-readout" id="l24_v">410</span></div>
                <input type="range" id="lag_24h" min="0" max="950" step="10" value="410" oninput="onInputChange(false)" onchange="onInputChange(true)" />
              </div>
            </div>

            <div class="field">
              <div class="field-head"><label for="hr">Hour of Day</label><span class="val-readout" id="hr_v">08:00</span></div>
              <input type="range" id="hr" min="0" max="23" value="8" oninput="onInputChange(false)" onchange="onInputChange(true)" />
            </div>
            <div class="two-col">
              <div class="field">
                <div class="field-head"><label for="season">Season</label></div>
                <select id="season" onchange="onInputChange(true)">
                  <option value="1">Winter</option><option value="2">Spring</option>
                  <option value="3" selected>Summer</option><option value="4">Fall</option>
                </select>
              </div>
              <div class="field">
                <div class="field-head"><label for="mnth">Month</label></div>
                <select id="mnth" onchange="onInputChange(true)">
                  <option value="1">Jan</option><option value="2">Feb</option><option value="3">Mar</option>
                  <option value="4">Apr</option><option value="5">May</option><option value="6">Jun</option>
                  <option value="7">Jul</option><option value="8">Aug</option><option value="9" selected>Sep</option>
                  <option value="10">Oct</option><option value="11">Nov</option><option value="12">Dec</option>
                </select>
              </div>
            </div>
            <div class="two-col">
              <div class="field">
                <div class="field-head"><label for="workingday">Day Type</label></div>
                <select id="workingday" onchange="onInputChange(true)">
                  <option value="1" selected>Working Day</option><option value="0">Weekend</option>
                </select>
              </div>
              <div class="field">
                <div class="field-head"><label for="holiday">Holiday</label></div>
                <select id="holiday" onchange="onInputChange(true)">
                  <option value="0" selected>No</option><option value="1">Yes</option>
                </select>
              </div>
            </div>
            <div class="field">
              <div class="field-head"><label for="weathersit">Weather</label></div>
              <select id="weathersit" onchange="onInputChange(true)">
                <option value="1" selected>1 — Clear / Few Clouds</option>
                <option value="2">2 — Mist / Cloudy</option>
                <option value="3">3 — Light Rain / Snow</option>
                <option value="4">4 — Heavy Rain / Fog</option>
              </select>
            </div>
            <div class="field">
              <div class="field-head"><label for="temp_c">Temperature</label><span class="val-readout" id="temp_v">25°C</span></div>
              <input type="range" id="temp_c" min="0" max="40" value="25" oninput="onInputChange(false)" onchange="onInputChange(true)" />
            </div>
            <div class="field">
              <div class="field-head"><label for="hum_pct">Humidity</label><span class="val-readout" id="hum_v">55%</span></div>
              <input type="range" id="hum_pct" min="10" max="100" value="55" oninput="onInputChange(false)" onchange="onInputChange(true)" />
            </div>
            <div class="field">
              <div class="field-head"><label for="wind_kmh">Wind Speed</label><span class="val-readout" id="wind_v">12 km/h</span></div>
              <input type="range" id="wind_kmh" min="0" max="50" value="12" oninput="onInputChange(false)" onchange="onInputChange(true)" />
            </div>
          </div>

          <!-- TAB 2: BATCH CSV SCORING -->
          <div id="insp-batch" style="display:none;">
            <p style="font-size:12.5px; color:var(--ink-muted); margin-top:0;">
              Upload any CSV containing weather &amp; calendar columns to score hourly <code>predicted_casual</code>, <code>predicted_registered</code>, <code>predicted_cnt</code>, and 80% CQR bounds in one batch.
            </p>
            <a href="/api/sample_csv" class="btn-ghost" style="display:inline-block; text-decoration:none; margin-bottom:12px;">↓ Download Sample CSV Template</a>
            <form id="csv-form" onsubmit="uploadCsvBatch(event)" style="display:grid; gap:10px;">
              <input type="file" id="csv-file" accept=".csv" required style="font-size:12px;" />
              <button type="submit" class="btn-primary">Score CSV &amp; Download Results</button>
            </form>
            <div id="csv-status" style="margin-top:10px; font-size:12px; color:var(--cobalt);"></div>
          </div>

          <!-- TAB 3: NODE PROPERTIES -->
          <div id="insp-props" style="display:none;">
            <div id="node-detail-body" style="font-size:13px; color:var(--ink-muted);"></div>
          </div>
        </aside>
      </div>
    </section>

    <!-- ==================== PAGE 3: BENCHMARKS, TIME-MACHINE, HEATMAP & DRIFT ==================== -->
    <section id="page-benchmarks" class="page">
      <div class="glass-panel page-head">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">Stage 03 of 04 · Quantitative Benchmarks &amp; Historical Replay</div>
          <h2>Time-Machine Replay, Error Heatmap &amp; Model Comparison</h2>
          <p>Inspect real held-out dates (including Hurricane Sandy), 7×24 hourly residuals, 2011→2012 drift, and all 10 models.</p>
        </div>
        <button type="button" class="btn-primary" onclick="goPage('diagnostics')">Next: Gallery &amp; Team →</button>
      </div>

      <!-- TIME-MACHINE REPLAY CARD -->
      <div class="glass-panel pad" style="margin-bottom:18px;">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:12px;">
          <div>
            <h3 class="sec-label" style="margin-bottom:2px;">3.1 · Historical Time-Machine Replay (Held-Out Test Set: 2012-08-07 to 2012-12-31)</h3>
            <div id="replay-metrics" style="font-size:12.5px; color:var(--ink-muted); font-family:'JetBrains Mono', monospace;">Loading…</div>
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
            <button type="button" class="preset-chip" onclick="loadReplay('2012-10-29')">Hurricane Sandy (2012-10-29)</button>
            <button type="button" class="preset-chip" onclick="loadReplay('2012-09-18')">Peak Autumn Commute (2012-09-18)</button>
            <button type="button" class="preset-chip" onclick="loadReplay('2012-11-22')">Thanksgiving (2012-11-22)</button>
            <button type="button" class="preset-chip" onclick="loadReplay('2012-12-25')">Christmas (2012-12-25)</button>
            <input type="date" id="replay-date" min="2012-08-07" max="2012-12-31" value="2012-10-29" onchange="loadReplay(this.value)" style="padding:4px 8px; border-radius:6px; border:1px solid var(--line); font-family:inherit; font-size:12px;" />
          </div>
        </div>
        <div class="chart-box" style="margin-bottom:0;">
          <svg id="replay-svg" viewBox="0 0 920 220" style="width:100%; height:auto; display:block;"></svg>
        </div>
      </div>

      <div class="grid-asym">
        <div class="glass-panel pad">
          <h3 class="sec-label">3.2 · Interactive Weekday × Hour Test MAE Heatmap (Hover Any Cell)</h3>
          <div style="overflow-x:auto;">{heatmap_html}</div>
        </div>

        <div class="glass-panel pad">
          <h3 class="sec-label">3.3 · 2011 → 2012 Distribution Shift (+YoY Growth)</h3>
          <table>
            <thead><tr><th>Month</th><th class="num">2011 Mean</th><th class="num">2012 Mean</th><th class="num">YoY Shift</th></tr></thead>
            <tbody>{drift_html}</tbody>
          </table>
        </div>
      </div>

      <div class="grid-asym">
        <div class="glass-panel pad">
          <h3 class="sec-label">3.4 · Strategy &amp; Regime Progression (Held-Out Test)</h3>
          <table>
            <thead><tr><th>Strategy</th><th class="num">MAE</th><th class="num">MSE</th><th class="num">RMSE</th><th class="num">R²</th></tr></thead>
            <tbody>{comp_rows_html}</tbody>
          </table>
        </div>

        <div class="glass-panel pad">
          <h3 class="sec-label">3.5 · Global Permutation Feature Importance</h3>
          {perm_html}
        </div>
      </div>

      <div class="glass-panel pad" style="margin-bottom:18px;">
        <h3 class="sec-label">3.6 · Full 10-Model Comparison (5-Fold TimeSeriesSplit CV &amp; Held-Out Test)</h3>
        <table>
          <thead><tr><th>Model</th><th class="num">CV Mean MAE</th><th class="num">Test MAE</th><th class="num">Test MSE</th><th class="num">Test RMSE</th><th class="num">Test R²</th></tr></thead>
          <tbody>{model_rows_html}</tbody>
        </table>
      </div>

      <div class="grid-2">
        <div class="glass-panel pad">
          <h3 class="sec-label">3.7 · Compute &amp; Memory Efficiency Benchmark</h3>
          <table>
            <thead><tr><th>Model</th><th class="num">Test MAE</th><th class="num">R²</th><th class="num">Train</th><th class="num">Latency/1k</th><th class="num">Size</th></tr></thead>
            <tbody>{eff_rows_html}</tbody>
          </table>
        </div>

        <div style="display:grid; gap:18px;">
          <div class="glass-panel pad">
            <h3 class="sec-label">3.8 · Feature Ablation (5-Fold CV)</h3>
            <table>
              <thead><tr><th>Feature Variant</th><th class="num">CV MAE</th><th class="num">CV RMSE</th><th class="num">CV R²</th></tr></thead>
              <tbody>{ablation_html}</tbody>
            </table>
          </div>
          <div class="glass-panel pad">
            <h3 class="sec-label">3.9 · Conformalized Quantile Calibration (80% Interval)</h3>
            <table>
              <thead><tr><th>Method</th><th class="num">Coverage</th><th class="num">Width</th><th class="num">P50 R²</th></tr></thead>
              <tbody>{uq_html}</tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== PAGE 4: DIAGNOSTICS, TEAM & VIVA Q&A ==================== -->
    <section id="page-diagnostics" class="page">
      <div class="glass-panel page-head">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">Stage 04 of 04 · Visual Evidence, Team Ownership &amp; Viva Q&amp;A</div>
          <h2>15-Figure Diagnostic Explorer &amp; Project Team</h2>
          <p>Browse every generated plot, review each member's contribution, and open key viva defense explanations.</p>
        </div>
        <button type="button" class="btn-ghost" onclick="goPage('hub')">← Return to Overview Hub</button>
      </div>

      <div class="glass-panel pad" style="margin-bottom:20px;">
        <h3 class="sec-label">4.1 · Interactive Diagnostic Figure Explorer (15 High-DPI Figures)</h3>
        <div class="fig-chips">{fig_thumbs_html}</div>
        <div style="background:#fff; border:1px solid var(--line); border-radius:10px; padding:12px;">
          <img id="fig-preview" src="{first_fig}" decoding="async" alt="SmartRide Diagnostic Plot" style="width:100%; max-height:480px; object-fit:contain; display:block;" />
        </div>
      </div>

      <div class="team-grid">
        <article class="glass-panel glass-interactive team-card">
          <span class="m-badge">Member 01 · 25E102B55</span>
          <h3 class="m-name decrypt-name" data-text="Swattik Bhattacharjee">Swattik Bhattacharjee</h3>
          <div class="m-role">Data Audit, EDA &amp; Problem Framing</div>
          <p style="font-size:13px; color:var(--ink-muted); margin:0;">Chronological dataset audit, attribute schema with dtypes, target mode/variance stats, and 6 EDA figures.</p>
          <div class="m-tags"><span class="m-tag">src/eda.py</span><span class="m-tag">Ch. 1 &amp; Ch. 4</span></div>
        </article>
        <article class="glass-panel glass-interactive team-card">
          <span class="m-badge">Member 02 · 25E116D30</span>
          <h3 class="m-name decrypt-name" data-text="Priti Pragya Pradhan">Priti Pragya Pradhan</h3>
          <div class="m-role">Leak-Free Features &amp; Preprocessing</div>
          <p style="font-size:13px; color:var(--ink-muted); margin:0;">Cyclical sin/cos encodings, behavioral commute flags, weather interactions, causal lags, and fold-local scaling.</p>
          <div class="m-tags"><span class="m-tag">src/features.py</span><span class="m-tag">src/preprocessing.py</span><span class="m-tag">Ch. 3 &amp; Ch. 5</span></div>
        </article>
        <article class="glass-panel glass-interactive team-card">
          <span class="m-badge">Member 03 · 25E102B91</span>
          <h3 class="m-name decrypt-name" data-text="Pratyush Biswal">Pratyush Biswal</h3>
          <div class="m-role">Ensembles, Tuning &amp; Dual Regimes</div>
          <p style="font-size:13px; color:var(--ink-muted); margin:0;">10-model benchmark, 5-fold TimeSeriesSplit CV, Grid/Random search, casual+registered decomposition, and Regime B.</p>
          <div class="m-tags"><span class="m-tag">src/models.py</span><span class="m-tag">src/tuning.py</span><span class="m-tag">Ch. 2 &amp; Ch. 6</span></div>
        </article>
        <article class="glass-panel glass-interactive team-card">
          <span class="m-badge">Team Lead · 25E118A71</span>
          <h3 class="m-name decrypt-name" data-text="Soumyajyoti Ranbir">Soumyajyoti Ranbir</h3>
          <div class="m-role">Evaluation, CQR, SHAP &amp; Live Studio</div>
          <p style="font-size:13px; color:var(--ink-muted); margin:0;">MAE/MSE/RMSE/R² evaluation, efficiency Pareto, Conformal CQR, TreeSHAP, unit tests, and ML Studio UI.</p>
          <div class="m-tags"><span class="m-tag">src/evaluation.py</span><span class="m-tag">app.py</span><span class="m-tag">Ch. 7 &amp; Ch. 8</span></div>
        </article>
      </div>

      <div class="glass-panel pad">
        <h3 class="sec-label">4.2 · Examiner Viva Defense Quick-Notes</h3>
        <details class="explainer">
          <summary>Why did univariate SelectKBest (k=12, k=18) perform worse than the full 24 engineered features?</summary>
          <p><code>f_regression</code> only scores linear marginal correlation with <code>cnt</code>, dropping nonlinear and interaction terms (<code>hr_sin</code>, <code>temp_hum_interaction</code>) that tree ensembles rely on. Keeping all engineered features scored 47.41 CV MAE vs. 71.03 for k=12.</p>
        </details>
        <details class="explainer">
          <summary>What happened during Hurricane Sandy (2012-10-29) in the Time-Machine Replay?</summary>
          <p>On October 29, 2012, Capital Bikeshare closed/dropped to almost zero rides during the storm. Regime A (calendar + weather only) sees normal weekday hours and overpredicts, whereas Regime B (using `lag_1h`) immediately adapts downward after the first drop—demonstrating why causal lag features matter for real-time operations.</p>
        </details>
      </div>
    </section>

    <!-- ==================== PAGE 5: INTERACTIVE CODE WALKTHROUGH ==================== -->
    <section id="page-code" class="page">
      <div class="glass-panel page-head">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">Stage 05 of 05 · Source Code &amp; 4-Presenter Viva Walkthrough</div>
          <h2>Interactive Code &amp; Architecture Explorer</h2>
          <p>Filter by presenter, pick any Python module, and walk the examiner directly through real repository lines without leaving the presentation.</p>
        </div>
        <button type="button" class="btn-ghost" onclick="goPage('hub')">← Return to Overview Hub</button>
      </div>

      <div class="code-filters" id="code-filters">
        <button type="button" class="filter-pill is-active" onclick="filterCodeModules('all', this)">All 12 Files</button>
        <button type="button" class="filter-pill" onclick="filterCodeModules('swattik', this)">Member 1 · Swattik (EDA)</button>
        <button type="button" class="filter-pill" onclick="filterCodeModules('priti', this)">Member 2 · Priti (Split &amp; Features)</button>
        <button type="button" class="filter-pill" onclick="filterCodeModules('pratyush', this)">Member 3 · Pratyush (Models &amp; Tuning)</button>
        <button type="button" class="filter-pill" onclick="filterCodeModules('soumyajyoti', this)">Team Lead · Soumyajyoti (Eval, SHAP &amp; App)</button>
      </div>

      <div class="glass-panel code-shell">
        <aside class="code-nav" id="code-nav">
          <button type="button" class="code-file-btn is-active" data-key="run_all" data-team="all swattik priti pratyush soumyajyoti" onclick="loadCodeModule('run_all', this)">
            <div class="cf-name">run_all.py</div>
            <div class="cf-meta">End-to-End Orchestrator · All 4</div>
          </button>
          <button type="button" class="code-file-btn" data-key="config" data-team="swattik priti" onclick="loadCodeModule('config', this)">
            <div class="cf-name">src/config.py</div>
            <div class="cf-meta">Seeds, Paths &amp; Leakage Guard</div>
          </button>
          <button type="button" class="code-file-btn" data-key="eda" data-team="swattik" onclick="loadCodeModule('eda', this)">
            <div class="cf-name">src/eda.py</div>
            <div class="cf-meta">Swattik · Audit, Mode/Var, SHA-256</div>
          </button>
          <button type="button" class="code-file-btn" data-key="preprocessing" data-team="priti" onclick="loadCodeModule('preprocessing', this)">
            <div class="cf-name">src/preprocessing.py</div>
            <div class="cf-meta">Priti · Chronological Split &amp; Scale</div>
          </button>
          <button type="button" class="code-file-btn" data-key="features" data-team="priti" onclick="loadCodeModule('features', this)">
            <div class="cf-name">src/features.py</div>
            <div class="cf-meta">Priti · Sin/Cos + Causal Lags</div>
          </button>
          <button type="button" class="code-file-btn" data-key="models" data-team="pratyush" onclick="loadCodeModule('models', this)">
            <div class="cf-name">src/models.py</div>
            <div class="cf-meta">Pratyush · 10 Candidate Pipelines</div>
          </button>
          <button type="button" class="code-file-btn" data-key="tuning" data-team="pratyush" onclick="loadCodeModule('tuning', this)">
            <div class="cf-name">src/tuning.py</div>
            <div class="cf-meta">Pratyush · TimeSeriesSplit + Search</div>
          </button>
          <button type="button" class="code-file-btn" data-key="advanced" data-team="pratyush soumyajyoti" onclick="loadCodeModule('advanced', this)">
            <div class="cf-name">src/advanced_modeling.py</div>
            <div class="cf-meta">Pratyush &amp; Soumyajyoti · Regime B &amp; CQR</div>
          </button>
          <button type="button" class="code-file-btn" data-key="evaluation" data-team="soumyajyoti" onclick="loadCodeModule('evaluation', this)">
            <div class="cf-name">src/evaluation.py</div>
            <div class="cf-meta">Soumyajyoti · Test Eval &amp; Ablation</div>
          </button>
          <button type="button" class="code-file-btn" data-key="app" data-team="soumyajyoti" onclick="loadCodeModule('app', this)">
            <div class="cf-name">app.py</div>
            <div class="cf-meta">Soumyajyoti · FastAPI, SHAP &amp; UI</div>
          </button>
          <button type="button" class="code-file-btn" data-key="predict" data-team="soumyajyoti" onclick="loadCodeModule('predict', this)">
            <div class="cf-name">predict.py</div>
            <div class="cf-meta">Soumyajyoti · Standalone CLI Demo</div>
          </button>
          <button type="button" class="code-file-btn" data-key="tests" data-team="soumyajyoti" onclick="loadCodeModule('tests', this)">
            <div class="cf-name">tests/test_smartride.py</div>
            <div class="cf-meta">Soumyajyoti · Leakage &amp; API Tests</div>
          </button>
        </aside>

        <div class="code-main">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap;">
            <div>
              <div class="eyebrow" id="code-stage-badge" style="margin-bottom:6px;">Orchestration · run_all.py</div>
              <h3 id="code-owner-heading" style="margin:0; font-size:20px;">All 4 Members — End-to-End Orchestrator</h3>
            </div>
            <span class="m-tag" id="code-line-count">Loading...</span>
          </div>

          <div class="viva-note" id="code-viva-note">Select a module on the left to inspect its implementation and examiner talking points.</div>
          <div class="fn-grid" id="code-highlights"></div>

          <div class="code-viewer-wrap">
            <div class="code-viewer-bar">
              <span id="code-filepath">run_all.py</span>
              <span>Live Read From Workspace</span>
            </div>
            <div class="code-scroll" id="code-scroll">
              <div style="padding:14px; color:#94a3b8;">Loading verified source code...</div>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <!-- COLLAPSIBLE PRESENTER CUE BAR -->
  <div class="cue-bar" id="cue-bar">
    <div class="cue-head">
      <span id="cue-title"><strong>Presenter Cue (Hub):</strong> Introduce team, dataset (17,379 rows), and the 4-stage live walkthrough.</span>
      <button type="button" class="cue-toggle" onclick="document.getElementById('cue-bar').classList.toggle('is-open')">Speaker Cues ▴</button>
    </div>
    <ul class="cue-points" id="cue-points"></ul>
  </div>

  <script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>
<script>
const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const PAGE_ORDER = ['hub', 'data', 'studio', 'benchmarks', 'diagnostics', 'code'];
let currentPage = 'hub';
let zoomLevel = 1.0;
let activeRegime = 'A';
let cachedCurve = null;
let currentTotals = {{ total: 0, reg: 0, cas: 0 }};
let codeLoadedOnce = false;

const SPEAKER_CUES = {{
  hub: {{
    title: 'Presenter Cue (Stage 00 — Overview Hub · Soumyajyoti Ranbir):',
    points: [
      'State the problem: predicting aggregate hourly bike demand (cnt) on 17,379 UCI Capital Bikeshare records.',
      'Highlight why our solution stands out: casual+registered decomposition, Regime B causal lags (R² 0.9474), and Conformalized Quantile Intervals.',
      'Use ArrowRight (→) or click Stage 01 to pass control to Swattik & Priti.'
    ]
  }},
  data: {{
    title: 'Presenter Cue (Stage 01 — Data & Features · Swattik Bhattacharjee & Priti Pragya Pradhan):',
    points: [
      'Swattik: Explain zero missing values, right-skewed distribution (mean 189.46, median 142, mode 5, max 977), and why casual/registered must be dropped to stop leakage.',
      'Priti: Explain chronological 80/20 split (13,903 dev / 3,476 test) and cyclical sin/cos encoding so 23:00 sits next to 00:00.',
      'Point out Regime A (24 planning features) vs Regime B (+6 strictly shifted past demand lags).'
    ]
  }},
  studio: {{
    title: 'Presenter Cue (Stage 02 — ML Studio & Simulator · Pratyush Biswal & Soumyajyoti Ranbir):',
    points: [
      'Click "Run Pipeline Wave" to animate data flowing from hour.csv through Branch A (XGB+HistGB) and Branch B (Decomposed + Lags).',
      'Toggle Regime A vs Regime B and adjust Dock Capacity to show real-time Shortage Alerts and Local TreeSHAP feature drivers.',
      'Show Batch CSV scoring tab to demonstrate practical deployment for city bike operators.'
    ]
  }},
  benchmarks: {{
    title: 'Presenter Cue (Stage 03 — Benchmarks & Time-Machine · Pratyush Biswal & Soumyajyoti Ranbir):',
    points: [
      'Click Hurricane Sandy (2012-10-29) in Time-Machine Replay to show how Regime B lags catch sudden real-world drops far faster than Regime A.',
      'Point out Efficiency Pareto: XGBoost is 82× smaller (261.5 KB) and 7.5× faster than Random Forest, while HistGB achieves 40.08 Test MAE.',
      'Explain 2011→2012 ridership growth (+40–100% YoY) and why Conformal CQR raised interval coverage from 57.6% to 71.5%.'
    ]
  }},
  diagnostics: {{
    title: 'Presenter Cue (Stage 04 — Diagnostics & Viva Q&A · All 4 Members):',
    points: [
      'Flip through key diagnostic figures (07 Model Comparison, 10 Residuals & Hourly MAE, 14 Efficiency Pareto, 15 Prediction Intervals).',
      'Summarize equal 4-member ownership across src/eda.py, src/features.py, src/models.py, and src/evaluation.py + app.py.',
      'Press ArrowRight (→) to enter Stage 05 and walk the examiner directly through the Python source code.'
    ]
  }},
  code: {{
    title: 'Presenter Cue (Stage 05 — Source Code Walkthrough · All 4 Members):',
    points: [
      'Start with run_all.py to show the 5-stage reproducible pipeline, then filter by Member 1 -> 2 -> 3 -> 4.',
      'Point out the exact causal leakage guards: LEAKAGE_AND_ID_COLS in src/config.py, split_chronological() in src/preprocessing.py, and cnt.shift(1) in src/features.py.',
      'Show _compute_local_contribs (pred_contribs=True) in app.py and tests/test_smartride.py to prove everything is tested and verified.'
    ]
  }}
}};

function movePill(btn, immediate) {{
  const nav = document.getElementById('pill-nav'), bg = document.getElementById('pill-bg');
  if (!nav || !bg || !btn) return;
  const nr = nav.getBoundingClientRect(), br = btn.getBoundingClientRect();
  const x = br.left - nr.left - 4, w = br.width;
  document.querySelectorAll('.pill-btn').forEach(b => b.classList.toggle('is-active', b === btn));
  if (immediate || prefersReduced || !window.gsap) {{ bg.style.transform = `translateX(${{x}}px)`; bg.style.width = `${{w}}px`; }}
  else gsap.to(bg, {{ x, width: w, duration: 0.32, ease: 'power3.out', overwrite: 'auto' }});
}}

function goPage(pageId) {{
  if (!PAGE_ORDER.includes(pageId)) pageId = 'hub';
  currentPage = pageId;
  history.replaceState(null, '', '#' + pageId);
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('is-active', p.id === 'page-' + pageId));
  const pill = document.querySelector(`.pill-btn[data-page="${{pageId}}"]`);
  if (pill) movePill(pill, false);

  document.getElementById('hub-back-btn').style.display = pageId === 'hub' ? 'none' : 'inline-flex';
  const idx = PAGE_ORDER.indexOf(pageId);
  const nextBtn = document.getElementById('next-stage-btn');
  if (pageId === 'hub') nextBtn.textContent = 'Start Walkthrough →';
  else if (idx < PAGE_ORDER.length - 1) nextBtn.textContent = `Next: Stage 0${{idx + 1}} →`;
  else nextBtn.textContent = 'Back to Hub ↺';

  const cue = SPEAKER_CUES[pageId];
  if (cue) {{
    document.getElementById('cue-title').innerHTML = `<strong>${{cue.title}}</strong>`;
    document.getElementById('cue-points').innerHTML = cue.points.map(pt => `<li>${{pt}}</li>`).join('');
  }}

  const activeEl = document.getElementById('page-' + pageId);
  if (!prefersReduced && window.gsap && activeEl) {{
    gsap.fromTo(activeEl, {{ opacity: 0, y: 12 }}, {{ opacity: 1, y: 0, duration: 0.34, ease: 'power2.out', clearProps: 'transform' }});
  }}
  window.scrollTo({{ top: 0, behavior: prefersReduced ? 'auto' : 'smooth' }});
  if (pageId === 'studio') requestAnimationFrame(drawWires);
  if (pageId === 'benchmarks') loadReplay(document.getElementById('replay-date').value);
  if (pageId === 'code' && !codeLoadedOnce) {{
    const activeBtn = document.querySelector('#code-nav .code-file-btn.is-active');
    loadCodeModule(activeBtn ? activeBtn.dataset.key : 'run_all', activeBtn);
  }}
  if (pageId === 'hub' || pageId === 'diagnostics') {{
    activeEl.querySelectorAll('.decrypt-name').forEach((el, i) => setTimeout(() => scrambleText(el), i * 110));
  }}
}}

function nextPage() {{
  const idx = PAGE_ORDER.indexOf(currentPage);
  goPage(idx < PAGE_ORDER.length - 1 ? PAGE_ORDER[idx + 1] : 'hub');
}}

document.addEventListener('keydown', e => {{
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  const idx = PAGE_ORDER.indexOf(currentPage);
  if (e.key === 'ArrowRight' && idx < PAGE_ORDER.length - 1) goPage(PAGE_ORDER[idx + 1]);
  if (e.key === 'ArrowLeft' && idx > 0) goPage(PAGE_ORDER[idx - 1]);
}});

// DAG CANVAS
const EDGES = [['n-data','n-split'],['n-split','n-feat'],['n-feat','n-track-a'],['n-feat','n-track-b'],['n-track-a','n-score-a'],['n-track-b','n-score-b'],['n-score-a','n-eval'],['n-score-b','n-eval']];
const DEFAULT_POS = {{ 'n-data':{{left:235,top:46}},'n-split':{{left:235,top:140}},'n-feat':{{left:235,top:234}},'n-track-a':{{left:38,top:340}},'n-track-b':{{left:428,top:340}},'n-score-a':{{left:38,top:444}},'n-score-b':{{left:428,top:444}},'n-eval':{{left:235,top:546}} }};
const NODE_DETAILS = {{
  'n-data': {{ title: 'UCI Bike Sharing (hour.csv)', desc: '17,379 hourly rows (2011–2012). Zero nulls. Target cnt = casual + registered.', owner: 'Swattik Bhattacharjee (25E102B55) · src/eda.py' }},
  'n-split': {{ title: 'Chronological Split & Guard', desc: 'Drops instant, dteday, casual, registered. First 13,903 rows dev; final 3,476 rows held-out future test.', owner: 'Priti Pragya Pradhan (25E116D30) · src/preprocessing.py' }},
  'n-feat': {{ title: 'Feature Engineering & Scale', desc: '24 Regime-A features + 6 strictly past causal lags (Regime B). Fold-local StandardScaler + OHE.', owner: 'Priti Pragya Pradhan (25E116D30) · src/features.py' }},
  'n-track-a': {{ title: 'Branch A: XGB + HistGB Ensemble', desc: '10 models evaluated on 5-fold TimeSeriesSplit CV. Ensemble wins CV (46.36 MAE); HistGB hits 40.08 Test MAE.', owner: 'Pratyush Biswal (25E102B91) · src/models.py & src/tuning.py' }},
  'n-track-b': {{ title: 'Branch B: Decomposed + Causal Lags', desc: 'Separate log1p(casual) + log1p(registered) models + past lags -> MAE 31.10, RMSE 50.56, R² 0.9474.', owner: 'Pratyush Biswal (25E102B91) · src/advanced_modeling.py' }},
  'n-score-a': {{ title: 'Efficiency & Pareto Audit', desc: 'XGBoost serves in 2.79 ms/1k rows at 261.5 KB (82× smaller than Random Forest).', owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/advanced_modeling.py' }},
  'n-score-b': {{ title: 'Conformalized Quantile Regression (CQR)', desc: 'Calibrates P10–P90 intervals (q_hat=9.1), boosting 80% coverage from 57.62% to 71.49%.', owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/advanced_modeling.py' }},
  'n-eval': {{ title: 'Evaluate & FastAPI Service', desc: 'TreeSHAP local attributions, Fleet Shortage Alerts, Batch CSV scoring, and 15 diagnostic figures.', owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/evaluation.py & app.py' }},
}};

let pulseTweens = [];
function drawWires() {{
  const svg = document.getElementById('wires-svg'), mini = document.getElementById('minimap-svg');
  if (!svg) return;
  pulseTweens.forEach(t => t.kill()); pulseTweens = [];
  let pathsHtml = '', miniHtml = '';
  EDGES.forEach(([fromId, toId], idx) => {{
    const a = document.getElementById(fromId), b = document.getElementById(toId);
    if (!a || !b || a.offsetWidth === 0) return;
    const x1 = a.offsetLeft + a.offsetWidth / 2, y1 = a.offsetTop + a.offsetHeight;
    const x2 = b.offsetLeft + b.offsetWidth / 2, y2 = b.offsetTop, cy = (y1 + y2) / 2;
    const d = `M ${{x1}} ${{y1}} C ${{x1}} ${{cy}}, ${{x2}} ${{cy}}, ${{x2}} ${{y2}}`;
    pathsHtml += `<path id="wire-${{idx}}" class="wire-path" d="${{d}}" />`;
    if (!prefersReduced) pathsHtml += `<circle id="pulse-${{idx}}" class="wire-pulse" r="3.5" cx="${{x1}}" cy="${{y1}}" />`;
    miniHtml += `<path d="${{d}}" fill="none" stroke="#94a3b8" stroke-width="3" />`;
  }});
  Object.keys(DEFAULT_POS).forEach(id => {{
    const el = document.getElementById(id);
    if (!el || el.offsetWidth === 0) return;
    const sel = el.classList.contains('is-selected');
    miniHtml += `<rect x="${{el.offsetLeft}}" y="${{el.offsetTop}}" width="${{el.offsetWidth}}" height="${{el.offsetHeight}}" rx="10" fill="${{sel ? '#0284c7' : '#cbd5e1'}}" />`;
  }});
  svg.innerHTML = pathsHtml; if (mini) mini.innerHTML = miniHtml;
  if (!prefersReduced && window.gsap) {{
    EDGES.forEach((_, idx) => {{
      const path = document.getElementById(`wire-${{idx}}`), dot = document.getElementById(`pulse-${{idx}}`);
      if (!path || !dot || !path.getTotalLength) return;
      const len = path.getTotalLength(), obj = {{ t: 0 }};
      pulseTweens.push(gsap.to(obj, {{
        t: 1, duration: 1.9 + (idx % 3) * 0.25, repeat: -1, ease: 'none', delay: idx * 0.16,
        onUpdate: () => {{ const pt = path.getPointAtLength(obj.t * len); dot.setAttribute('cx', pt.x.toFixed(1)); dot.setAttribute('cy', pt.y.toFixed(1)); }}
      }}));
    }});
  }}
}}

function selectNode(id) {{
  document.querySelectorAll('.dag-node').forEach(n => n.classList.toggle('is-selected', n.id === id));
  document.querySelectorAll('.pal-item').forEach(p => p.classList.toggle('is-selected', p.dataset.node === id));
  const info = NODE_DETAILS[id];
  if (info) {{
    document.getElementById('active-node-pill').textContent = 'Selected: ' + info.title;
    document.getElementById('node-detail-body').innerHTML =
      `<h4 style="margin:0 0 6px; color:var(--ink); font-size:14px;">${{info.title}}</h4>` +
      `<p style="margin:0 0 10px; line-height:1.55;">${{info.desc}}</p>` +
      `<div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:var(--cobalt); background:var(--sky-soft); padding:7px 9px; border-radius:7px;">Owner: ${{info.owner}}</div>`;
  }}
  drawWires();
  switchInspector(id === 'n-eval' ? 'sim' : 'props');
}}

document.querySelectorAll('.dag-node').forEach(node => {{
  let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0, moved = false;
  node.addEventListener('mousedown', e => {{ dragging = true; moved = false; sx = e.clientX; sy = e.clientY; ox = node.offsetLeft; oy = node.offsetTop; node.style.zIndex = 20; }});
  window.addEventListener('mousemove', e => {{
    if (!dragging) return;
    const dx = (e.clientX - sx) / zoomLevel, dy = (e.clientY - sy) / zoomLevel;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
    node.style.left = Math.max(10, ox + dx) + 'px'; node.style.top = Math.max(40, oy + dy) + 'px'; drawWires();
  }});
  window.addEventListener('mouseup', () => {{ if (!dragging) return; dragging = false; node.style.zIndex = ''; if (!moved) selectNode(node.id); }});
}});

function setZoom(val) {{ zoomLevel = Math.max(0.65, Math.min(1.25, val)); document.getElementById('canvas-stage').style.transform = `scale(${{zoomLevel}})`; document.getElementById('zoom-label').textContent = Math.round(zoomLevel * 100) + '%'; }}
function resetPositions() {{ Object.entries(DEFAULT_POS).forEach(([id, pos]) => {{ const el = document.getElementById(id); if (el) {{ el.style.left = pos.left + 'px'; el.style.top = pos.top + 'px'; }} }}); setZoom(1.0); drawWires(); }}
function filterPalette(q) {{ const s = q.trim().toLowerCase(); document.querySelectorAll('.pal-item').forEach(b => b.style.display = b.textContent.toLowerCase().includes(s) ? 'flex' : 'none'); }}
function switchInspector(tab) {{
  ['sim', 'batch', 'props'].forEach(t => {{
    document.getElementById('itab-' + t).classList.toggle('is-active', tab === t);
    document.getElementById('insp-' + t).style.display = tab === t ? 'block' : 'none';
  }});
}}
function animatePipelineExecution() {{
  if (currentPage !== 'studio') goPage('studio');
  if (prefersReduced || !window.gsap) return;
  const order = ['n-data','n-split','n-feat','n-track-a','n-track-b','n-score-a','n-score-b','n-eval'];
  const tl = gsap.timeline({{ onComplete: () => document.querySelectorAll('.wire-path').forEach(w => w.classList.remove('is-active')) }});
  order.forEach((id, idx) => {{
    const el = document.getElementById(id);
    tl.call(() => {{ el.classList.add('is-running'); selectNode(id); document.querySelectorAll('.wire-path').forEach((w, wi) => w.classList.toggle('is-active', wi <= idx)); }})
      .fromTo(el, {{ scale: 0.97 }}, {{ scale: 1.03, duration: 0.16, yoyo: true, repeat: 1, ease: 'power2.out' }})
      .call(() => el.classList.remove('is-running'));
  }});
}}

function setRegime(reg) {{
  activeRegime = reg;
  document.getElementById('reg-btn-a').classList.toggle('is-active', reg === 'A');
  document.getElementById('reg-btn-b').classList.toggle('is-active', reg === 'B');
  document.getElementById('regime-b-lags').style.display = reg === 'B' ? 'block' : 'none';
  onInputChange(true);
}}

function readState() {{
  return {{
    season: +document.getElementById('season').value, yr: 1,
    mnth: +document.getElementById('mnth').value, hr: +document.getElementById('hr').value,
    holiday: +document.getElementById('holiday').value,
    weekday: +document.getElementById('workingday').value ? 2 : 6,
    workingday: +document.getElementById('workingday').value,
    weathersit: +document.getElementById('weathersit').value,
    temp_c: +document.getElementById('temp_c').value,
    hum_pct: +document.getElementById('hum_pct').value,
    wind_kmh: +document.getElementById('wind_kmh').value,
    regime: activeRegime,
    lag_1h: +document.getElementById('lag_1h').value,
    lag_2h: +document.getElementById('lag_1h').value * 0.9,
    lag_24h: +document.getElementById('lag_24h').value,
    fleet_capacity: +document.getElementById('fleet_capacity').value,
  }};
}}
function syncReadouts(s) {{
  document.getElementById('hr_v').textContent = String(s.hr).padStart(2, '0') + ':00';
  document.getElementById('temp_v').textContent = s.temp_c + '°C';
  document.getElementById('hum_v').textContent = s.hum_pct + '%';
  document.getElementById('wind_v').textContent = s.wind_kmh + ' km/h';
  document.getElementById('cap_v').textContent = s.fleet_capacity + ' bikes';
  document.getElementById('l1_v').textContent = s.lag_1h;
  document.getElementById('l24_v').textContent = s.lag_24h;
}}
function animateKpi(elId, fromVal, toVal) {{
  const el = document.getElementById(elId);
  if (prefersReduced || !window.gsap) {{ el.textContent = toVal.toFixed(1); return; }}
  const obj = {{ val: fromVal }};
  gsap.to(obj, {{ val: toVal, duration: 0.34, ease: 'power2.out', onUpdate: () => {{ el.textContent = obj.val.toFixed(1); }} }});
}}
function renderShap(contribs) {{
  const box = document.getElementById('shap-list');
  if (!contribs || !contribs.length) {{ box.innerHTML = ''; return; }}
  const maxAbs = Math.max(1, ...contribs.map(c => Math.abs(c.impact)));
  box.innerHTML = contribs.map(c => {{
    const pct = Math.min(100, (Math.abs(c.impact) / maxAbs) * 100).toFixed(1);
    const pos = c.impact >= 0;
    const color = pos ? '#059669' : '#dc2626';
    const sign = pos ? '+' : '';
    return `<div class='shap-row'><span style='font-family:JetBrains Mono; overflow:hidden; text-overflow:ellipsis;'>${{c.feature}}</span>` +
           `<div class='shap-track'><div class='shap-bar' style='width:${{pct}}%; background:${{color}};'></div></div>` +
           `<span style='text-align:right; font-family:JetBrains Mono; color:${{color}};'>${{sign}}${{c.impact}}</span></div>`;
  }}).join('');
}}
function renderSvg(curve, activeHr, animateDraw) {{
  const svg = document.getElementById('day-svg');
  const W = 360, H = 130, padL = 30, padR = 10, padT = 10, padB = 20;
  const maxY = Math.max(100, curve.fleet_capacity * 1.1, ...curve.p90) * 1.06;
  const xOf = h => padL + (h / 23) * (W - padL - padR);
  const yOf = v => padT + (1 - v / maxY) * (H - padT - padB);
  let grid = '';
  for (let i = 0; i <= 3; i++) {{
    const val = Math.round((maxY / 3) * i), y = yOf(val);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-width="1" />`;
    grid += `<text x="${{padL - 4}}" y="${{y + 3}}" text-anchor="end" font-size="8.5" fill="#64748b" font-family="JetBrains Mono">${{val}}</text>`;
  }}
  for (let h = 0; h < 24; h += 6) grid += `<text x="${{xOf(h)}}" y="${{H - 5}}" text-anchor="middle" font-size="8.5" fill="#64748b" font-family="JetBrains Mono">${{String(h).padStart(2,'0')}}</text>`;
  const capY = yOf(curve.fleet_capacity);
  const capLine = `<line x1="${{padL}}" y1="${{capY}}" x2="${{W - padR}}" y2="${{capY}}" stroke="#dc2626" stroke-dasharray="3,3" stroke-width="1.2" />`;
  const upper = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p90[i]).toFixed(1)}}`);
  const lower = curve.hours.slice().reverse().map((h, idx) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p10[23 - idx]).toFixed(1)}}`);
  const band = `<polygon points="${{upper.concat(lower).join(' ')}}" fill="rgba(2, 132, 199, 0.16)" />`;
  const line = `<polyline id="curve-line" fill="none" stroke="#0f4c81" stroke-width="2.2" points="${{curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.total[i]).toFixed(1)}}`).join(' ')}}" />`;
  const ax = xOf(activeHr), ay = yOf(curve.total[activeHr]);
  const marker = `<line x1="${{ax}}" y1="${{padT}}" x2="${{ax}}" y2="${{H - padB}}" stroke="#d97706" stroke-dasharray="2.5,2.5" /><circle cx="${{ax}}" cy="${{ay}}" r="4" fill="#d97706" stroke="#fff" stroke-width="1.5" />`;
  svg.innerHTML = grid + band + capLine + line + marker;

  const badge = document.getElementById('shortage-badge');
  const nShort = curve.shortage_hours ? curve.shortage_hours.length : 0;
  badge.textContent = nShort > 0 ? `⚠ ${{nShort}}h > capacity` : '✓ Within capacity';
  badge.style.color = nShort > 0 ? '#dc2626' : '#059669';

  if (animateDraw && !prefersReduced && window.gsap) {{
    const poly = document.getElementById('curve-line');
    if (poly && poly.getTotalLength) {{
      const len = poly.getTotalLength();
      gsap.fromTo(poly, {{ strokeDasharray: len, strokeDashoffset: len }}, {{ strokeDashoffset: 0, duration: 0.55, ease: 'power2.out' }});
    }}
  }}
}}

let simController = null;
let simDebounceTimer = null;
const REPLAY_CACHE = new Map();
const CODE_CACHE = new Map();

async function _executePrediction(refreshCurve) {{
  if (simController) simController.abort();
  simController = new AbortController();
  const signal = simController.signal;
  const s = readState();
  try {{
    const pReq = fetch('/api/predict', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s), signal }});
    const cReq = (refreshCurve || !cachedCurve)
      ? fetch('/api/day_curve', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s), signal }})
      : null;

    const pRes = await pReq;
    const d = await pRes.json();
    animateKpi('total', currentTotals.total, d.total);
    animateKpi('registered', currentTotals.reg, d.registered);
    animateKpi('casual', currentTotals.cas, d.casual);
    currentTotals = {{ total: d.total, reg: d.registered, cas: d.casual }};
    document.getElementById('interval').textContent = `CQR: [${{d.p10}}, ${{d.p90}}]`;
    const sum = Math.max(0.1, d.total);
    document.getElementById('reg_share').textContent = Math.round((d.registered / sum) * 100) + '% share';
    document.getElementById('cas_share').textContent = Math.round((d.casual / sum) * 100) + '% share';
    const advBox = document.getElementById('advisory-box');
    advBox.className = 'advisory' + (d.status_level === 'surge' ? ' surge' : '');
    document.getElementById('advisory').textContent = d.advisory;
    renderShap(d.contribs);

    let shouldDraw = false;
    if (cReq) {{
      const cRes = await cReq;
      cachedCurve = await cRes.json();
      shouldDraw = true;
    }}
    renderSvg(cachedCurve, s.hr, shouldDraw);
  }} catch (err) {{
    if (err && err.name === 'AbortError') return;
  }}
}}

function onInputChange(refreshCurve) {{
  syncReadouts(readState());
  if (cachedCurve && !refreshCurve) renderSvg(cachedCurve, +document.getElementById('hr').value, false);
  clearTimeout(simDebounceTimer);
  if (refreshCurve) {{
    _executePrediction(true);
  }} else {{
    simDebounceTimer = setTimeout(() => _executePrediction(false), 35);
  }}
}}

function applyPreset(hr, season, mnth, wd, hol, ws, temp, hum, wind) {{
  document.getElementById('hr').value = hr; document.getElementById('season').value = season;
  document.getElementById('mnth').value = mnth; document.getElementById('workingday').value = wd;
  document.getElementById('holiday').value = hol; document.getElementById('weathersit').value = ws;
  document.getElementById('temp_c').value = temp; document.getElementById('hum_pct').value = hum;
  document.getElementById('wind_kmh').value = wind;
  onInputChange(true);
}}

async function uploadCsvBatch(e) {{
  e.preventDefault();
  const input = document.getElementById('csv-file');
  const status = document.getElementById('csv-status');
  if (!input.files.length) return;
  status.textContent = 'Scoring uploaded rows…';
  const fd = new FormData();
  fd.append('file', input.files[0]);
  const res = await fetch('/api/predict_csv', {{ method: 'POST', body: fd }});
  if (!res.ok) {{
    const err = await res.json();
    status.textContent = 'Error: ' + (err.detail || 'Upload failed');
    return;
  }}
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'SmartRide_scored.csv'; a.click();
  URL.revokeObjectURL(url);
  status.textContent = '✓ Downloaded SmartRide_scored.csv!';
}}

// TIME-MACHINE REPLAY
async function loadReplay(dateStr) {{
  document.getElementById('replay-date').value = dateStr;
  let d = REPLAY_CACHE.get(dateStr);
  if (!d) {{
    const res = await fetch('/api/replay?date=' + encodeURIComponent(dateStr));
    if (!res.ok) {{
      document.getElementById('replay-metrics').textContent = 'No records for ' + dateStr;
      return;
    }}
    d = await res.json();
    REPLAY_CACHE.set(dateStr, d);
  }}
  document.getElementById('replay-metrics').textContent =
    `${{d.date}} · Regime A MAE: ${{d.mae_a}} bikes/hr · Regime B (Causal Lags) MAE: ${{d.mae_b}} bikes/hr`;

  const svg = document.getElementById('replay-svg');
  const W = 920, H = 220, padL = 42, padR = 16, padT = 18, padB = 28;
  const maxY = Math.max(80, ...d.actual, ...d.regime_a, ...d.regime_b, ...(d.p90 || [0])) * 1.08;
  const xOf = h => padL + (h / 23) * (W - padL - padR);
  const yOf = v => padT + (1 - v / maxY) * (H - padT - padB);

  let out = '';
  for (let i = 0; i <= 4; i++) {{
    const val = Math.round((maxY / 4) * i), y = yOf(val);
    out += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#e2e8f0" />`;
    out += `<text x="${{padL - 6}}" y="${{y + 4}}" text-anchor="end" font-size="10" fill="#64748b" font-family="JetBrains Mono">${{val}}</text>`;
  }}
  for (let h = 0; h < 24; h += 2) {{
    out += `<text x="${{xOf(h)}}" y="${{H - 8}}" text-anchor="middle" font-size="10" fill="#64748b" font-family="JetBrains Mono">${{String(h).padStart(2,'0')}}:00</text>`;
  }}
  if (d.p90 && d.p90.length === d.hours.length) {{
    const up = d.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(d.p90[i]).toFixed(1)}}`);
    const lo = d.hours.slice().reverse().map((h, idx) => `${{xOf(h).toFixed(1)}},${{yOf(d.p10[d.hours.length - 1 - idx]).toFixed(1)}}`);
    out += `<polygon points="${{up.concat(lo).join(' ')}}" fill="rgba(2,132,199,0.14)" />`;
  }}
  const poly = (arr, color, dash) => `<polyline fill="none" stroke="${{color}}" stroke-width="2.4" ${{(dash ? `stroke-dasharray="${{dash}}"` : '')}} points="${{d.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(arr[i]).toFixed(1)}}`).join(' ')}}" />`;
  out += poly(d.actual, '#0f172a', '');
  out += poly(d.regime_a, '#0284c7', '5,4');
  out += poly(d.regime_b, '#059669', '');
  out += `<text x="${{padL + 8}}" y="14" font-size="11" font-weight="700" fill="#0f172a">— Actual cnt</text>`;
  out += `<text x="${{padL + 105}}" y="14" font-size="11" font-weight="700" fill="#0284c7">-- Regime A</text>`;
  out += `<text x="${{padL + 205}}" y="14" font-size="11" font-weight="700" fill="#059669">— Regime B (Lags)</text>`;
  svg.innerHTML = out;
}}

function selectFigure(src, btn) {{
  document.getElementById('fig-preview').src = src;
  document.querySelectorAll('.fig-chip').forEach(c => c.classList.toggle('is-active', c === btn));
}}
function scrambleText(el) {{
  if (prefersReduced) return;
  const target = el.dataset.text || el.textContent, glyphs = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  let iter = 0; clearInterval(el._timer);
  el._timer = setInterval(() => {{
    el.textContent = target.split('').map((ch, idx) => ch === ' ' ? ' ' : (idx < iter ? target[idx] : glyphs[Math.floor(Math.random() * glyphs.length)])).join('');
    if (iter >= target.length) clearInterval(el._timer);
    iter += 0.6;
  }}, 22);
}}

function escapeHtml(s) {{
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}}

function filterCodeModules(team, btn) {{
  document.querySelectorAll('#code-filters .filter-pill').forEach(b => b.classList.toggle('is-active', b === btn));
  let firstVisible = null;
  document.querySelectorAll('#code-nav .code-file-btn').forEach(b => {{
    const teams = (b.dataset.team || '').split(' ');
    const show = team === 'all' || teams.includes(team);
    b.style.display = show ? 'block' : 'none';
    if (show && !firstVisible) firstVisible = b;
  }});
  if (firstVisible) loadCodeModule(firstVisible.dataset.key, firstVisible);
}}

async function loadCodeModule(moduleKey, btn) {{
  codeLoadedOnce = true;
  document.querySelectorAll('#code-nav .code-file-btn').forEach(b => b.classList.toggle('is-active', b === btn));
  const scrollEl = document.getElementById('code-scroll');
  let d = CODE_CACHE.get(moduleKey);
  if (!d) {{
    scrollEl.innerHTML = '<div style="padding:14px; color:#94a3b8;">Loading live file...</div>';
  }}
  try {{
    if (!d) {{
      const res = await fetch('/api/code/' + encodeURIComponent(moduleKey));
      d = await res.json();
      if (!res.ok) throw new Error(d.detail || 'Could not load module');
      CODE_CACHE.set(moduleKey, d);
    }}
    document.getElementById('code-stage-badge').textContent = `${{d.stage}} · ${{d.file}}`;
    document.getElementById('code-owner-heading').textContent = `${{d.owner}} — ${{d.role}}`;
    document.getElementById('code-line-count').textContent = `${{d.line_count}} lines`;
    document.getElementById('code-viva-note').innerHTML = `<strong>Examiner Script:</strong> ${{escapeHtml(d.viva_note)}}`;
    document.getElementById('code-filepath').textContent = d.file;
    document.getElementById('code-highlights').innerHTML = (d.highlights || [])
      .map(h => `<div class="fn-card"><code>${{escapeHtml(h.fn)}}</code><p>${{escapeHtml(h.desc)}}</p></div>`)
      .join('');
    const lines = (d.code || '').split('\\n');
    scrollEl.innerHTML = lines
      .map((line, i) => `<div class="code-line"><span class="ln">${{i + 1}}</span><span class="lc">${{escapeHtml(line)}}</span></div>`)
      .join('');
  }} catch (err) {{
    scrollEl.innerHTML = `<div style="padding:14px; color:#f87171;">Error: ${{escapeHtml(err.message)}}</div>`;
  }}
}}

window.addEventListener('DOMContentLoaded', () => {{
  const hashPage = (window.location.hash || '').replace('#', '');
  goPage(PAGE_ORDER.includes(hashPage) ? hashPage : 'hub');
  selectNode('n-data');
  switchInspector('sim');
  onInputChange(true);
  if (!prefersReduced && window.gsap) {{
    document.querySelectorAll('.hub-kpi .val[data-count]').forEach(el => {{
      const target = parseFloat(el.dataset.count), dec = parseInt(el.dataset.decimals || '0', 10), suffix = el.dataset.suffix || '';
      const obj = {{ val: 0 }};
      gsap.to(obj, {{ val: target, duration: 1.15, ease: 'power2.out', onUpdate: () => {{ el.textContent = obj.val.toFixed(dec) + suffix; }} }});
    }});
  }}
}});
window.addEventListener('resize', () => {{
  const activePill = document.querySelector('.pill-btn.is-active');
  if (activePill) movePill(activePill, true);
  if (currentPage === 'studio') drawWires();
}});
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
