"""
Member 2 Module: Feature Engineering (Regime A: Calendar+Weather & Regime B: Causal Lags).

Constructs cyclical, behavioral, and weather-interaction predictors (Regime A), plus
strictly causal historical lag/rolling demand features (Regime B) for short-term dispatch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


RAW_PREDICTOR_COLS = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]


def _map_time_period(hour: int) -> str:
    """Bucket hour of day (0-23) into four behavioral periods."""
    if 6 <= hour <= 11:
        return "morning"
    if 12 <= hour <= 16:
        return "afternoon"
    if 17 <= hour <= 20:
        return "evening"
    return "night"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Regime A domain-driven temporal, cyclical, behavioral, and weather-interaction
    features without using any historical target lags.
    """
    feat = df[RAW_PREDICTOR_COLS].copy()

    # 1. Cyclical encodings preserve wrap-around adjacency (e.g., 23:00 -> 00:00)
    feat["hr_sin"] = np.sin(2.0 * np.pi * feat["hr"] / 24.0)
    feat["hr_cos"] = np.cos(2.0 * np.pi * feat["hr"] / 24.0)
    feat["weekday_sin"] = np.sin(2.0 * np.pi * feat["weekday"] / 7.0)
    feat["weekday_cos"] = np.cos(2.0 * np.pi * feat["weekday"] / 7.0)
    feat["mnth_sin"] = np.sin(2.0 * np.pi * (feat["mnth"] - 1) / 12.0)
    feat["mnth_cos"] = np.cos(2.0 * np.pi * (feat["mnth"] - 1) / 12.0)

    # 2. Behavioral commuting and weekend indicators
    feat["is_weekend"] = feat["weekday"].isin([0, 6]).astype(int)
    feat["is_rush_hour"] = (
        (feat["workingday"] == 1)
        & (feat["hr"].isin([7, 8, 9, 16, 17, 18, 19]))
    ).astype(int)
    feat["time_period"] = feat["hr"].map(_map_time_period)

    # 3. Environmental interaction features
    feat["temp_hum_interaction"] = feat["temp"] * feat["hum"]
    feat["temp_wind_interaction"] = feat["temp"] * feat["windspeed"]
    feat["temp_feel_gap"] = feat["temp"] - feat["atemp"]

    return feat


def engineer_causal_lag_features(full_sorted_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Regime B (Short-Term Operational Dispatch) features by augmenting Regime A
    with strictly causal past demand signals (shifted by >= 1 hour so zero leakage occurs).
    """
    feat = engineer_features(full_sorted_df)
    cnt = full_sorted_df["cnt"].astype(float)

    # Strict causal shifts: row t only sees t-1, t-2, t-24 (never t or future)
    shifted_1 = cnt.shift(1)
    feat["lag_1h"] = shifted_1
    feat["lag_2h"] = cnt.shift(2)
    feat["lag_24h"] = cnt.shift(24)
    feat["rolling_mean_3h"] = shifted_1.rolling(window=3, min_periods=1).mean()
    feat["rolling_std_3h"] = shifted_1.rolling(window=3, min_periods=1).std().fillna(0.0)
    feat["rolling_mean_24h"] = shifted_1.rolling(window=24, min_periods=1).mean()
    return feat


def get_engineered_feature_catalog() -> pd.DataFrame:
    """Return a structured taxonomy table of all predictors for report documentation."""
    rows = [
        ("Calendar (Raw)", "season, yr, mnth, hr, holiday, weekday, workingday", 7, "Source fields"),
        ("Weather (Raw)", "weathersit, temp, atemp, hum, windspeed", 5, "Source fields"),
        ("Cyclical Time", "hr_sin, hr_cos, weekday_sin, weekday_cos, mnth_sin, mnth_cos", 6, "Periodic sin/cos mapping"),
        ("Behavioral", "is_weekend, is_rush_hour, time_period", 3, "Commute & day-part domain rules"),
        ("Weather Interactions", "temp_hum_interaction, temp_wind_interaction, temp_feel_gap", 3, "Nonlinear weather products & thermal gap"),
        ("Causal Demand Lags (Regime B)", "lag_1h, lag_2h, lag_24h, rolling_mean_3h, rolling_std_3h, rolling_mean_24h", 6, "Strictly past (>=1h) operational history"),
    ]
    return pd.DataFrame(rows, columns=["Feature Family", "Predictors", "Count", "Method"])
