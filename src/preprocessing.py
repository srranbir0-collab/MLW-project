"""
Member 2 Module: Leakage-Safe Splitting, Preprocessing, and Feature Selection.

Ensures chronological ordering, fits scaling/encoding strictly on training partitions,
exports before/after transformation samples for Ch. 5, and evaluates feature selection.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TABLES_DIR, TARGET_COL, TRAIN_DEV_RATIO
from src.features import RAW_PREDICTOR_COLS, engineer_features

CATEGORICAL_COLS = ["time_period"]


def load_chronological_dataset(csv_path) -> pd.DataFrame:
    """Load hour.csv sorted chronologically by date, hour, and record ID."""
    df = pd.read_csv(csv_path)
    df = df.sort_values(["dteday", "hr", "instant"]).reset_index(drop=True)
    return df


def split_chronological(df: pd.DataFrame, dev_ratio: float = TRAIN_DEV_RATIO):
    """
    Split sorted hourly data chronologically into development and final held-out test sets.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (dev_df, test_df) where every test timestamp strictly succeeds dev timestamps.
    """
    split_idx = int(len(df) * dev_ratio)
    dev_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    return dev_df, test_df


def build_preprocessor(feature_columns: list[str], use_categorical: bool = True) -> ColumnTransformer:
    """
    Build a ColumnTransformer that scales numeric features and one-hot encodes time_period.
    All parameters are learned strictly from training data when .fit() is called.
    """
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_columns] if use_categorical else []
    num_cols = [c for c in feature_columns if c not in cat_cols]

    transformers = [("num", StandardScaler(), num_cols)]
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_feature_matrices(dev_df: pd.DataFrame, test_df: pd.DataFrame):
    """Engineer features and separate targets for development and held-out test sets."""
    X_dev = engineer_features(dev_df)
    y_dev = dev_df[TARGET_COL].to_numpy(dtype=float)

    X_test = engineer_features(test_df)
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    X_dev_raw = dev_df[RAW_PREDICTOR_COLS].copy()
    X_test_raw = test_df[RAW_PREDICTOR_COLS].copy()

    return X_dev, y_dev, X_test, y_test, X_dev_raw, X_test_raw


def export_preprocessing_artifacts(X_dev: pd.DataFrame, y_dev) -> None:
    """
    Fit preprocessing on development data only and export Ch. 5 documentation tables:
    - scaling_before_after_sample.csv
    - encoding_sample.csv
    - feature_selection_scores.csv
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cols = list(X_dev.columns)
    preprocessor = build_preprocessor(cols, use_categorical=True)
    X_transformed = preprocessor.fit_transform(X_dev)
    transformed_names = list(preprocessor.get_feature_names_out())

    # 1. Scaling comparison sample (first 5 rows, key numeric features)
    sample_num_cols = ["hr", "temp", "hum", "windspeed", "temp_hum_interaction"]
    before_df = X_dev[sample_num_cols].head(5).copy()
    before_df.columns = [f"{c}_raw" for c in sample_num_cols]

    trans_df = pd.DataFrame(X_transformed, columns=transformed_names)
    after_df = trans_df[[f"num__{c}" for c in sample_num_cols]].head(5).round(4)
    after_df.columns = [f"{c}_scaled" for c in sample_num_cols]
    pd.concat([before_df.reset_index(drop=True), after_df.reset_index(drop=True)], axis=1).to_csv(
        TABLES_DIR / "scaling_before_after_sample.csv", index=False
    )

    # 2. One-Hot encoding sample for time_period
    sample_indices = [0, 8, 13, 18]  # night, morning, afternoon, evening examples
    enc_raw = X_dev.iloc[sample_indices][["hr", "time_period"]].reset_index(drop=True)
    ohe_cols = [c for c in transformed_names if c.startswith("cat__")]
    enc_ohe = trans_df.iloc[sample_indices][ohe_cols].reset_index(drop=True).astype(int)
    pd.concat([enc_raw, enc_ohe], axis=1).to_csv(
        TABLES_DIR / "encoding_sample.csv", index=False
    )

    # 3. Univariate statistical feature ranking (SelectKBest f_regression on dev only)
    selector = SelectKBest(score_func=f_regression, k="all")
    selector.fit(X_transformed, y_dev)
    fs_df = pd.DataFrame(
        {
            "transformed_feature": transformed_names,
            "f_score": selector.scores_,
            "p_value": selector.pvalues_,
        }
    ).sort_values("f_score", ascending=False)
    fs_df.to_csv(TABLES_DIR / "feature_selection_scores.csv", index=False)
