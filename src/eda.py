"""
Member 1 Module: Exploratory Data Analysis (EDA) & Data Quality Audit.

Generates all Ch. 4 documentation tables (including explicit data types, mode,
variance, and data quality audit) and publication-quality EDA plots.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    FIGURES_DIR,
    SEASON_LABELS,
    TABLES_DIR,
    TARGET_COL,
    WEATHER_LABELS,
    WEEKDAY_LABELS,
)

sns.set_theme(style="whitegrid", context="notebook")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_eda(df: pd.DataFrame, data_path: Path) -> dict:
    """Compute EDA statistics, data quality audit tables, and 6 visual figures."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Dataset overview summary
    summary = pd.DataFrame(
        [
            ("System", "Capital Bikeshare, Washington, D.C. (UCI Repository)"),
            ("Date Range", f"{df['dteday'].min()} to {df['dteday'].max()}"),
            ("Records", str(len(df))),
            ("Columns", str(df.shape[1])),
            ("Missing Values", str(int(df.isna().sum().sum()))),
            ("Exact Duplicates", str(int(df.duplicated().sum()))),
            ("Target Variable", f"{TARGET_COL} (= casual + registered)"),
            ("Leakage Columns Excluded", "instant, dteday, casual, registered"),
            ("SHA-256 (hour.csv)", _sha256_file(data_path)),
        ],
        columns=["Property", "Value"],
    )
    summary.to_csv(TABLES_DIR / "dataset_summary.csv", index=False)

    # 2. Attribute schema WITH explicit data types (Ch. 4.2 requirement)
    attr_meta = {
        "instant": ("Identifier", "Record index"),
        "dteday": ("Temporal", "Observation calendar date (YYYY-MM-DD)"),
        "season": ("Calendar (Categorical)", "1: Winter, 2: Spring, 3: Summer, 4: Fall"),
        "yr": ("Calendar (Binary)", "Year indicator (0: 2011, 1: 2012)"),
        "mnth": ("Calendar (Ordinal)", "Month of year (1-12)"),
        "hr": ("Calendar (Ordinal)", "Hour of day (0-23)"),
        "holiday": ("Calendar (Binary)", "Public holiday indicator (0: No, 1: Yes)"),
        "weekday": ("Calendar (Ordinal)", "Day of week (0: Sunday .. 6: Saturday)"),
        "workingday": ("Calendar (Binary)", "Working day indicator (1: neither weekend nor holiday)"),
        "weathersit": ("Weather (Categorical)", "1: Clear, 2: Mist/Cloudy, 3: Light Snow/Rain, 4: Heavy Rain"),
        "temp": ("Weather (Continuous)", "Normalized ambient temperature (divided by 41 C)"),
        "atemp": ("Weather (Continuous)", "Normalized apparent temperature (divided by 50 C)"),
        "hum": ("Weather (Continuous)", "Normalized relative humidity (divided by 100)"),
        "windspeed": ("Weather (Continuous)", "Normalized wind speed (divided by 67)"),
        "casual": ("Target Component (Leakage)", "Count of non-registered user rentals (excluded)"),
        "registered": ("Target Component (Leakage)", "Count of registered user rentals (excluded)"),
        "cnt": ("Target (Integer Count)", "Total hourly bicycle rentals (casual + registered)"),
    }
    schema_rows = []
    for col in df.columns:
        group, desc = attr_meta[col]
        schema_rows.append(
            {
                "Attribute": col,
                "Pandas Dtype": str(df[col].dtype),
                "Feature Group": group,
                "Unique Values": int(df[col].nunique()),
                "Description": desc,
            }
        )
    pd.DataFrame(schema_rows).to_csv(TABLES_DIR / "attribute_schema.csv", index=False)

    # 3. Target variable descriptive stats INCLUDING mode & variance (Ch. 4.5 requirement)
    y = df[TARGET_COL]
    mode_val = float(y.mode().iloc[0])
    target_stats = pd.DataFrame(
        [
            ("Count", int(y.count())),
            ("Mean", round(float(y.mean()), 4)),
            ("Median", round(float(y.median()), 4)),
            ("Mode", round(mode_val, 4)),
            ("Standard Deviation", round(float(y.std(ddof=1)), 4)),
            ("Variance", round(float(y.var(ddof=1)), 4)),
            ("Minimum", int(y.min())),
            ("Lower Quartile (25%)", round(float(y.quantile(0.25)), 4)),
            ("Upper Quartile (75%)", round(float(y.quantile(0.75)), 4)),
            ("Maximum", int(y.max())),
            ("Skewness", round(float(y.skew()), 4)),
        ],
        columns=["Statistic", "Value"],
    )
    target_stats.to_csv(TABLES_DIR / "target_statistics.csv", index=False)

    # 4. Data quality audit (missing %, IQR outlier count per numeric column)
    quality_rows = []
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        quality_rows.append(
            {
                "Column": col,
                "Missing Count": int(s.isna().sum()),
                "Missing %": round(float(s.isna().mean() * 100), 2),
                "Min": round(float(s.min()), 4),
                "Max": round(float(s.max()), 4),
                "IQR Outlier Count": outliers,
                "IQR Outlier %": round(outliers / len(df) * 100, 2),
            }
        )
    pd.DataFrame(quality_rows).to_csv(TABLES_DIR / "data_quality_audit.csv", index=False)

    # 5. Generate 6 clean EDA plots
    _plot_target_distribution(df)
    _plot_hourly_profile(df)
    _plot_weekday_hour_heatmap(df)
    _plot_seasonal_and_yearly(df)
    _plot_weather_and_temp(df)
    _plot_correlation_heatmap(df)

    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "cnt_mean": float(y.mean()),
        "cnt_median": float(y.median()),
        "cnt_mode": mode_val,
        "cnt_std": float(y.std(ddof=1)),
        "cnt_var": float(y.var(ddof=1)),
    }


def _plot_target_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(df[TARGET_COL], bins=45, kde=True, color="#1f6f8b", ax=ax)
    mean_v = df[TARGET_COL].mean()
    med_v = df[TARGET_COL].median()
    ax.axvline(med_v, color="#e07a5f", linestyle="-", linewidth=2, label=f"Median ({med_v:.0f})")
    ax.axvline(mean_v, color="#3d405b", linestyle="--", linewidth=2, label=f"Mean ({mean_v:.1f})")
    ax.set_title("Hourly Bike Rental Demand Distribution (cnt)")
    ax.set_xlabel("Total Rentals per Hour (cnt)")
    ax.set_ylabel("Number of Observed Hours")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_target_distribution.png", dpi=200)
    plt.close(fig)


def _plot_hourly_profile(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    work_df = df.copy()
    work_df["Day Type"] = work_df["workingday"].map({1: "Working Day", 0: "Weekend / Holiday"})
    sns.lineplot(
        data=work_df,
        x="hr",
        y=TARGET_COL,
        hue="Day Type",
        estimator="mean",
        errorbar=("ci", 95),
        marker="o",
        palette={"Working Day": "#1f6f8b", "Weekend / Holiday": "#e07a5f"},
        ax=ax,
    )
    ax.set_title("Mean Hourly Demand: Working Days vs. Weekends/Holidays")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Mean Hourly Rentals (cnt)")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_hourly_demand_profile.png", dpi=200)
    plt.close(fig)


def _plot_weekday_hour_heatmap(df: pd.DataFrame) -> None:
    pivot = df.pivot_table(index="weekday", columns="hr", values=TARGET_COL, aggfunc="mean")
    pivot.index = [WEEKDAY_LABELS[i] for i in pivot.index]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    sns.heatmap(pivot, cmap="YlGnBu", cbar_kws={"label": "Mean Hourly Rentals"}, ax=ax)
    ax.set_title("Hour-by-Weekday Mobility Heatmap")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Day of Week")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_weekday_hour_heatmap.png", dpi=200)
    plt.close(fig)


def _plot_seasonal_and_yearly(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    season_df = df.groupby("season", as_index=False)[TARGET_COL].mean()
    season_df["Season Name"] = season_df["season"].map(SEASON_LABELS)
    sns.barplot(
        data=season_df,
        x="Season Name",
        y=TARGET_COL,
        hue="Season Name",
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    for bar in axes[0].patches:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}", ha="center", fontsize=9)
    axes[0].set_title("Mean Hourly Rentals by UCI Season")
    axes[0].set_xlabel("Season")
    axes[0].set_ylabel("Mean Rentals / Hour")

    yr_df = df.groupby(["yr", "mnth"], as_index=False)[TARGET_COL].mean()
    yr_df["Year"] = yr_df["yr"].map({0: "2011", 1: "2012"})
    sns.lineplot(
        data=yr_df,
        x="mnth",
        y=TARGET_COL,
        hue="Year",
        marker="o",
        palette={"2011": "#1f6f8b", "2012": "#6b4c9a"},
        ax=axes[1],
    )
    axes[1].set_title("Monthly Demand Evolution (2011 vs. 2012)")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Mean Rentals / Hour")
    axes[1].set_xticks(range(1, 13))

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_seasonal_and_yearly_trends.png", dpi=200)
    plt.close(fig)


def _plot_weather_and_temp(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    w_df = df.groupby("weathersit", as_index=False).agg(mean_cnt=(TARGET_COL, "mean"), n=(TARGET_COL, "count"))
    w_df["Weather"] = w_df["weathersit"].map(WEATHER_LABELS)
    sns.barplot(data=w_df, x="Weather", y="mean_cnt", hue="Weather", palette="mako", legend=False, ax=axes[0])
    for bar, (_, row) in zip(axes[0].patches, w_df.iterrows()):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 3,
            f"{h:.0f}\n(n={int(row['n'])})",
            ha="center",
            fontsize=8,
        )
    axes[0].set_title("Mean Demand by Weather Situation")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean Rentals / Hour")
    axes[0].tick_params(axis="x", rotation=15)

    binned = df.assign(temp_bin=pd.cut(df["temp"], bins=15)).groupby("temp_bin", observed=True)[TARGET_COL].mean()
    centers = [interval.mid for interval in binned.index]
    axes[1].plot(centers, binned.values, marker="o", color="#1f6f8b", linewidth=2)
    axes[1].set_title("Binned Temperature Response Curve")
    axes[1].set_xlabel("Normalized Ambient Temperature (temp)")
    axes[1].set_ylabel("Mean Rentals / Hour")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_weather_and_temp_impact.png", dpi=200)
    plt.close(fig)


def _plot_correlation_heatmap(df: pd.DataFrame) -> None:
    cols = ["cnt", "hr", "workingday", "holiday", "temp", "atemp", "hum", "windspeed", "weathersit", "yr"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Pearson Correlation Matrix (Raw Numeric Attributes)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_correlation_heatmap.png", dpi=200)
    plt.close(fig)
