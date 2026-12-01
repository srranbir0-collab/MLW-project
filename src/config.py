"""Central configuration for Project 6: Predicting Bike Rental Demand."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODEL_PATH = OUTPUTS_DIR / "best_model_pipeline.joblib"
LOG_PATH = OUTPUTS_DIR / "execution_log.txt"

RANDOM_STATE = 42
TRAIN_DEV_RATIO = 0.80  # Chronological 80% dev / 20% held-out test
CV_SPLITS = 5

TARGET_COL = "cnt"
LEAKAGE_AND_ID_COLS = ["instant", "dteday", "casual", "registered"]

SEASON_LABELS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER_LABELS = {
    1: "Clear / Few clouds",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Fog",
}
WEEKDAY_LABELS = {
    0: "Sun",
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
}
