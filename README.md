# SmartRide — Predicting Bike Rental Demand (CSE 2793: Machine Learning Workshop 1)

**Course:** CSE 2793 – Machine Learning Workshop 1  
**Project:** Project 6 — Predicting Bike Rental Demand  
**Dataset:** UCI Machine Learning Repository – Bike Sharing Dataset (`hour.csv`, 17,379 hourly records)  
**Department:** CSE / Center for AI & ML, ITER, Siksha 'O' Anusandhan  

---

## Team Members & Equal Work Division

| Member | Ownership | Code Modules | Report Chapters |
| :--- | :--- | :--- | :--- |
| **Swattik Bhattacharjee** | Problem Formulation, Data Audit & EDA | `src/eda.py` | Ch. 1 (Intro), Ch. 4 (Dataset & EDA), References |
| **Priti Pragyan Pradhan** | Leakage-Safe Splitting, Preprocessing & Feature Engineering | `src/features.py`, `src/preprocessing.py` | Ch. 3 (Problem Formulation & Architecture), Ch. 5 (Preprocessing & Feature Engineering) |
| **Pratyush Biswal** | Baselines, Advanced Models & Hyperparameter Tuning | `src/models.py`, `src/tuning.py` | Ch. 2 (Literature Survey), Ch. 6 (Model Development & Implementation) |
| **Soumya Jyoti Ranbir** | Evaluation Metrics, Ablation, Interpretability & Packaging | `src/evaluation.py`, `run_all.py`, `predict.py` | Ch. 7 (Results & Discussion), Ch. 8 (Conclusion), Appendices A & B |

---

## Project Architecture & Methodology

1. **Leakage Prevention:**
   - Excludes `instant`, `dteday`, `casual`, and `registered` (since `casual + registered = cnt`).
   - Uses strict chronological splitting (first 80% development, final 20% held-out test) and 5-fold expanding `TimeSeriesSplit` cross-validation.
   - Fits `StandardScaler`, `OneHotEncoder`, and `SelectKBest` strictly within training folds.
2. **Feature Engineering (`src/features.py`):**
   - Periodic `sin`/`cos` encodings for `hr`, `weekday`, and `mnth`.
   - Behavioral flags: `is_weekend`, `is_rush_hour`, `time_period`.
   - Environmental interactions: `temp_hum_interaction`, `temp_wind_interaction`, `temp_feel_gap`.
3. **Model Progression (`src/models.py`, `src/tuning.py`):**
   - **Baselines:** Mean `DummyRegressor`, `LinearRegression`, `Ridge`.
   - **Nonlinear / Ensemble / Neural Models:** `DecisionTreeRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`, `XGBRegressor`, `MLPRegressor`.
   - **Systematic Tuning:** `GridSearchCV` (Decision Tree) and `RandomizedSearchCV` (XGBoost) on 5-fold `TimeSeriesSplit`.
4. **Evaluation (`src/evaluation.py`):**
   - Full regression metrics: **MAE, MSE, RMSE, and R²**.
   - Feature ablation, held-out permutation importance, hourly/seasonal error breakdown, learning curve, and 12 publication-ready figures.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full reproducible pipeline (EDA + preprocessing + CV + tuning + test + plots)
python run_all.py

# 3. Run the interactive viva inference demo
python predict.py
```

### Generated Artifacts
- `outputs/tables/` — All CSV/JSON tables for Chapters 4, 5, 6, 7, and Appendices.
- `outputs/figures/` — 12 labelled, high-DPI PNG visualizations (`01_...` through `12_...`).
- `outputs/execution_log.txt` — Full reproducible run log for Appendix B.
- `outputs/best_model_pipeline.joblib` — Saved end-to-end preprocessing + regression pipeline.
