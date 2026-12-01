# SmartRide — Predicting Bike Rental Demand (CSE 2793: Machine Learning Workshop 1)

**Course:** CSE 2793 – Machine Learning Workshop 1  
**Project:** Project 6 — Predicting Bike Rental Demand  
**Dataset:** UCI Machine Learning Repository – Bike Sharing Dataset (`hour.csv`, 17,379 hourly records)  
**Department:** CSE / Center for AI & ML, ITER, Siksha 'O' Anusandhan  

---

## What Makes This Implementation Stand Out

1. **Dual-Component Rider Decomposition (`casual + registered`):** Models leisure (`casual`) and commuter (`registered`) demand separately on `log1p`-transformed targets (`Test R² = 0.9112`, `RMSE = 65.71`), outperforming monolithic `cnt` prediction.
2. **Two Operational Forecasting Regimes:**
   - **Regime A (Schedule Planning):** Calendar + weather predictors only (`R² = 0.9112`).
   - **Regime B (Short-Term Operational Dispatch):** Augments Regime A with strictly causal past demand lags (`lag_1h`, `lag_2h`, `lag_24h`, rolling 3h/24h stats) achieving **`Test MAE = 31.10`**, **`RMSE = 50.56`**, and **`R² = 0.9474`**.
3. **Compute & Memory Efficiency Pareto Benchmark:** Benchmarks training time, inference latency (`ms / 1,000 rows`), and serialized size (`KB`) across all 9 models (`HistGradientBoosting` reaches `MAE 40.08`, `R² 0.9187` at `437.8 KB`; `XGBoost` runs in `2.55 ms/1k` at `261.5 KB`—82× smaller than `Random Forest`).
4. **Uncertainty Quantification (Quantile P10–P90 Intervals):** Produces 80% demand bounds (`HistGradientBoostingRegressor(loss="quantile")`) for risk-aware bike rebalancing and documents empirical coverage (`57.62%`) under 2011→2012 growth shift.
5. **Interactive Viva Web Dashboard (`app.py`):** Real-time FastAPI simulator returning predicted total rentals, casual vs. registered split, 80% confidence interval, and rebalancing advisories.

---

## Team Members & Equal Work Division

| Member | Ownership | Code Modules | Report Chapters |
| :--- | :--- | :--- | :--- |
| **Swattik Bhattacharjee** (`25E102B55`) | Problem Formulation, Data Audit & EDA | `src/eda.py` | Ch. 1 (Intro), Ch. 4 (Dataset & EDA), References |
| **Priti Pragya Pradhan** (`25E116D30`) | Leakage-Safe Splitting, Preprocessing & Feature Engineering | `src/features.py`, `src/preprocessing.py` | Ch. 3 (Problem Formulation & Architecture), Ch. 5 (Preprocessing & Feature Engineering) |
| **Pratyush Biswal** (`25E102B91`) | Baselines, Ensembles, Tuning & Advanced Regimes | `src/models.py`, `src/tuning.py`, `src/advanced_modeling.py` | Ch. 2 (Literature Survey), Ch. 6 (Model Development & Implementation) |
| **Soumyajyoti Ranbir** (`25E118A71` · **Team Lead**) | Evaluation Metrics, Efficiency, UQ, Packaging & Live App | `src/evaluation.py`, `run_all.py`, `predict.py`, `app.py` | Ch. 7 (Results & Discussion), Ch. 8 (Conclusion), Appendices A & B |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full reproducible 5-stage pipeline (15 figures + all CSV/JSON tables)
python run_all.py

# 3. Run the CLI inference demo
python predict.py

# 4. Launch the live interactive FastAPI dashboard (http://127.0.0.1:8000)
python app.py
```
