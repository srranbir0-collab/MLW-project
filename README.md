# SmartRide — Urban Bike-Sharing Demand Forecasting & Fleet Analytics

**Course:** MLW1 · Project 6 — Demand Forecasting & Fleet Resource Planning  
**Environment:** College Lab / Local Jupyter Notebook (`SmartRide_MLW1_Project6.ipynb`)  
**Dataset:** UCI Bike Sharing Dataset (`data/hour.csv`, 17,379 hourly records, 2011–2012)

---

## Team Ownership

| Roll Number | Name | Primary Ownership |
|---|---|---|
| `25E102B91` | Pratyush Biswal | Feature Engineering, Chronological Split & Preprocessing Pipeline |
| `25E102B55` | Swattik Bhattacharjee | EDA, Statistical Audits & Visual Storytelling |
| `25E116D30` | Priti Pragya Pradhan | Model Progression, TimeSeriesSplit CV & Hyperparameter Tuning |
| `25E118A71` | Soumyajyoti Ranbir | Held-Out Evaluation, Diagnostics, Decomposition & Conformal Intervals |

---

## Quick Start (College Lab / Jupyter Notebook)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook SmartRide_MLW1_Project6.ipynb
   ```
   Then run **Kernel → Restart & Run All** to reproduce the full audit, EDA visualizations, chronological split, feature engineering, 5-fold `TimeSeriesSplit` CV, hyperparameter tuning, held-out test evaluation, diagnostic plots, strategy decomposition, and conformal prediction intervals.

3. **Optional CLI Pipeline & Inference:**
   ```bash
   python run_all.py
   python predict.py --hr 8 --temp 24.5 --hum 55 --windspeed 12 --workingday 1 --weathersit 1
   ```

---

## Repository Structure

- `SmartRide_MLW1_Project6.ipynb` — Complete end-to-end Jupyter Notebook reproducing all rubric chapters, tables, and diagnostic plots.
- `data/hour.csv` — UCI Bike Sharing hourly dataset (17,379 rows × 17 columns).
- `src/` — Modular pipeline (`config.py`, `eda.py`, `preprocessing.py`, `features.py`, `models.py`, `tuning.py`, `evaluation.py`, `advanced_modeling.py`).
- `run_all.py` — Reproducible batch runner exporting `outputs/tables/`, `outputs/figures/`, and `outputs/best_model.joblib`.
- `predict.py` — Command-line inference script using the trained pipeline.
- `tests/test_smartride.py` — Automated verification suite for the pipeline and notebook structure.
- `outputs/` — Exported metrics tables, figures, execution log, and saved model artifact.
