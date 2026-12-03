"""
SmartRide Glassmorphism ML Studio & Presentation Hub (FastAPI + Uvicorn).

Multi-page presentation-ready web application for CSE 2793 (MLW 1) Project 6:
  - Dedicated Landing / Hub Page (entry point at /) with 4-Stage Presenter Flow
  - Page 01: Data Audit, Leakage Guard & Feature Engineering (tables + expandable explainers)
  - Page 02: Interactive 3-Pane Visual ML Studio Workbench & Live FastAPI Simulator
  - Page 03: Full 10-Model Benchmarks, Efficiency Pareto, Ablation, XAI & CQR Calibration
  - Page 04: 15-Figure Diagnostic Explorer, 4-Member Team Ownership & Viva Q&A

Run with:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import os
import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import FIGURES_DIR, OUTPUTS_DIR, TABLES_DIR
from src.features import engineer_features

app = FastAPI(title="SmartRide — Glassmorphism ML Studio")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

DECOMP = joblib.load(OUTPUTS_DIR / "decomposed_pipelines.joblib")
UQ = joblib.load(OUTPUTS_DIR / "quantile_pipelines.joblib")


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


def _build_feature_row(req: PredictRequest, hour_override: int | None = None) -> dict:
    temp_norm = float(np.clip(req.temp_c / 41.0, 0.0, 1.0))
    return {
        "season": req.season,
        "yr": req.yr,
        "mnth": req.mnth,
        "hr": req.hr if hour_override is None else hour_override,
        "holiday": req.holiday,
        "weekday": req.weekday,
        "workingday": 0 if req.holiday == 1 else req.workingday,
        "weathersit": req.weathersit,
        "temp": temp_norm,
        "atemp": temp_norm,
        "hum": float(np.clip(req.hum_pct / 100.0, 0.0, 1.0)),
        "windspeed": float(np.clip(req.wind_kmh / 67.0, 0.0, 1.0)),
    }


@app.post("/api/predict")
def predict_demand(req: PredictRequest):
    row = pd.DataFrame([_build_feature_row(req)])
    X_new = engineer_features(row)
    casual = float(np.maximum(0.0, DECOMP["casual"].predict(X_new)[0]))
    registered = float(np.maximum(0.0, DECOMP["registered"].predict(X_new)[0]))
    total = casual + registered

    q_hat = float(UQ.get("q_hat", 0.0))
    p10 = float(np.maximum(0.0, min(total, UQ["p10"].predict(X_new)[0]) - q_hat))
    p90 = float(np.maximum(total, UQ["p90"].predict(X_new)[0] + q_hat))

    if total >= 400:
        advisory = "High-Demand Surge — Pre-position bikes at transit & downtown hubs."
        status_level = "surge"
    elif total >= 180:
        advisory = "Moderate Demand — Maintain standard dock rebalancing cadence."
        status_level = "moderate"
    else:
        advisory = "Low-Demand Window — Schedule fleet maintenance & battery swaps."
        status_level = "low"

    return {
        "total": round(total, 1),
        "casual": round(casual, 1),
        "registered": round(registered, 1),
        "p10": round(p10),
        "p90": round(p90),
        "advisory": advisory,
        "status_level": status_level,
    }


@app.post("/api/day_curve")
def predict_day_curve(req: PredictRequest):
    """Predict all 24 hours (0-23) for the active weather/day configuration."""
    rows = pd.DataFrame([_build_feature_row(req, hour_override=h) for h in range(24)])
    X_day = engineer_features(rows)

    casual = np.maximum(0.0, DECOMP["casual"].predict(X_day))
    registered = np.maximum(0.0, DECOMP["registered"].predict(X_day))
    total = casual + registered
    q_hat = float(UQ.get("q_hat", 0.0))
    p10 = np.maximum(0.0, np.minimum(total, UQ["p10"].predict(X_day)) - q_hat)
    p90 = np.maximum(total, UQ["p90"].predict(X_day) + q_hat)

    return {
        "hours": list(range(24)),
        "total": [round(float(v), 1) for v in total],
        "p10": [round(float(v), 1) for v in p10],
        "p90": [round(float(v), 1) for v in p90],
    }


def _read_table_rows(filename: str) -> list[dict]:
    path = TABLES_DIR / filename
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict(orient="records")


@app.get("/", response_class=HTMLResponse)
def dashboard():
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

    fig_files = sorted(p.name for p in FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    fig_options_html = "".join(
        f"<option value='/figures/{name}'>{name.replace('_', ' ').replace('.png', '').title()}</option>"
        for name in fig_files
    )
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
      --bg: #edf2f7;
      --glass: rgba(255, 255, 255, 0.72);
      --glass-strong: rgba(255, 255, 255, 0.88);
      --glass-border: rgba(255, 255, 255, 0.85);
      --line: rgba(148, 163, 184, 0.28);
      --ink: #0f172a;
      --ink-muted: #475569;
      --cobalt: #0f4c81;
      --sky: #0284c7;
      --sky-soft: rgba(2, 132, 199, 0.11);
      --emerald: #059669;
      --emerald-soft: rgba(5, 150, 105, 0.12);
      --amber: #d97706;
      --amber-soft: rgba(217, 119, 6, 0.13);
      --shadow: 0 12px 34px rgba(15, 23, 42, 0.07), inset 0 1px 0 rgba(255, 255, 255, 0.85);
      --radius: 14px;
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

    /* AMBIENT FROSTED ATMOSPHERE: MESH + CONTOUR LINES + GRAIN */
    .ambient-bg {{
      position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden;
      background:
        radial-gradient(60% 55% at 12% 14%, rgba(56, 189, 248, 0.22), transparent 65%),
        radial-gradient(50% 55% at 88% 18%, rgba(16, 185, 129, 0.14), transparent 65%),
        radial-gradient(55% 60% at 74% 86%, rgba(15, 76, 129, 0.15), transparent 65%),
        linear-gradient(180deg, #f3f7fb 0%, #e8eef5 100%);
    }}
    .ambient-contours {{
      position: absolute; inset: -4%; width: 108%; height: 108%; opacity: 0.45;
    }}
    .ambient-grain {{
      position: fixed; inset: 0; z-index: 0; pointer-events: none; opacity: 0.028;
      background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.8' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
    }}

    /* GLASS CARD SYSTEM + SHIMMER SWEEP */
    .glass-panel {{
      position: relative;
      background: var(--glass);
      backdrop-filter: blur(18px) saturate(145%);
      -webkit-backdrop-filter: blur(18px) saturate(145%);
      border: 1px solid var(--glass-border);
      box-shadow: var(--shadow);
      border-radius: var(--radius);
    }}
    .glass-interactive {{
      overflow: hidden;
      transition: transform 200ms cubic-bezier(.2,.8,.2,1), box-shadow 200ms ease, border-color 200ms ease;
    }}
    .glass-interactive::after {{
      content: "";
      position: absolute; top: -40%; left: -120%; width: 70%; height: 180%;
      background: linear-gradient(110deg, transparent 20%, rgba(255,255,255,0.55) 50%, transparent 80%);
      transform: skewX(-18deg);
      transition: left 620ms ease;
      pointer-events: none;
    }}
    .glass-interactive:hover {{
      transform: translateY(-3px);
      border-color: rgba(2, 132, 199, 0.35);
      box-shadow: 0 18px 42px rgba(15, 76, 129, 0.12), inset 0 1px 0 rgba(255,255,255,0.95);
    }}
    .glass-interactive:hover::after {{ left: 150%; }}

    /* PERSISTENT TOP GLASS NAVBAR */
    .topbar {{
      position: sticky; top: 0; z-index: 60;
      background: rgba(248, 251, 255, 0.78);
      backdrop-filter: blur(20px) saturate(150%);
      -webkit-backdrop-filter: blur(20px) saturate(150%);
      border-bottom: 1px solid rgba(203, 213, 225, 0.55);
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
      box-shadow: 0 4px 12px rgba(15, 76, 129, 0.25);
    }}
    .brand-text {{ text-align: left; }}
    .brand-name {{ font-size: 14.5px; font-weight: 700; line-height: 1.1; display: block; }}
    .brand-sub {{ font-size: 11px; color: var(--ink-muted); font-family: 'JetBrains Mono', monospace; }}

    /* PILLNAV */
    .pill-nav {{
      position: relative; display: inline-flex; align-items: center; gap: 2px;
      padding: 4px; border-radius: 999px;
      background: rgba(226, 232, 240, 0.6); border: 1px solid rgba(255, 255, 255, 0.8);
    }}
    .pill-bg {{
      position: absolute; top: 4px; left: 4px; height: calc(100% - 8px); width: 0;
      border-radius: 999px;
      background: linear-gradient(135deg, var(--cobalt), var(--sky));
      box-shadow: 0 4px 14px rgba(15, 76, 129, 0.26);
      pointer-events: none; z-index: 0;
    }}
    .pill-btn {{
      position: relative; z-index: 1; appearance: none; border: none; background: transparent;
      color: var(--ink-muted); font-family: inherit; font-size: 12.5px; font-weight: 600;
      padding: 6px 13px; border-radius: 999px; cursor: pointer; white-space: nowrap;
      transition: color 160ms ease;
    }}
    .pill-btn:hover, .pill-btn.is-active {{ color: #ffffff; }}
    @media (max-width: 1020px) {{ .pill-nav {{ display: none; }} }}

    .nav-actions {{ display: flex; align-items: center; gap: 8px; }}
    .btn-ghost {{
      appearance: none; border: 1px solid var(--line); background: var(--glass-strong);
      color: var(--ink); font-family: inherit; font-size: 12.5px; font-weight: 600;
      padding: 7px 12px; border-radius: 999px; cursor: pointer;
      transition: background-color 150ms ease, border-color 150ms ease;
    }}
    .btn-ghost:hover {{ background: #fff; border-color: var(--sky); }}
    .btn-primary {{
      appearance: none; border: none;
      background: linear-gradient(135deg, var(--cobalt), var(--sky));
      color: #fff; font-family: inherit; font-size: 12.5px; font-weight: 600;
      padding: 8px 15px; border-radius: 999px; cursor: pointer;
      box-shadow: 0 6px 16px rgba(2, 132, 199, 0.24);
      transition: transform 150ms ease, box-shadow 150ms ease;
    }}
    .btn-primary:hover {{ transform: translateY(-1px); box-shadow: 0 8px 20px rgba(2, 132, 199, 0.32); }}

    /* PAGE CONTAINER */
    .app-main {{ position: relative; z-index: 2; width: min(96vw, 1600px); margin: 0 auto; padding: 24px 0 48px; }}
    .page {{ display: none; }}
    .page.is-active {{ display: block; }}

    /* PAGE 0: LANDING HUB */
    .hub-hero {{
      padding: 36px 38px; margin-bottom: 22px;
      display: grid; grid-template-columns: 1.25fr 0.75fr; gap: 28px; align-items: center;
    }}
    @media (max-width: 980px) {{ .hub-hero {{ grid-template-columns: 1fr; padding: 24px; }} }}
    .eyebrow {{
      display: inline-flex; align-items: center; gap: 8px;
      font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.08em; color: var(--cobalt);
      background: var(--sky-soft); border: 1px solid rgba(2,132,199,0.22);
      padding: 5px 12px; border-radius: 999px; margin-bottom: 14px;
    }}
    .pulse-dot {{
      width: 7px; height: 7px; border-radius: 50%; background: var(--emerald);
      box-shadow: 0 0 8px var(--emerald);
    }}
    .hub-title {{
      font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
      font-size: clamp(38px, 4.6vw, 62px); line-height: 1.02; margin: 0 0 14px;
      letter-spacing: -0.02em; text-wrap: balance;
    }}
    .hub-desc {{ font-size: 15.5px; color: var(--ink-muted); max-width: 62ch; margin: 0 0 22px; line-height: 1.55; }}
    .hub-kpis {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
    .hub-kpi {{
      background: rgba(255,255,255,0.62); border: 1px solid rgba(255,255,255,0.9);
      border-radius: 12px; padding: 15px 16px;
    }}
    .hub-kpi .val {{
      font-family: 'JetBrains Mono', monospace; font-size: 26px; font-weight: 700;
      color: var(--cobalt); font-variant-numeric: tabular-nums;
    }}
    .hub-kpi .lbl {{ font-size: 12px; color: var(--ink-muted); margin-top: 2px; }}

    .stage-grid {{
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 22px;
    }}
    @media (max-width: 1180px) {{ .stage-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 640px) {{ .stage-grid {{ grid-template-columns: 1fr; }} }}

    .stage-card {{
      padding: 22px; display: flex; flex-direction: column; justify-content: space-between;
      cursor: pointer; text-align: left; font-family: inherit; border: 1px solid var(--glass-border);
    }}
    .stage-step {{
      display: inline-flex; align-items: center; justify-content: space-between; width: 100%;
      margin-bottom: 12px; font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 600;
    }}
    .step-pill {{
      padding: 3px 9px; border-radius: 999px; background: var(--sky-soft); color: var(--cobalt);
    }}
    .stage-card h3 {{ font-size: 19px; font-weight: 700; margin: 0 0 8px; color: var(--ink); line-height: 1.2; }}
    .stage-card p {{ font-size: 13px; color: var(--ink-muted); margin: 0 0 14px; line-height: 1.5; }}
    .stage-meta {{
      border-top: 1px solid var(--line); padding-top: 10px;
      display: flex; justify-content: space-between; align-items: center;
      font-size: 12px; font-weight: 600; color: var(--cobalt);
    }}

    .presenter-strip {{ padding: 20px 24px; }}
    .presenter-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 12px; }}
    @media (max-width: 980px) {{ .presenter-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 580px) {{ .presenter-grid {{ grid-template-columns: 1fr; }} }}
    .p-chip {{
      background: rgba(255,255,255,0.68); border: 1px solid var(--line); border-radius: 10px;
      padding: 12px 14px; cursor: pointer; text-align: left; font-family: inherit;
      transition: border-color 160ms ease, background-color 160ms ease, transform 150ms ease;
    }}
    .p-chip:hover {{ background: #fff; border-color: var(--sky); transform: translateY(-2px); }}
    .p-chip .id {{ font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--sky); font-weight: 600; }}
    .p-chip .name {{ font-size: 15px; font-weight: 700; margin: 2px 0; color: var(--ink); }}
    .p-chip .part {{ font-size: 12px; color: var(--ink-muted); }}

    /* PAGE HEADERS + STEP BAR */
    .page-head {{
      padding: 20px 24px; margin-bottom: 18px;
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
    }}
    .page-head h2 {{ font-family: 'Instrument Serif', serif; font-size: 34px; font-weight: 400; margin: 0; line-height: 1.05; }}
    .page-head p {{ margin: 4px 0 0; font-size: 13.5px; color: var(--ink-muted); }}

    /* EXPANDABLE GLASS EXPLAINER DETAILS */
    details.explainer {{
      background: rgba(255,255,255,0.62); border: 1px solid var(--line); border-radius: 10px;
      padding: 10px 14px; margin-top: 10px;
    }}
    details.explainer summary {{
      cursor: pointer; font-size: 13px; font-weight: 600; color: var(--cobalt);
      list-style: none; display: flex; justify-content: space-between; align-items: center;
    }}
    details.explainer summary::after {{ content: "+"; font-family: 'JetBrains Mono', monospace; font-size: 15px; }}
    details.explainer[open] summary::after {{ content: "−"; }}
    details.explainer p {{ margin: 8px 0 0; font-size: 13px; color: var(--ink-muted); line-height: 1.55; }}

    /* GRIDS & TABLES */
    .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 18px; }}
    .grid-asym {{ display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 18px; margin-bottom: 18px; }}
    @media (max-width: 980px) {{ .grid-2, .grid-asym {{ grid-template-columns: 1fr; }} }}
    .pad {{ padding: 20px 22px; }}
    .sec-label {{
      font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.07em; color: var(--cobalt); margin: 0 0 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.8px; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-muted); }}
    th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    td.mono {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    tbody tr:last-child td {{ border-bottom: none; }}

    /* FEATURE IMPORTANCE BARS */
    .imp-row {{ display: grid; grid-template-columns: 105px 1fr 52px; align-items: center; gap: 10px; margin-bottom: 9px; }}
    .imp-name {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    .imp-track {{ height: 8px; border-radius: 999px; background: rgba(148,163,184,0.22); overflow: hidden; }}
    .imp-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--cobalt), var(--sky)); }}
    .imp-val {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; text-align: right; color: var(--cobalt); }}

    /* PAGE 2: 3-PANE VISUAL ML STUDIO WORKBENCH */
    .studio-frame {{
      display: grid; grid-template-columns: 235px 1fr 395px;
      height: calc(100vh - 185px); min-height: 640px;
      overflow: hidden;
    }}
    @media (max-width: 1180px) {{ .studio-frame {{ grid-template-columns: 1fr; height: auto; }} }}
    .palette {{
      border-right: 1px solid var(--line); padding: 12px; overflow-y: auto;
      background: rgba(255,255,255,0.55);
    }}
    .search-box {{
      width: 100%; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--line);
      background: rgba(255,255,255,0.85); font-family: inherit; font-size: 12.5px; margin-bottom: 10px;
    }}
    .pal-group {{ font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); margin: 10px 0 5px; }}
    .pal-item {{
      width: 100%; text-align: left; border: 1px solid transparent; background: transparent;
      border-radius: 7px; padding: 7px 9px; font-family: inherit; font-size: 12.5px; color: var(--ink);
      cursor: pointer; display: flex; justify-content: space-between; align-items: center;
      transition: background-color 140ms ease, border-color 140ms ease;
    }}
    .pal-item:hover {{ background: rgba(255,255,255,0.85); border-color: var(--line); }}
    .pal-item.is-selected {{ background: var(--sky-soft); border-color: rgba(2,132,199,0.4); color: var(--cobalt); font-weight: 600; }}
    .pal-tag {{ font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--ink-muted); }}

    .canvas-wrap {{
      position: relative; overflow: hidden; min-height: 600px;
      background-color: rgba(248, 250, 252, 0.52);
      background-image:
        radial-gradient(circle, rgba(148,163,184,0.45) 1px, transparent 1px),
        linear-gradient(to right, rgba(203,213,225,0.25) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(203,213,225,0.25) 1px, transparent 1px);
      background-size: 24px 24px, 96px 96px, 96px 96px;
    }}
    .canvas-toolbar {{
      position: absolute; top: 10px; left: 12px; right: 12px; z-index: 15;
      display: flex; justify-content: space-between; align-items: center; gap: 8px; pointer-events: none;
    }}
    .canvas-pill {{
      pointer-events: auto; background: rgba(255,255,255,0.88); backdrop-filter: blur(10px);
      border: 1px solid var(--line); border-radius: 999px; padding: 4px 12px;
      font-size: 11px; color: var(--ink-muted); font-family: 'JetBrains Mono', monospace;
    }}
    .canvas-stage {{ position: relative; width: 100%; height: 100%; transform-origin: 0 0; }}
    svg.wires-svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }}
    .wire-path {{ fill: none; stroke: #94a3b8; stroke-width: 1.8; transition: stroke 200ms ease; }}
    .wire-path.is-active {{ stroke: var(--sky); stroke-width: 2.5; }}
    .wire-pulse {{ fill: var(--sky); filter: drop-shadow(0 0 4px rgba(2,132,199,0.6)); }}

    .dag-node {{
      position: absolute; width: 212px;
      background: rgba(255, 255, 255, 0.9); backdrop-filter: blur(12px);
      border: 1px solid rgba(203, 213, 225, 0.9); border-radius: 10px;
      box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06); padding: 9px 11px;
      cursor: grab; user-select: none;
      transition: border-color 150ms ease, box-shadow 150ms ease;
    }}
    .dag-node:hover {{ border-color: var(--sky); box-shadow: 0 10px 24px rgba(2,132,199,0.14); }}
    .dag-node.is-selected {{ border: 2px solid var(--sky); box-shadow: 0 0 0 4px rgba(2,132,199,0.14); }}
    .dag-node.is-running {{ border-color: var(--amber); box-shadow: 0 0 0 4px rgba(217,119,6,0.2); }}
    .dag-node:active {{ cursor: grabbing; }}
    .node-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; }}
    .node-kind {{ font-family: 'JetBrains Mono', monospace; font-size: 9.5px; font-weight: 700; text-transform: uppercase; color: var(--cobalt); }}
    .node-status {{ font-family: 'JetBrains Mono', monospace; font-size: 9.5px; color: var(--emerald); background: var(--emerald-soft); padding: 1px 6px; border-radius: 999px; }}
    .node-title {{ font-size: 12.5px; font-weight: 700; line-height: 1.2; }}
    .node-sub {{ font-size: 11px; color: var(--ink-muted); margin-top: 2px; }}
    .port-in, .port-out {{
      position: absolute; left: 50%; transform: translateX(-50%);
      width: 9px; height: 9px; border-radius: 50%; background: #fff; border: 2px solid #64748b;
    }}
    .port-in {{ top: -5px; }}
    .port-out {{ bottom: -5px; }}

    .minimap-box {{
      position: absolute; left: 14px; bottom: 14px; z-index: 15;
      background: rgba(255,255,255,0.9); backdrop-filter: blur(10px);
      border: 1px solid var(--line); border-radius: 10px; padding: 8px; width: 170px;
    }}
    .minimap-title {{ font-size: 10.5px; font-weight: 700; color: var(--ink-muted); margin-bottom: 4px; display: flex; justify-content: space-between; }}
    .zoom-row {{ display: flex; justify-content: space-between; gap: 4px; margin-top: 6px; }}
    .zoom-btn {{ border: 1px solid var(--line); background: #fff; border-radius: 5px; font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 2px 7px; cursor: pointer; }}
    .zoom-btn:hover {{ background: var(--sky-soft); }}

    .inspector {{
      border-left: 1px solid var(--line); padding: 14px; overflow-y: auto;
      background: rgba(255,255,255,0.68);
    }}
    .insp-tabs {{ display: flex; gap: 6px; margin-bottom: 12px; }}
    .itab {{
      flex: 1; border: 1px solid var(--line); background: rgba(255,255,255,0.75);
      border-radius: 7px; padding: 6px 8px; font-size: 12px; font-weight: 600; color: var(--ink-muted); cursor: pointer;
    }}
    .itab.is-active {{ background: var(--sky-soft); border-color: rgba(2,132,199,0.4); color: var(--cobalt); }}
    .kpi-mini-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px; }}
    .kpi-mini {{ background: rgba(255,255,255,0.85); border: 1px solid var(--line); border-radius: 8px; padding: 8px 9px; }}
    .kpi-mini .lbl {{ font-size: 10.5px; color: var(--ink-muted); }}
    .kpi-mini .num {{ font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .kpi-mini .sub {{ font-size: 10px; color: var(--ink-muted); }}
    .advisory {{
      padding: 8px 10px; border-radius: 8px; font-size: 12px; font-weight: 500;
      background: var(--emerald-soft); border: 1px solid rgba(5,150,105,0.3); color: #065f46; margin-bottom: 10px;
    }}
    .advisory.surge {{ background: var(--amber-soft); border-color: rgba(217,119,6,0.35); color: #92400e; }}
    .chart-box {{ border: 1px solid var(--line); border-radius: 8px; padding: 9px; background: rgba(255,255,255,0.85); margin-bottom: 10px; }}
    .presets-mini {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 10px; }}
    .preset-chip {{
      border: 1px solid var(--line); background: #fff; border-radius: 999px;
      font-size: 11px; font-weight: 600; padding: 4px 9px; cursor: pointer;
    }}
    .preset-chip:hover {{ background: var(--sky-soft); border-color: var(--sky); }}
    .field {{ margin-bottom: 9px; }}
    .field-head {{ display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 600; margin-bottom: 2px; }}
    .val-readout {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--cobalt); }}
    input[type="range"] {{ width: 100%; accent-color: var(--cobalt); cursor: pointer; }}
    select {{ width: 100%; padding: 6px 8px; border-radius: 7px; border: 1px solid var(--line); background: #fff; font-size: 12.5px; font-family: inherit; }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}

    /* PAGE 4: DIAGNOSTICS & TEAM */
    .fig-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
    .fig-chip {{
      border: 1px solid var(--line); background: rgba(255,255,255,0.75); border-radius: 999px;
      padding: 5px 11px; font-size: 11.5px; font-weight: 500; cursor: pointer; color: var(--ink);
    }}
    .fig-chip.is-active {{ background: var(--cobalt); color: #fff; border-color: var(--cobalt); }}
    .team-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 18px; }}
    @media (max-width: 1100px) {{ .team-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
    @media (max-width: 600px) {{ .team-grid {{ grid-template-columns: 1fr; }} }}
    .team-card {{ padding: 20px; }}
    .m-badge {{
      display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600;
      background: var(--sky-soft); color: var(--cobalt); padding: 3px 9px; border-radius: 999px; margin-bottom: 10px;
    }}
    .m-name {{ font-family: 'Instrument Serif', serif; font-size: 26px; margin: 0 0 4px; }}
    .m-role {{ font-size: 12.5px; font-weight: 600; color: var(--sky); margin-bottom: 8px; }}
    .m-tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
    .m-tag {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; background: rgba(255,255,255,0.8); border: 1px solid var(--line); padding: 2px 7px; border-radius: 5px; }}

    @media (prefers-reduced-motion: reduce) {{
      .glass-interactive, .glass-interactive::after, .btn-primary, .p-chip {{ transition: none !important; }}
    }}
  </style>
</head>
<body>
  <div class="ambient-bg" aria-hidden="true">
    <svg class="ambient-contours" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
      <path fill="none" stroke="rgba(15,76,129,0.14)" stroke-width="1.2" d="M-80 220 C 260 110, 520 340, 880 220 C 1180 120, 1340 60, 1540 160" />
      <path fill="none" stroke="rgba(2,132,199,0.12)" stroke-width="1.1" d="M-80 340 C 280 230, 560 440, 920 320 C 1220 220, 1380 160, 1540 260" />
      <path fill="none" stroke="rgba(5,150,105,0.11)" stroke-width="1.1" d="M-80 480 C 310 380, 610 560, 980 440 C 1250 350, 1400 300, 1540 390" />
      <path fill="none" stroke="rgba(15,76,129,0.10)" stroke-width="1.0" d="M980 920 C 1020 690, 1180 560, 1340 600 C 1470 635, 1510 780, 1420 920" />
    </svg>
  </div>
  <div class="ambient-grain" aria-hidden="true"></div>

  <!-- PERSISTENT TOP GLASS NAVBAR -->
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
        <button type="button" class="pill-btn" data-page="data" onclick="goPage('data')">01 · Data &amp; Features</button>
        <button type="button" class="pill-btn" data-page="studio" onclick="goPage('studio')">02 · ML Studio &amp; Sim</button>
        <button type="button" class="pill-btn" data-page="benchmarks" onclick="goPage('benchmarks')">03 · Benchmarks &amp; XAI</button>
        <button type="button" class="pill-btn" data-page="diagnostics" onclick="goPage('diagnostics')">04 · Gallery &amp; Team</button>
      </nav>

      <div class="nav-actions">
        <button type="button" class="btn-ghost" id="hub-back-btn" onclick="goPage('hub')" style="display:none;">← Hub</button>
        <button type="button" class="btn-primary" id="next-stage-btn" onclick="nextPage()">Start Walkthrough →</button>
      </div>
    </div>
  </header>

  <main class="app-main">
    <!-- ==================== PAGE 0: DEDICATED LANDING HUB ==================== -->
    <section id="page-hub" class="page is-active">
      <div class="glass-panel hub-hero">
        <div>
          <div class="eyebrow"><span class="pulse-dot"></span>4-Person Interactive Walkthrough Hub</div>
          <h1 class="hub-title">Intelligent Bike Rental Demand Prediction</h1>
          <p class="hub-desc">
            A leak-free, reproducible machine learning framework built on <strong>17,379</strong> hourly Capital Bikeshare records.
            Select any stage below to walk through data auditing, visual ML pipeline execution, live forecasting, benchmarks, and explainability—no external slides required.
          </p>
          <div style="display:flex; gap:10px; flex-wrap:wrap;">
            <button type="button" class="btn-primary" onclick="goPage('studio')">Launch Visual ML Studio →</button>
            <button type="button" class="btn-ghost" onclick="goPage('data')">Start at Stage 01 (Data &amp; EDA)</button>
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

      <!-- 4 STAGE NAVIGATION CARDS -->
      <div class="stage-grid">
        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('data')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 01</span><span>Ch. 1, 3, 4 &amp; 5</span></div>
            <h3>Data Audit, EDA &amp; Leak-Free Features</h3>
            <p>Explore the 17,379-row schema, target distribution (mode 5, mean 189.46), chronological 80/20 split, cyclical sin/cos encodings, and causal lags.</p>
          </div>
          <div class="stage-meta"><span>Swattik &amp; Priti</span><span>Open Stage →</span></div>
        </button>

        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('studio')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 02</span><span>Ch. 6 &amp; Live App</span></div>
            <h3>Visual ML Studio &amp; Live Simulator</h3>
            <p>Inspect the interactive 3-pane DAG pipeline with draggable nodes, animated data pulses, live 24-hour predictions, and CQR uncertainty bands.</p>
          </div>
          <div class="stage-meta"><span>Pratyush &amp; Soumyajyoti</span><span>Open Studio →</span></div>
        </button>

        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('benchmarks')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 03</span><span>Ch. 7 &amp; XAI</span></div>
            <h3>Benchmarks, Efficiency &amp; Conformal CQR</h3>
            <p>Compare all 10 models on MAE/MSE/RMSE/R², Strategy Progression (Regime A vs B), 82× model compression, ablation, and permutation XAI.</p>
          </div>
          <div class="stage-meta"><span>Full Quantitative Proof</span><span>Open Metrics →</span></div>
        </button>

        <button type="button" class="glass-panel glass-interactive stage-card" onclick="goPage('diagnostics')">
          <div>
            <div class="stage-step"><span class="step-pill">STAGE 04</span><span>Ch. 8 &amp; Viva</span></div>
            <h3>15-Figure Gallery, Team &amp; Viva Q&amp;A</h3>
            <p>Browse all 15 high-DPI diagnostic visualizations, module ownership for all 4 members, and expandable examiner defense answers.</p>
          </div>
          <div class="stage-meta"><span>All 4 Presenters</span><span>Open Gallery →</span></div>
        </button>
      </div>

      <!-- 4-PRESENTER QUICK LAUNCH STRIP -->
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
            <div class="part">Stage 03/04 · CQR, Eval &amp; Studio (`app.py`)</div>
          </button>
        </div>
      </div>
    </section>

    <!-- ==================== PAGE 1: DATA AUDIT, EDA & FEATURES ==================== -->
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
            <p>Because <code>cnt = casual + registered</code> identically on every row. Keeping either component in the feature matrix causes 100% target leakage. Instead, SmartRide drops them from standard predictors and—in Branch B—learns separate models for <code>casual</code> and <code>registered</code> from strictly calendar/weather/past lags.</p>
          </details>
          <details class="explainer">
            <summary>Why use a chronological 80/20 split instead of random shuffling?</summary>
            <p>Random splitting leaks future 2012 ridership levels and adjacent-hour weather into 2011 training rows, artificially inflating R². Sorting by <code>(dteday, hr, instant)</code> keeps all 13,903 training rows strictly earlier than all 3,476 held-out test rows.</p>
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
            <p>Hourly demand is strongly right-skewed (skewness 1.2774): many overnight low-volume hours (mode = 5) coexist with intense 8:00 AM and 17:00 PM commuting spikes up to 977 bikes/hr. That skewness motivates our <code>log1p</code> target transformation in Stage 02.</p>
          </details>
        </div>
      </div>

      <div class="glass-panel pad">
        <h3 class="sec-label">1.3 · Engineered Predictor Taxonomy (Regime A + Causal Regime B)</h3>
        <table>
          <thead><tr><th>Feature Family</th><th>Predictors</th><th class="num">Count</th><th>Method</th></tr></thead>
          <tbody>{feat_cat_html}</tbody>
        </table>
        <details class="explainer">
          <summary>How do cyclical encodings &amp; causal lags preserve real-world physics?</summary>
          <p><code>sin(2π·hr/24)</code> and <code>cos(2π·hr/24)</code> place 23:00 immediately adjacent to 00:00. For short-term operational dispatch (Regime B), <code>lag_1h</code>, <code>lag_2h</code>, <code>lag_24h</code>, and rolling 3h/24h windows use strictly shifted past counts (<code>shift(1)</code>), guaranteeing zero look-ahead leakage.</p>
        </details>
      </div>
    </section>

    <!-- ==================== PAGE 2: VISUAL ML STUDIO & LIVE SIMULATOR ==================== -->
    <section id="page-studio" class="page">
      <div class="glass-panel page-head">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">Stage 02 of 04 · Pratyush Biswal &amp; Soumyajyoti Ranbir</div>
          <h2>Interactive Visual ML Studio &amp; Live Simulator</h2>
          <p>Drag any pipeline node, click modules to inspect architecture details, replay data flow, or simulate live hourly demand.</p>
        </div>
        <div style="display:flex; gap:8px;">
          <button type="button" class="btn-primary" onclick="animatePipelineExecution()">▶ Run Pipeline Wave</button>
          <button type="button" class="btn-ghost" onclick="goPage('benchmarks')">Next: Benchmarks →</button>
        </div>
      </div>

      <div class="glass-panel studio-frame">
        <!-- LEFT MODULE PALETTE -->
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

        <!-- CENTER INTERACTIVE DAG CANVAS -->
        <div class="canvas-wrap">
          <div class="canvas-toolbar">
            <span class="canvas-pill">Drag nodes · Click node to inspect</span>
            <span class="canvas-pill" id="active-node-pill">Selected: UCI hour.csv</span>
          </div>
          <div class="canvas-stage" id="canvas-stage">
            <svg class="wires-svg" id="wires-svg"></svg>

            <div class="dag-node is-selected" id="n-data" style="left:245px; top:48px;">
              <div class="node-top"><span class="node-kind">Dataset</span><span class="node-status">✓ Loaded</span></div>
              <div class="node-title">UCI Bike Sharing (hour.csv)</div>
              <div class="node-sub">17,379 rows × 17 cols</div>
              <div class="port-out"></div>
            </div>

            <div class="dag-node" id="n-split" style="left:245px; top:142px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Sanitizer</span><span class="node-status">✓ Leak-Free</span></div>
              <div class="node-title">Chronological Split &amp; Guard</div>
              <div class="node-sub">13,903 Dev / 3,476 Test</div>
              <div class="port-out"></div>
            </div>

            <div class="dag-node" id="n-feat" style="left:245px; top:236px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Transforms</span><span class="node-status">✓ 24+6 Cols</span></div>
              <div class="node-title">Feature Engineering &amp; Scale</div>
              <div class="node-sub">Sin/Cos, rush flags, causal lags</div>
              <div class="port-out"></div>
            </div>

            <div class="dag-node" id="n-track-a" style="left:45px; top:342px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Branch A</span><span class="node-status">✓ CV 46.36</span></div>
              <div class="node-title">XGB + HistGB Ensemble</div>
              <div class="node-sub">Regime A (Calendar + Weather)</div>
              <div class="port-out"></div>
            </div>

            <div class="dag-node" id="n-track-b" style="left:445px; top:342px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Branch B</span><span class="node-status">✓ R² 0.9474</span></div>
              <div class="node-title">Decomposed + Causal Lags</div>
              <div class="node-sub">log1p(casual) + log1p(reg)</div>
              <div class="port-out"></div>
            </div>

            <div class="dag-node" id="n-score-a" style="left:45px; top:446px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Score A</span><span class="node-status">✓ 40.08 MAE</span></div>
              <div class="node-title">Efficiency &amp; Pareto Audit</div>
              <div class="node-sub">HistGB 438 KB · XGB 2.55 ms</div>
              <div class="port-out"></div>
            </div>

            <div class="dag-node" id="n-score-b" style="left:445px; top:446px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Score B</span><span class="node-status">✓ CQR 71.5%</span></div>
              <div class="node-title">Conformal CQR Intervals</div>
              <div class="node-sub">P10–P90 calibrated (q_hat=9.1)</div>
              <div class="port-out"></div>
            </div>

            <div class="dag-node" id="n-eval" style="left:245px; top:548px;">
              <div class="port-in"></div>
              <div class="node-top"><span class="node-kind">Web Service</span><span class="node-status">✓ Live</span></div>
              <div class="node-title">Evaluate &amp; FastAPI Service</div>
              <div class="node-sub">MAE 31.10 · RMSE 50.56 · R² 0.9474</div>
            </div>
          </div>

          <div class="minimap-box">
            <div class="minimap-title"><span>Mini Map</span><span id="zoom-label">100%</span></div>
            <svg id="minimap-svg" viewBox="0 0 720 640" width="152" height="90" style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:4px;"></svg>
            <div class="zoom-row">
              <button type="button" class="zoom-btn" onclick="setZoom(zoomLevel - 0.1)">−</button>
              <button type="button" class="zoom-btn" onclick="setZoom(1)">1:1</button>
              <button type="button" class="zoom-btn" onclick="setZoom(zoomLevel + 0.1)">+</button>
              <button type="button" class="zoom-btn" onclick="resetPositions()">Reset</button>
            </div>
          </div>
        </div>

        <!-- RIGHT LIVE INSPECTOR & SIMULATOR -->
        <aside class="inspector">
          <div class="insp-tabs">
            <button type="button" class="itab is-active" id="itab-sim" onclick="switchInspector('sim')">Live Simulator</button>
            <button type="button" class="itab" id="itab-props" onclick="switchInspector('props')">Node Details</button>
          </div>

          <div id="insp-sim">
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
                <span>24-Hour Conditional Profile (CQR Band)</span>
                <span id="active-hour-tag" style="color:var(--cobalt);">08:00</span>
              </div>
              <svg id="day-svg" viewBox="0 0 360 132" style="width:100%; height:auto; display:block;"></svg>
            </div>

            <div class="presets-mini">
              <button type="button" class="preset-chip" onclick="applyPreset(8, 3, 9, 1, 0, 1, 24, 55, 10)">8:00 Rush</button>
              <button type="button" class="preset-chip" onclick="applyPreset(14, 3, 8, 0, 0, 1, 28, 48, 12)">14:00 Weekend</button>
              <button type="button" class="preset-chip" onclick="applyPreset(17, 4, 10, 1, 0, 3, 14, 86, 22)">17:00 Rain</button>
              <button type="button" class="preset-chip" onclick="applyPreset(2, 1, 1, 1, 0, 2, 6, 78, 14)">02:00 Night</button>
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

          <div id="insp-props" style="display:none;">
            <div id="node-detail-body" style="font-size:13px; color:var(--ink-muted);"></div>
          </div>
        </aside>
      </div>
    </section>

    <!-- ==================== PAGE 3: BENCHMARKS, EFFICIENCY & XAI ==================== -->
    <section id="page-benchmarks" class="page">
      <div class="glass-panel page-head">
        <div>
          <div class="eyebrow" style="margin-bottom:6px;">Stage 03 of 04 · Empirical Evaluation &amp; Interpretability</div>
          <h2>Benchmarks, Compute Efficiency &amp; CQR Calibration</h2>
          <p>Every model evaluated chronologically using MAE, MSE, RMSE, R², latency, model footprint, and permutation feature importance.</p>
        </div>
        <button type="button" class="btn-primary" onclick="goPage('diagnostics')">Next: Gallery &amp; Team →</button>
      </div>

      <div class="grid-asym">
        <div class="glass-panel pad">
          <h3 class="sec-label">3.1 · Strategy &amp; Regime Progression (Held-Out Test)</h3>
          <table>
            <thead><tr><th>Strategy</th><th class="num">MAE</th><th class="num">MSE</th><th class="num">RMSE</th><th class="num">R²</th></tr></thead>
            <tbody>{comp_rows_html}</tbody>
          </table>
          <details class="explainer">
            <summary>Why did Regime B + Decomposition drop MAE from 43.30 to 31.10?</summary>
            <p>Decomposing <code>casual</code> (leisure) and <code>registered</code> (commuter) lets each XGBoost model learn separate behavioral patterns. Adding strictly causal short-term lags (Regime B) captures day-specific weather momentum and event surges, cutting MAE by 28%.</p>
          </details>
        </div>

        <div class="glass-panel pad">
          <h3 class="sec-label">3.2 · Permutation Feature Importance (Test MAE Increase)</h3>
          {perm_html}
        </div>
      </div>

      <div class="glass-panel pad" style="margin-bottom:18px;">
        <h3 class="sec-label">3.3 · Full 10-Model Comparison (5-Fold TimeSeriesSplit CV &amp; Held-Out Test)</h3>
        <table>
          <thead><tr><th>Model</th><th class="num">CV Mean MAE</th><th class="num">Test MAE</th><th class="num">Test MSE</th><th class="num">Test RMSE</th><th class="num">Test R²</th></tr></thead>
          <tbody>{model_rows_html}</tbody>
        </table>
      </div>

      <div class="grid-2">
        <div class="glass-panel pad">
          <h3 class="sec-label">3.4 · Compute &amp; Memory Efficiency Benchmark</h3>
          <table>
            <thead><tr><th>Model</th><th class="num">Test MAE</th><th class="num">R²</th><th class="num">Train</th><th class="num">Latency/1k</th><th class="num">Size</th></tr></thead>
            <tbody>{eff_rows_html}</tbody>
          </table>
        </div>

        <div style="display:grid; gap:18px;">
          <div class="glass-panel pad">
            <h3 class="sec-label">3.5 · Feature Ablation (5-Fold CV)</h3>
            <table>
              <thead><tr><th>Feature Variant</th><th class="num">CV MAE</th><th class="num">CV RMSE</th><th class="num">CV R²</th></tr></thead>
              <tbody>{ablation_html}</tbody>
            </table>
          </div>
          <div class="glass-panel pad">
            <h3 class="sec-label">3.6 · Conformalized Quantile Calibration (80% Interval)</h3>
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
          <img id="fig-preview" src="{first_fig}" alt="SmartRide Diagnostic Plot" style="width:100%; max-height:480px; object-fit:contain; display:block;" />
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
          <div class="m-role">Evaluation, CQR, Tests &amp; Live Studio</div>
          <p style="font-size:13px; color:var(--ink-muted); margin:0;">MAE/MSE/RMSE/R² evaluation, efficiency Pareto, Conformalized Quantile Regression, unit tests, and ML Studio UI.</p>
          <div class="m-tags"><span class="m-tag">src/evaluation.py</span><span class="m-tag">app.py</span><span class="m-tag">Ch. 7 &amp; Ch. 8</span></div>
        </article>
      </div>

      <div class="glass-panel pad">
        <h3 class="sec-label">4.2 · Examiner Viva Defense Quick-Notes</h3>
        <details class="explainer">
          <summary>Why did univariate SelectKBest (k=12, k=18) perform worse than the full 24 engineered features?</summary>
          <p><code>f_regression</code> only scores linear marginal correlation with <code>cnt</code>, so it drops nonlinear and interaction terms (<code>hr_sin</code>, <code>temp_hum_interaction</code>) that tree ensembles rely on. Keeping all engineered features scored 47.41 CV MAE vs. 71.03 for k=12.</p>
        </details>
        <details class="explainer">
          <summary>Why was Empirical Coverage 71.49% instead of 80% even after CQR?</summary>
          <p>Because Capital Bikeshare grew substantially from 2011 into late 2012 (non-stationary upward shift). Calibration on late-development 2012 data raised coverage from 57.62% to 71.49%, and we transparently report this distribution shift as a limitation &amp; motivation for drift-aware retraining.</p>
        </details>
      </div>
    </section>
  </main>

  <script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>
<script>
const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const PAGE_ORDER = ['hub', 'data', 'studio', 'benchmarks', 'diagnostics'];
let currentPage = 'hub';
let zoomLevel = 1.0;
let cachedCurve = null;
let currentTotals = {{ total: 0, reg: 0, cas: 0 }};

// 1. Multi-Page Frosted Navigation + PillNav
function movePill(btn, immediate) {{
  const nav = document.getElementById('pill-nav');
  const bg = document.getElementById('pill-bg');
  if (!nav || !bg || !btn) return;
  const nr = nav.getBoundingClientRect();
  const br = btn.getBoundingClientRect();
  const x = br.left - nr.left - 4;
  const w = br.width;
  document.querySelectorAll('.pill-btn').forEach(b => b.classList.toggle('is-active', b === btn));
  if (immediate || prefersReduced || !window.gsap) {{
    bg.style.transform = `translateX(${{x}}px)`; bg.style.width = `${{w}}px`;
  }} else {{
    gsap.to(bg, {{ x, width: w, duration: 0.32, ease: 'power3.out', overwrite: 'auto' }});
  }}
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

  const activeEl = document.getElementById('page-' + pageId);
  if (!prefersReduced && window.gsap && activeEl) {{
    gsap.fromTo(activeEl, {{ opacity: 0, y: 12 }}, {{ opacity: 1, y: 0, duration: 0.34, ease: 'power2.out', clearProps: 'transform' }});
  }}

  window.scrollTo({{ top: 0, behavior: prefersReduced ? 'auto' : 'smooth' }});
  if (pageId === 'studio') requestAnimationFrame(drawWires);
  if (pageId === 'hub' || pageId === 'diagnostics') {{
    activeEl.querySelectorAll('.decrypt-name').forEach((el, i) => setTimeout(() => scrambleText(el), i * 110));
  }}
}}

function nextPage() {{
  const idx = PAGE_ORDER.indexOf(currentPage);
  const nextId = idx < PAGE_ORDER.length - 1 ? PAGE_ORDER[idx + 1] : 'hub';
  goPage(nextId);
}}

// 2. DAG Canvas & Wires
const EDGES = [
  ['n-data', 'n-split'], ['n-split', 'n-feat'],
  ['n-feat', 'n-track-a'], ['n-feat', 'n-track-b'],
  ['n-track-a', 'n-score-a'], ['n-track-b', 'n-score-b'],
  ['n-score-a', 'n-eval'], ['n-score-b', 'n-eval'],
];
const DEFAULT_POS = {{
  'n-data': {{ left: 245, top: 48 }}, 'n-split': {{ left: 245, top: 142 }},
  'n-feat': {{ left: 245, top: 236 }}, 'n-track-a': {{ left: 45, top: 342 }},
  'n-track-b': {{ left: 445, top: 342 }}, 'n-score-a': {{ left: 45, top: 446 }},
  'n-score-b': {{ left: 445, top: 446 }}, 'n-eval': {{ left: 245, top: 548 }},
}};
const NODE_DETAILS = {{
  'n-data': {{ title: 'UCI Bike Sharing (hour.csv)', desc: '17,379 hourly observations (2011–2012, Capital Bikeshare). Zero missing values, zero duplicates. Target cnt = casual + registered.', owner: 'Swattik Bhattacharjee (25E102B55) · src/eda.py' }},
  'n-split': {{ title: 'Chronological Split & Leakage Guard', desc: 'Sorted by (dteday, hr, instant). Drops instant, dteday, casual, registered from predictors. First 80% (13,903 rows) dev; final 20% (3,476 rows) future test.', owner: 'Priti Pragya Pradhan (25E116D30) · src/preprocessing.py' }},
  'n-feat': {{ title: 'Feature Engineering & Scaling', desc: '24 Regime-A predictors (sin/cos cyclical, rush flags, weather interactions) + 6 strictly past causal lags (Regime B). Fold-local StandardScaler + OneHotEncoder.', owner: 'Priti Pragya Pradhan (25E116D30) · src/features.py' }},
  'n-track-a': {{ title: 'Branch A: XGB + HistGB Ensemble', desc: '10 models benchmarked on 5-fold TimeSeriesSplit CV. Ensemble wins CV (46.36 MAE); HistGB scores 40.08 Test MAE, 0.9187 R².', owner: 'Pratyush Biswal (25E102B91) · src/models.py & src/tuning.py' }},
  'n-track-b': {{ title: 'Branch B: Decomposed + Causal Lags', desc: 'Predicts log1p(casual) + log1p(registered) separately (0.9112 R²). Adding causal past lags lowers test error to MAE 31.10, RMSE 50.56, R² 0.9474.', owner: 'Pratyush Biswal (25E102B91) · src/advanced_modeling.py' }},
  'n-score-a': {{ title: 'Efficiency & Pareto Audit', desc: 'XGBoost runs in 2.55 ms/1k rows at 261.5 KB (82× smaller & 7.5× faster than Random Forest at 21,489 KB).', owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/advanced_modeling.py' }},
  'n-score-b': {{ title: 'Conformalized Quantile Regression (CQR)', desc: 'Calibrates P10–P90 quantile intervals (q_hat = 9.1), boosting 80%-interval coverage from 57.62% to 71.49%.', owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/advanced_modeling.py' }},
  'n-eval': {{ title: 'Evaluate & Live FastAPI Service', desc: 'Computes MAE/MSE/RMSE/R², permutation XAI, 15 diagnostic plots, 5 passing unit tests, and real-time inference API.', owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/evaluation.py & app.py' }},
}};

let pulseTweens = [];
function drawWires() {{
  const svg = document.getElementById('wires-svg');
  const mini = document.getElementById('minimap-svg');
  if (!svg) return;
  pulseTweens.forEach(t => t.kill());
  pulseTweens = [];
  let pathsHtml = '', miniHtml = '';
  EDGES.forEach(([fromId, toId], idx) => {{
    const a = document.getElementById(fromId), b = document.getElementById(toId);
    if (!a || !b || a.offsetWidth === 0) return;
    const x1 = a.offsetLeft + a.offsetWidth / 2, y1 = a.offsetTop + a.offsetHeight;
    const x2 = b.offsetLeft + b.offsetWidth / 2, y2 = b.offsetTop;
    const cy = (y1 + y2) / 2;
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
  svg.innerHTML = pathsHtml;
  if (mini) mini.innerHTML = miniHtml;
  if (!prefersReduced && window.gsap) {{
    EDGES.forEach((_, idx) => {{
      const path = document.getElementById(`wire-${{idx}}`);
      const dot = document.getElementById(`pulse-${{idx}}`);
      if (!path || !dot || !path.getTotalLength) return;
      const len = path.getTotalLength(), obj = {{ t: 0 }};
      pulseTweens.push(gsap.to(obj, {{
        t: 1, duration: 1.9 + (idx % 3) * 0.25, repeat: -1, ease: 'none', delay: idx * 0.16,
        onUpdate: () => {{
          const pt = path.getPointAtLength(obj.t * len);
          dot.setAttribute('cx', pt.x.toFixed(1)); dot.setAttribute('cy', pt.y.toFixed(1));
        }}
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
    node.style.left = Math.max(10, ox + dx) + 'px'; node.style.top = Math.max(40, oy + dy) + 'px';
    drawWires();
  }});
  window.addEventListener('mouseup', () => {{
    if (!dragging) return; dragging = false; node.style.zIndex = '';
    if (!moved) selectNode(node.id);
  }});
}});

function setZoom(val) {{
  zoomLevel = Math.max(0.65, Math.min(1.25, val));
  document.getElementById('canvas-stage').style.transform = `scale(${{zoomLevel}})`;
  document.getElementById('zoom-label').textContent = Math.round(zoomLevel * 100) + '%';
}}
function resetPositions() {{
  Object.entries(DEFAULT_POS).forEach(([id, pos]) => {{
    const el = document.getElementById(id);
    if (el) {{ el.style.left = pos.left + 'px'; el.style.top = pos.top + 'px'; }}
  }});
  setZoom(1.0); drawWires();
}}
function filterPalette(q) {{
  const s = q.trim().toLowerCase();
  document.querySelectorAll('.pal-item').forEach(b => b.style.display = b.textContent.toLowerCase().includes(s) ? 'flex' : 'none');
}}
function switchInspector(tab) {{
  document.getElementById('itab-sim').classList.toggle('is-active', tab === 'sim');
  document.getElementById('itab-props').classList.toggle('is-active', tab === 'props');
  document.getElementById('insp-sim').style.display = tab === 'sim' ? 'block' : 'none';
  document.getElementById('insp-props').style.display = tab === 'props' ? 'block' : 'none';
}}
function animatePipelineExecution() {{
  if (currentPage !== 'studio') goPage('studio');
  if (prefersReduced || !window.gsap) return;
  const order = ['n-data', 'n-split', 'n-feat', 'n-track-a', 'n-track-b', 'n-score-a', 'n-score-b', 'n-eval'];
  const tl = gsap.timeline({{ onComplete: () => document.querySelectorAll('.wire-path').forEach(w => w.classList.remove('is-active')) }});
  order.forEach((id, idx) => {{
    const el = document.getElementById(id);
    tl.call(() => {{
      el.classList.add('is-running'); selectNode(id);
      document.querySelectorAll('.wire-path').forEach((w, wi) => w.classList.toggle('is-active', wi <= idx));
    }})
    .fromTo(el, {{ scale: 0.97 }}, {{ scale: 1.03, duration: 0.16, yoyo: true, repeat: 1, ease: 'power2.out' }})
    .call(() => el.classList.remove('is-running'));
  }});
}}

function selectFigure(src, btn) {{
  document.getElementById('fig-preview').src = src;
  document.querySelectorAll('.fig-chip').forEach(c => c.classList.toggle('is-active', c === btn));
}}

function scrambleText(el) {{
  if (prefersReduced) return;
  const target = el.dataset.text || el.textContent;
  const glyphs = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  let iter = 0;
  clearInterval(el._timer);
  el._timer = setInterval(() => {{
    el.textContent = target.split('').map((ch, idx) => ch === ' ' ? ' ' : (idx < iter ? target[idx] : glyphs[Math.floor(Math.random() * glyphs.length)])).join('');
    if (iter >= target.length) clearInterval(el._timer);
    iter += 0.6;
  }}, 22);
}}

// 3. Live FastAPI Simulator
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
  }};
}}
function syncReadouts(s) {{
  const hrStr = String(s.hr).padStart(2, '0') + ':00';
  document.getElementById('hr_v').textContent = hrStr;
  document.getElementById('active-hour-tag').textContent = hrStr;
  document.getElementById('temp_v').textContent = s.temp_c + '°C';
  document.getElementById('hum_v').textContent = s.hum_pct + '%';
  document.getElementById('wind_v').textContent = s.wind_kmh + ' km/h';
}}
function animateKpi(elId, fromVal, toVal) {{
  const el = document.getElementById(elId);
  if (prefersReduced || !window.gsap) {{ el.textContent = toVal.toFixed(1); return; }}
  const obj = {{ val: fromVal }};
  gsap.to(obj, {{ val: toVal, duration: 0.36, ease: 'power2.out', onUpdate: () => {{ el.textContent = obj.val.toFixed(1); }} }});
}}
function renderSvg(curve, activeHr, animateDraw) {{
  const svg = document.getElementById('day-svg');
  const W = 360, H = 132, padL = 30, padR = 10, padT = 10, padB = 20;
  const maxY = Math.max(100, ...curve.p90) * 1.08;
  const xOf = h => padL + (h / 23) * (W - padL - padR);
  const yOf = v => padT + (1 - v / maxY) * (H - padT - padB);
  let grid = '';
  for (let i = 0; i <= 3; i++) {{
    const val = Math.round((maxY / 3) * i), y = yOf(val);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-width="1" />`;
    grid += `<text x="${{padL - 4}}" y="${{y + 3}}" text-anchor="end" font-size="8.5" fill="#64748b" font-family="JetBrains Mono">${{val}}</text>`;
  }}
  for (let h = 0; h < 24; h += 6) grid += `<text x="${{xOf(h)}}" y="${{H - 5}}" text-anchor="middle" font-size="8.5" fill="#64748b" font-family="JetBrains Mono">${{String(h).padStart(2,'0')}}</text>`;
  const upper = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p90[i]).toFixed(1)}}`);
  const lower = curve.hours.slice().reverse().map((h, idx) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p10[23 - idx]).toFixed(1)}}`);
  const band = `<polygon points="${{upper.concat(lower).join(' ')}}" fill="rgba(2, 132, 199, 0.16)" />`;
  const line = `<polyline id="curve-line" fill="none" stroke="#0f4c81" stroke-width="2.2" points="${{curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.total[i]).toFixed(1)}}`).join(' ')}}" />`;
  const ax = xOf(activeHr), ay = yOf(curve.total[activeHr]);
  const marker = `<line x1="${{ax}}" y1="${{padT}}" x2="${{ax}}" y2="${{H - padB}}" stroke="#d97706" stroke-dasharray="2.5,2.5" /><circle cx="${{ax}}" cy="${{ay}}" r="4" fill="#d97706" stroke="#fff" stroke-width="1.5" />`;
  svg.innerHTML = grid + band + line + marker;
  if (animateDraw && !prefersReduced && window.gsap) {{
    const poly = document.getElementById('curve-line');
    if (poly && poly.getTotalLength) {{
      const len = poly.getTotalLength();
      gsap.fromTo(poly, {{ strokeDasharray: len, strokeDashoffset: len }}, {{ strokeDashoffset: 0, duration: 0.6, ease: 'power2.out' }});
    }}
  }}
}}
async function onInputChange(refreshCurve) {{
  const s = readState();
  syncReadouts(s);
  const pRes = await fetch('/api/predict', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s) }});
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
  let shouldDraw = false;
  if (refreshCurve || !cachedCurve) {{
    const cRes = await fetch('/api/day_curve', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s) }});
    cachedCurve = await cRes.json(); shouldDraw = true;
  }}
  renderSvg(cachedCurve, s.hr, shouldDraw);
}}
function applyPreset(hr, season, mnth, wd, hol, ws, temp, hum, wind) {{
  document.getElementById('hr').value = hr; document.getElementById('season').value = season;
  document.getElementById('mnth').value = mnth; document.getElementById('workingday').value = wd;
  document.getElementById('holiday').value = hol; document.getElementById('weathersit').value = ws;
  document.getElementById('temp_c').value = temp; document.getElementById('hum_pct').value = hum;
  document.getElementById('wind_kmh').value = wind;
  onInputChange(true);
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
