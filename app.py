"""
SmartRide Visual ML Studio (FastAPI + Uvicorn).

Interactive 3-pane ML Workbench inspired by visual ML pipeline studios:
  - Left Module Palette (search & filter pipeline stages + team/diagnostics)
  - Center Interactive DAG Canvas (draggable nodes, live re-routing SVG Bezier wires,
    GSAP traveling data-packet pulses, sequential 'Run Pipeline' execution wave,
    zoom controls & live Mini-Map)
  - Right Live Inspector Panel (node-specific real metrics, interactive FastAPI demand
    simulator + 24-hour CQR curve, XAI feature importance, 15 diagnostic figures,
    and 4-member Team showcase with ReactBits DecryptedText)

Run with:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import json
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

app = FastAPI(title="SmartRide — Visual ML Studio")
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
        f"<td class='num'>{r['Inference Latency (ms/1k)']:.2f}&nbsp;ms</td>"
        f"<td class='num'>{r['Model Size (KB)']:.1f}&nbsp;KB</td></tr>"
        for r in eff_rows[:7]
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
    first_fig = f"/figures/{fig_files[0]}" if fig_files else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#f3f5f8" />
  <title>SmartRide ML Studio — Interactive Pipeline Workbench</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #f1f4f8;
      --surface: #ffffff;
      --surface-subtle: #f8fafc;
      --rail: #0f4c81;
      --rail-dark: #0b3a63;
      --ink: #0f172a;
      --ink-muted: #475569;
      --line: #dbe2ea;
      --accent: #0284c7;
      --accent-soft: #e0f2fe;
      --emerald: #059669;
      --emerald-soft: #d1fae5;
      --amber: #d97706;
      --amber-soft: #fef3c7;
      --shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
      --radius: 8px;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--ink); font-family: 'Instrument Sans', system-ui, sans-serif; -webkit-font-smoothing: antialiased; }}
    :focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

    /* STUDIO SHELL: TOPBAR + 3-PANE WORKBENCH + BOTTOM BAR */
    .studio-shell {{
      display: grid;
      grid-template-rows: 52px 1fr 44px;
      height: 100vh;
      overflow: hidden;
    }}
    @media (max-width: 1120px) {{
      .studio-shell {{ height: auto; grid-template-rows: auto auto auto; overflow: visible; }}
    }}

    /* TOPBAR */
    .topbar {{
      display: flex; align-items: center; justify-content: space-between; gap: 14px;
      background: var(--surface); border-bottom: 1px solid var(--line); padding: 0 16px;
      z-index: 40;
    }}
    .brand-group {{ display: flex; align-items: center; gap: 12px; min-width: 0; }}
    .brand-mark {{
      width: 28px; height: 28px; border-radius: 6px; background: var(--rail);
      color: #fff; display: grid; place-items: center; font-family: 'JetBrains Mono', monospace;
      font-weight: 700; font-size: 13px; flex-shrink: 0;
    }}
    .exp-title {{ font-size: 14px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .exp-badge {{
      font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--emerald);
      background: var(--emerald-soft); padding: 2px 8px; border-radius: 999px; font-weight: 600;
    }}

    /* REACTBITS PILLNAV IN TOPBAR */
    .pill-nav {{
      position: relative; display: inline-flex; align-items: center; gap: 2px;
      padding: 3px; border-radius: 999px; background: var(--bg); border: 1px solid var(--line);
    }}
    .pill-bg {{
      position: absolute; top: 3px; left: 3px; height: calc(100% - 6px); width: 0;
      border-radius: 999px; background: var(--rail); pointer-events: none; z-index: 0;
    }}
    .pill-btn {{
      position: relative; z-index: 1; appearance: none; border: none; background: transparent;
      color: var(--ink-muted); font-family: inherit; font-size: 12px; font-weight: 600;
      padding: 5px 12px; border-radius: 999px; cursor: pointer; white-space: nowrap;
      transition: color 160ms ease;
    }}
    .pill-btn:hover, .pill-btn.is-active {{ color: #ffffff; }}

    .top-actions {{ display: flex; align-items: center; gap: 8px; }}
    .run-btn {{
      appearance: none; border: none; border-radius: 6px; background: var(--rail); color: #fff;
      font-family: inherit; font-size: 12.5px; font-weight: 600; padding: 7px 14px; cursor: pointer;
      display: inline-flex; align-items: center; gap: 6px;
      transition: background-color 150ms ease, transform 120ms ease;
    }}
    .run-btn:hover {{ background: var(--rail-dark); transform: translateY(-1px); }}
    .run-btn:active {{ transform: translateY(0); }}

    /* 3-PANE WORKBENCH */
    .workbench {{
      display: grid;
      grid-template-columns: 52px 248px 1fr 410px;
      min-height: 0;
      overflow: hidden;
    }}
    @media (max-width: 1120px) {{
      .workbench {{ grid-template-columns: 1fr; overflow: visible; }}
    }}

    /* FAR-LEFT ICON RAIL (Azure ML style) */
    .icon-rail {{
      background: var(--rail); color: rgba(255,255,255,0.82);
      display: flex; flex-direction: column; align-items: center; padding: 10px 0; gap: 8px;
    }}
    @media (max-width: 1120px) {{ .icon-rail {{ flex-direction: row; justify-content: center; padding: 8px; }} }}
    .rail-btn {{
      width: 36px; height: 36px; border-radius: 6px; border: none; background: transparent;
      color: inherit; cursor: pointer; display: grid; place-items: center; font-size: 15px;
      transition: background-color 140ms ease, color 140ms ease;
    }}
    .rail-btn:hover, .rail-btn.is-active {{ background: rgba(255,255,255,0.18); color: #ffffff; }}

    /* MODULE PALETTE SIDEBAR */
    .palette {{
      background: var(--surface); border-right: 1px solid var(--line);
      display: flex; flex-direction: column; min-height: 0; overflow-y: auto; padding: 12px;
    }}
    .search-box {{
      width: 100%; padding: 7px 10px; border-radius: 6px; border: 1px solid var(--line);
      background: var(--surface-subtle); font-family: inherit; font-size: 12.5px; color: var(--ink);
      margin-bottom: 12px;
    }}
    .pal-group {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); margin: 10px 0 6px; }}
    .pal-item {{
      width: 100%; text-align: left; border: 1px solid transparent; background: transparent;
      border-radius: 6px; padding: 7px 9px; font-family: inherit; font-size: 12.5px;
      color: var(--ink); cursor: pointer; display: flex; align-items: center; justify-content: space-between; gap: 6px;
      transition: background-color 140ms ease, border-color 140ms ease, transform 120ms ease;
    }}
    .pal-item:hover {{ background: var(--surface-subtle); border-color: var(--line); transform: translateX(2px); }}
    .pal-item.is-selected {{ background: var(--accent-soft); border-color: #7dd3fc; color: var(--rail-dark); font-weight: 600; }}
    .pal-tag {{ font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--ink-muted); }}

    /* CENTER CANVAS WITH BLUEPRINT + CONTOUR + GRAIN */
    .canvas-wrap {{
      position: relative;
      background-color: #f6f8fb;
      background-image:
        radial-gradient(circle, #cbd5e1 1px, transparent 1px),
        linear-gradient(to right, rgba(203, 213, 225, 0.25) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(203, 213, 225, 0.25) 1px, transparent 1px);
      background-size: 24px 24px, 96px 96px, 96px 96px;
      overflow: hidden;
      min-height: 540px;
    }}
    .canvas-header {{
      position: absolute; top: 12px; left: 16px; right: 16px; z-index: 10;
      display: flex; justify-content: space-between; align-items: center; pointer-events: none;
    }}
    .canvas-pill {{
      pointer-events: auto; background: rgba(255,255,255,0.9); backdrop-filter: blur(8px);
      border: 1px solid var(--line); border-radius: 999px; padding: 4px 12px;
      font-size: 11.5px; color: var(--ink-muted); font-family: 'JetBrains Mono', monospace;
    }}
    .canvas-stage {{
      position: relative; width: 100%; height: 100%; transform-origin: 0 0;
    }}
    svg.wires-svg {{
      position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible;
    }}
    .wire-path {{
      fill: none; stroke: #94a3b8; stroke-width: 1.8; transition: stroke 200ms ease;
    }}
    .wire-path.is-active {{ stroke: var(--accent); stroke-width: 2.4; }}
    .wire-pulse {{ fill: var(--accent); filter: drop-shadow(0 0 4px rgba(2,132,199,0.65)); }}

    /* DRAGGABLE PIPELINE NODES */
    .dag-node {{
      position: absolute; width: 214px;
      background: var(--surface); border: 1px solid #cbd5e1; border-radius: var(--radius);
      box-shadow: var(--shadow); padding: 9px 11px; cursor: grab; user-select: none;
      transition: border-color 160ms ease, box-shadow 160ms ease;
    }}
    .dag-node:hover {{ border-color: var(--accent); box-shadow: 0 8px 22px rgba(2, 132, 199, 0.14); }}
    .dag-node.is-selected {{ border: 2px solid var(--accent); box-shadow: 0 0 0 4px rgba(2, 132, 199, 0.14); }}
    .dag-node.is-running {{ border-color: var(--amber); box-shadow: 0 0 0 4px rgba(217, 119, 6, 0.18); }}
    .dag-node:active {{ cursor: grabbing; }}
    .node-top {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 3px; }}
    .node-kind {{
      font-family: 'JetBrains Mono', monospace; font-size: 10px; font-weight: 600;
      text-transform: uppercase; letter-spacing: 0.05em; color: var(--rail);
    }}
    .node-status {{
      font-family: 'JetBrains Mono', monospace; font-size: 10px; color: var(--emerald);
      background: var(--emerald-soft); padding: 1px 6px; border-radius: 999px;
    }}
    .node-title {{ font-size: 12.5px; font-weight: 700; color: var(--ink); line-height: 1.25; }}
    .node-sub {{ font-size: 11px; color: var(--ink-muted); margin-top: 2px; font-variant-numeric: tabular-nums; }}
    .port-in, .port-out {{
      position: absolute; left: 50%; transform: translateX(-50%);
      width: 9px; height: 9px; border-radius: 50%; background: #fff; border: 2px solid #64748b;
    }}
    .port-in {{ top: -5px; }}
    .port-out {{ bottom: -5px; }}
    .dag-node.is-selected .port-in, .dag-node.is-selected .port-out {{ border-color: var(--accent); }}

    /* MINIMAP + ZOOM BAR (Azure ML bottom-left overlay) */
    .minimap-box {{
      position: absolute; left: 16px; bottom: 16px; z-index: 15;
      background: rgba(255,255,255,0.95); border: 1px solid var(--line); border-radius: 8px;
      box-shadow: var(--shadow); padding: 8px; width: 174px;
    }}
    .minimap-title {{ font-size: 10.5px; font-weight: 700; color: var(--ink-muted); margin-bottom: 5px; display: flex; justify-content: space-between; }}
    .zoom-row {{
      display: flex; align-items: center; justify-content: space-between; gap: 4px; margin-top: 6px;
    }}
    .zoom-btn {{
      border: 1px solid var(--line); background: var(--surface-subtle); border-radius: 4px;
      font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 2px 7px; cursor: pointer;
    }}
    .zoom-btn:hover {{ background: var(--accent-soft); border-color: #7dd3fc; }}

    /* FULL-VIEW OVERLAYS INSIDE CENTER PANE (when Benchmarks / Figures / Team tab selected) */
    .center-view {{ display: none; height: 100%; overflow-y: auto; padding: 20px 24px; background: var(--surface-subtle); }}
    .center-view.is-open {{ display: block; }}
    .canvas-view {{ height: 100%; }}
    .canvas-view.is-hidden {{ display: none; }}

    /* RIGHT INSPECTOR PANEL */
    .inspector {{
      background: var(--surface); border-left: 1px solid var(--line);
      display: flex; flex-direction: column; min-height: 0; overflow-y: auto; padding: 14px 16px;
    }}
    .insp-head {{
      border-bottom: 1px solid var(--line); padding-bottom: 10px; margin-bottom: 12px;
      display: flex; justify-content: space-between; align-items: center; gap: 8px;
    }}
    .insp-title {{ font-size: 14px; font-weight: 700; margin: 0; }}
    .insp-tabs {{ display: flex; gap: 6px; margin-bottom: 12px; }}
    .itab {{
      flex: 1; border: 1px solid var(--line); background: var(--surface-subtle); border-radius: 6px;
      padding: 6px 8px; font-size: 11.5px; font-weight: 600; color: var(--ink-muted); cursor: pointer;
    }}
    .itab.is-active {{ background: var(--accent-soft); border-color: #7dd3fc; color: var(--rail-dark); }}

    .kpi-mini-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }}
    .kpi-mini {{
      background: var(--surface-subtle); border: 1px solid var(--line); border-radius: 6px; padding: 9px 10px;
    }}
    .kpi-mini .lbl {{ font-size: 10.5px; color: var(--ink-muted); }}
    .kpi-mini .num {{ font-size: 19px; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--ink); }}
    .kpi-mini .sub {{ font-size: 10.5px; color: var(--ink-muted); font-variant-numeric: tabular-nums; }}

    .advisory {{
      padding: 9px 11px; border-radius: 6px; font-size: 12px; font-weight: 500;
      background: var(--emerald-soft); border: 1px solid #6ee7b7; color: #065f46; margin-bottom: 12px;
    }}
    .advisory.surge {{ background: var(--amber-soft); border-color: #fcd34d; color: #92400e; }}

    .presets-mini {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
    .preset-chip {{
      border: 1px solid var(--line); background: var(--surface-subtle); border-radius: 999px;
      font-size: 11px; font-weight: 600; padding: 4px 10px; cursor: pointer; color: var(--ink);
      transition: background-color 140ms ease, border-color 140ms ease;
    }}
    .preset-chip:hover {{ background: var(--accent-soft); border-color: #7dd3fc; }}

    .field {{ margin-bottom: 10px; }}
    .field-head {{ display: flex; justify-content: space-between; font-size: 12px; font-weight: 500; margin-bottom: 3px; }}
    .val-readout {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--rail); font-variant-numeric: tabular-nums; }}
    input[type="range"] {{ width: 100%; accent-color: var(--rail); cursor: pointer; }}
    select {{
      width: 100%; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--line);
      background: var(--surface); color: var(--ink); font-size: 12.5px; font-family: inherit;
    }}
    .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}

    .chart-box {{
      border: 1px solid var(--line); border-radius: 8px; padding: 10px; background: var(--surface-subtle);
      margin-bottom: 12px;
    }}
    svg.curve-svg {{ width: 100%; height: auto; display: block; }}

    .card {{
      background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 16px; box-shadow: var(--shadow); margin-bottom: 16px;
    }}
    .card h3 {{ margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--rail); font-family: 'JetBrains Mono', monospace; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-muted); }}
    th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 11.5px; }}
    tbody tr:last-child td {{ border-bottom: none; }}

    .imp-row {{ display: grid; grid-template-columns: 96px 1fr 48px; align-items: center; gap: 8px; margin-bottom: 8px; }}
    .imp-name {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; }}
    .imp-track {{ height: 7px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }}
    .imp-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--rail), var(--accent)); }}
    .imp-val {{ font-family: 'JetBrains Mono', monospace; font-size: 11.5px; text-align: right; color: var(--rail); }}

    .team-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    @media (max-width: 760px) {{ .team-grid {{ grid-template-columns: 1fr; }} }}
    .team-card {{
      background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 18px; box-shadow: var(--shadow); transition: transform 180ms ease, border-color 180ms ease;
    }}
    .team-card:hover {{ transform: translateY(-2px); border-color: var(--accent); }}
    .m-badge {{
      display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 10.5px;
      background: var(--accent-soft); color: var(--rail-dark); padding: 2px 8px; border-radius: 999px; margin-bottom: 8px;
    }}
    .m-name {{ font-size: 20px; font-weight: 700; margin: 0 0 4px; }}
    .m-role {{ font-size: 12.5px; font-weight: 600; color: var(--accent); margin-bottom: 8px; }}
    .m-tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
    .m-tag {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; background: var(--bg); border: 1px solid var(--line); padding: 2px 7px; border-radius: 4px; }}

    /* BOTTOM STUDIO BAR */
    .bottombar {{
      background: var(--surface); border-top: 1px solid var(--line);
      display: flex; align-items: center; justify-content: space-between; padding: 0 16px;
      font-size: 12px; color: var(--ink-muted);
    }}
    .bottom-actions {{ display: flex; align-items: center; gap: 10px; }}
    .mini-action {{
      border: 1px solid var(--line); background: var(--surface-subtle); border-radius: 5px;
      padding: 4px 10px; font-size: 11.5px; font-weight: 600; color: var(--ink); cursor: pointer;
    }}
    .mini-action:hover {{ background: var(--accent-soft); border-color: #7dd3fc; }}
  </style>
</head>
<body>
  <div class="studio-shell">
    <!-- TOP STUDIO BAR -->
    <header class="topbar">
      <div class="brand-group">
        <div class="brand-mark">SR</div>
        <span class="exp-title">SmartRide: Bike Rental Demand Prediction (Compare Regimes &amp; Models)</span>
        <span class="exp-badge" id="run-status-pill">Finished · R² 0.9474</span>
      </div>

      <div class="pill-nav" id="pill-nav">
        <div class="pill-bg" id="pill-bg" aria-hidden="true"></div>
        <button type="button" class="pill-btn is-active" data-view="canvas" onclick="switchView('canvas', this)">Pipeline Canvas</button>
        <button type="button" class="pill-btn" data-view="benchmarks" onclick="switchView('benchmarks', this)">Benchmarks &amp; XAI</button>
        <button type="button" class="pill-btn" data-view="figures" onclick="switchView('figures', this)">Diagnostic Figures</button>
        <button type="button" class="pill-btn" data-view="team" onclick="switchView('team', this)">Team (4)</button>
      </div>

      <div class="top-actions">
        <button type="button" class="run-btn" id="run-pipeline-btn" onclick="animatePipelineExecution()">▶ Run Pipeline</button>
      </div>
    </header>

    <!-- 3-PANE WORKBENCH -->
    <div class="workbench">
      <!-- LEFT ICON RAIL -->
      <aside class="icon-rail" aria-label="Studio sections">
        <button type="button" class="rail-btn is-active" title="Pipeline Canvas" onclick="switchViewByName('canvas')">❖</button>
        <button type="button" class="rail-btn" title="Benchmarks & XAI" onclick="switchViewByName('benchmarks')">▤</button>
        <button type="button" class="rail-btn" title="Diagnostic Figures" onclick="switchViewByName('figures')">◔</button>
        <button type="button" class="rail-btn" title="Team Ownership" onclick="switchViewByName('team')">◈</button>
      </aside>

      <!-- LEFT MODULE PALETTE -->
      <aside class="palette" aria-label="Pipeline module palette">
        <input type="search" class="search-box" id="module-search" placeholder="Search pipeline modules…" oninput="filterPalette(this.value)" />

        <div class="pal-group">Saved Dataset</div>
        <button type="button" class="pal-item is-selected" data-node="n-data" onclick="selectNode('n-data')"><span>UCI hour.csv</span><span class="pal-tag">17,379</span></button>

        <div class="pal-group">Data Transformation</div>
        <button type="button" class="pal-item" data-node="n-split" onclick="selectNode('n-split')"><span>Chronological Split</span><span class="pal-tag">80/20</span></button>
        <button type="button" class="pal-item" data-node="n-feat" onclick="selectNode('n-feat')"><span>Feature Engineering</span><span class="pal-tag">24 cols</span></button>

        <div class="pal-group">Machine Learning Models</div>
        <button type="button" class="pal-item" data-node="n-track-a" onclick="selectNode('n-track-a')"><span>XGB + HistGB Ensemble</span><span class="pal-tag">Regime A</span></button>
        <button type="button" class="pal-item" data-node="n-track-b" onclick="selectNode('n-track-b')"><span>Decomposed + Lags</span><span class="pal-tag">Regime B</span></button>

        <div class="pal-group">Scoring &amp; Calibration</div>
        <button type="button" class="pal-item" data-node="n-score-a" onclick="selectNode('n-score-a')"><span>Efficiency &amp; Pareto</span><span class="pal-tag">2.55ms</span></button>
        <button type="button" class="pal-item" data-node="n-score-b" onclick="selectNode('n-score-b')"><span>Conformal CQR</span><span class="pal-tag">71.5%</span></button>

        <div class="pal-group">Evaluation &amp; Service</div>
        <button type="button" class="pal-item" data-node="n-eval" onclick="selectNode('n-eval')"><span>Evaluate &amp; FastAPI</span><span class="pal-tag">R² 0.95</span></button>
      </aside>

      <!-- CENTER AREA (CANVAS + FULL VIEWS) -->
      <main style="position:relative; min-height:0; overflow:hidden;">
        <!-- VIEW 1: INTERACTIVE DAG CANVAS -->
        <div id="view-canvas" class="canvas-view">
          <div class="canvas-wrap" id="canvas-wrap">
            <div class="canvas-header">
              <span class="canvas-pill">Drag any node · Click a node to inspect · Click ▶ Run Pipeline to animate flow</span>
              <span class="canvas-pill" id="active-node-pill">Selected: UCI hour.csv</span>
            </div>

            <div class="canvas-stage" id="canvas-stage">
              <svg class="wires-svg" id="wires-svg"></svg>

              <div class="dag-node is-selected" id="n-data" style="left:295px; top:48px;">
                <div class="node-top"><span class="node-kind">Dataset</span><span class="node-status">✓ Loaded</span></div>
                <div class="node-title">UCI Bike Sharing (hour.csv)</div>
                <div class="node-sub">17,379 rows × 17 cols · Zero nulls</div>
                <div class="port-out"></div>
              </div>

              <div class="dag-node" id="n-split" style="left:295px; top:146px;">
                <div class="port-in"></div>
                <div class="node-top"><span class="node-kind">Sanitizer</span><span class="node-status">✓ Leak-Free</span></div>
                <div class="node-title">Chronological Split &amp; Guard</div>
                <div class="node-sub">13,903 Dev / 3,476 Test · Drop casual/reg</div>
                <div class="port-out"></div>
              </div>

              <div class="dag-node" id="n-feat" style="left:295px; top:246px;">
                <div class="port-in"></div>
                <div class="node-top"><span class="node-kind">Transforms</span><span class="node-status">✓ 24+6 Cols</span></div>
                <div class="node-title">Feature Engineering &amp; Scale</div>
                <div class="node-sub">Sin/Cos cyclical, rush flags, weather, lags</div>
                <div class="port-out"></div>
              </div>

              <div class="dag-node" id="n-track-a" style="left:90px; top:356px;">
                <div class="port-in"></div>
                <div class="node-top"><span class="node-kind">Branch A</span><span class="node-status">✓ CV 46.36</span></div>
                <div class="node-title">XGB + HistGB Ensemble</div>
                <div class="node-sub">Calendar + Weather (Regime A · 10 models)</div>
                <div class="port-out"></div>
              </div>

              <div class="dag-node" id="n-track-b" style="left:490px; top:356px;">
                <div class="port-in"></div>
                <div class="node-top"><span class="node-kind">Branch B</span><span class="node-status">✓ R² 0.9474</span></div>
                <div class="node-title">Decomposed + Causal Lags</div>
                <div class="node-sub">log1p(casual) + log1p(reg) · Regime B</div>
                <div class="port-out"></div>
              </div>

              <div class="dag-node" id="n-score-a" style="left:90px; top:466px;">
                <div class="port-in"></div>
                <div class="node-top"><span class="node-kind">Score A</span><span class="node-status">✓ 40.08 MAE</span></div>
                <div class="node-title">Efficiency &amp; Pareto Audit</div>
                <div class="node-sub">HistGB 438 KB · XGB 2.55 ms/1k</div>
                <div class="port-out"></div>
              </div>

              <div class="dag-node" id="n-score-b" style="left:490px; top:466px;">
                <div class="port-in"></div>
                <div class="node-top"><span class="node-kind">Score B</span><span class="node-status">✓ CQR 71.5%</span></div>
                <div class="node-title">Conformal CQR Intervals</div>
                <div class="node-sub">P10–P90 calibrated (q_hat = 9.1)</div>
                <div class="port-out"></div>
              </div>

              <div class="dag-node" id="n-eval" style="left:295px; top:574px;">
                <div class="port-in"></div>
                <div class="node-top"><span class="node-kind">Web Service</span><span class="node-status">✓ Live</span></div>
                <div class="node-title">Evaluate Model &amp; FastAPI</div>
                <div class="node-sub">MAE 31.10 · RMSE 50.56 · R² 0.9474</div>
              </div>
            </div>

            <!-- MINIMAP + ZOOM CONTROLS -->
            <div class="minimap-box">
              <div class="minimap-title"><span>Mini Map</span><span id="zoom-label">100%</span></div>
              <svg id="minimap-svg" viewBox="0 0 820 680" width="156" height="96" style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:4px;"></svg>
              <div class="zoom-row">
                <button type="button" class="zoom-btn" onclick="setZoom(zoomLevel - 0.1)">−</button>
                <button type="button" class="zoom-btn" onclick="setZoom(1)">1:1</button>
                <button type="button" class="zoom-btn" onclick="setZoom(zoomLevel + 0.1)">+</button>
                <button type="button" class="zoom-btn" onclick="resetPositions()">Reset</button>
              </div>
            </div>
          </div>
        </div>

        <!-- VIEW 2: BENCHMARKS & XAI -->
        <div id="view-benchmarks" class="center-view">
          <div class="card">
            <h3>Strategy &amp; Regime Progression (Held-Out Chronological Test)</h3>
            <table>
              <thead><tr><th>Strategy</th><th class="num">MAE</th><th class="num">MSE</th><th class="num">RMSE</th><th class="num">R²</th></tr></thead>
              <tbody>{comp_rows_html}</tbody>
            </table>
          </div>
          <div class="card">
            <h3>Full 10-Model Comparison (5-Fold TimeSeriesSplit CV + Held-Out Test)</h3>
            <table>
              <thead><tr><th>Model</th><th class="num">CV MAE</th><th class="num">Test MAE</th><th class="num">Test MSE</th><th class="num">Test RMSE</th><th class="num">Test R²</th></tr></thead>
              <tbody>{model_rows_html}</tbody>
            </table>
          </div>
          <div class="two-col">
            <div class="card">
              <h3>Compute &amp; Memory Efficiency</h3>
              <table>
                <thead><tr><th>Model</th><th class="num">MAE</th><th class="num">R²</th><th class="num">Latency</th><th class="num">Size</th></tr></thead>
                <tbody>{eff_rows_html}</tbody>
              </table>
            </div>
            <div class="card">
              <h3>Feature Importance &amp; Ablation</h3>
              {perm_html}
              <table style="margin-top:14px;">
                <thead><tr><th>Feature Variant</th><th class="num">CV MAE</th><th class="num">CV RMSE</th><th class="num">CV R²</th></tr></thead>
                <tbody>{ablation_html}</tbody>
              </table>
            </div>
          </div>
        </div>

        <!-- VIEW 3: DIAGNOSTIC FIGURES -->
        <div id="view-figures" class="center-view">
          <div class="card">
            <h3>Diagnostic Plot Explorer (15 Verified Figures)</h3>
            <div style="display:flex; gap:10px; align-items:center; margin-bottom:12px;">
              <label for="fig-select" style="font-size:12.5px; font-weight:600;">Select Figure:</label>
              <select id="fig-select" onchange="document.getElementById('fig-preview').src=this.value;" style="max-width:360px;">{fig_options_html}</select>
            </div>
            <img id="fig-preview" src="{first_fig}" alt="SmartRide Diagnostic Plot" style="width:100%; max-height:520px; object-fit:contain; border:1px solid var(--line); border-radius:8px; background:#fff;" />
          </div>
        </div>

        <!-- VIEW 4: TEAM -->
        <div id="view-team" class="center-view">
          <div class="team-grid">
            <article class="team-card">
              <span class="m-badge">Member 01 · 25E102B55</span>
              <h3 class="m-name decrypt-name" data-text="Swattik Bhattacharjee">Swattik Bhattacharjee</h3>
              <div class="m-role">Data Audit, EDA &amp; Problem Framing</div>
              <p style="font-size:13px; color:var(--ink-muted); margin:0;">Chronological dataset audit, attribute schema with dtypes, target mode/variance stats, and 6 EDA figures.</p>
              <div class="m-tags"><span class="m-tag">src/eda.py</span><span class="m-tag">Ch. 1 &amp; Ch. 4</span></div>
            </article>
            <article class="team-card">
              <span class="m-badge">Member 02 · 25E116D30</span>
              <h3 class="m-name decrypt-name" data-text="Priti Pragya Pradhan">Priti Pragya Pradhan</h3>
              <div class="m-role">Leak-Free Features &amp; Preprocessing</div>
              <p style="font-size:13px; color:var(--ink-muted); margin:0;">Cyclical sin/cos encodings, behavioral commute flags, weather interactions, causal lags, and fold-local scaling.</p>
              <div class="m-tags"><span class="m-tag">src/features.py</span><span class="m-tag">src/preprocessing.py</span><span class="m-tag">Ch. 3 &amp; Ch. 5</span></div>
            </article>
            <article class="team-card">
              <span class="m-badge">Member 03 · 25E102B91</span>
              <h3 class="m-name decrypt-name" data-text="Pratyush Biswal">Pratyush Biswal</h3>
              <div class="m-role">Ensembles, Tuning &amp; Dual Regimes</div>
              <p style="font-size:13px; color:var(--ink-muted); margin:0;">10-model benchmark, 5-fold TimeSeriesSplit CV, Grid/Random search, casual+registered decomposition, and Regime B.</p>
              <div class="m-tags"><span class="m-tag">src/models.py</span><span class="m-tag">src/tuning.py</span><span class="m-tag">Ch. 2 &amp; Ch. 6</span></div>
            </article>
            <article class="team-card">
              <span class="m-badge">Team Lead · 25E118A71</span>
              <h3 class="m-name decrypt-name" data-text="Soumyajyoti Ranbir">Soumyajyoti Ranbir</h3>
              <div class="m-role">Evaluation, CQR, Tests &amp; Live Studio</div>
              <p style="font-size:13px; color:var(--ink-muted); margin:0;">MAE/MSE/RMSE/R² evaluation, efficiency Pareto, Conformalized Quantile Regression, unit tests, and ML Studio UI.</p>
              <div class="m-tags"><span class="m-tag">src/evaluation.py</span><span class="m-tag">app.py</span><span class="m-tag">Ch. 7 &amp; Ch. 8</span></div>
            </article>
          </div>
        </div>
      </main>

      <!-- RIGHT PROPERTIES & LIVE SIMULATOR INSPECTOR -->
      <aside class="inspector" aria-label="Properties and Live Inference">
        <div class="insp-head">
          <h2 class="insp-title" id="insp-heading">Live Inference &amp; Properties</h2>
          <span class="exp-badge" id="active-hour-tag">08:00</span>
        </div>

        <div class="insp-tabs">
          <button type="button" class="itab is-active" id="itab-sim" onclick="switchInspector('sim')">Live Simulator</button>
          <button type="button" class="itab" id="itab-props" onclick="switchInspector('props')">Node Details</button>
        </div>

        <!-- TAB A: LIVE SIMULATOR -->
        <div id="insp-sim">
          <div class="kpi-mini-grid" aria-live="polite">
            <div class="kpi-mini">
              <div class="lbl">Predicted Total</div>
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
              <div class="num" id="casual" style="color:var(--accent);">—</div>
              <div class="sub" id="cas_share">—</div>
            </div>
          </div>

          <div class="advisory" id="advisory-box"><span id="advisory">Loading forecast…</span></div>

          <div class="chart-box">
            <div style="display:flex; justify-content:space-between; font-size:11.5px; font-weight:600; margin-bottom:6px;">
              <span>24-Hour Conditional Profile (CQR Envelope)</span>
              <span style="color:var(--accent);">● Selected Hour</span>
            </div>
            <svg class="curve-svg" id="day-svg" viewBox="0 0 370 140"></svg>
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

        <!-- TAB B: SELECTED NODE PROPERTIES -->
        <div id="insp-props" style="display:none;">
          <div id="node-detail-body" style="font-size:12.5px; color:var(--ink-muted);"></div>
          <div class="card" style="margin-top:12px; padding:12px;">
            <h3>CQR Uncertainty Calibration</h3>
            <table>
              <thead><tr><th>Method</th><th class="num">Coverage</th><th class="num">Width</th><th class="num">P50 R²</th></tr></thead>
              <tbody>{uq_html}</tbody>
            </table>
          </div>
        </div>
      </aside>
    </div>

    <!-- BOTTOM STUDIO ACTION BAR -->
    <footer class="bottombar">
      <span>CSE 2793 MLW 1 · SmartRide Studio · UCI Bike Sharing (17,379 rows) · Seed 42</span>
      <div class="bottom-actions">
        <button type="button" class="mini-action" onclick="animatePipelineExecution()">▶ Replay Data Flow</button>
        <button type="button" class="mini-action" onclick="switchViewByName('benchmarks')">View Full Metrics</button>
        <button type="button" class="mini-action" onclick="switchViewByName('team')">Team Ownership</button>
      </div>
    </footer>
  </div>

  <script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>
<script>
const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let zoomLevel = 1.0;
let cachedCurve = null;
let currentTotals = {{ total: 0, reg: 0, cas: 0 }};

const EDGES = [
  ['n-data', 'n-split'],
  ['n-split', 'n-feat'],
  ['n-feat', 'n-track-a'],
  ['n-feat', 'n-track-b'],
  ['n-track-a', 'n-score-a'],
  ['n-track-b', 'n-score-b'],
  ['n-score-a', 'n-eval'],
  ['n-score-b', 'n-eval'],
];

const DEFAULT_POS = {{
  'n-data': {{ left: 295, top: 48 }},
  'n-split': {{ left: 295, top: 146 }},
  'n-feat': {{ left: 295, top: 246 }},
  'n-track-a': {{ left: 90, top: 356 }},
  'n-track-b': {{ left: 490, top: 356 }},
  'n-score-a': {{ left: 90, top: 466 }},
  'n-score-b': {{ left: 490, top: 466 }},
  'n-eval': {{ left: 295, top: 574 }},
}};

const NODE_DETAILS = {{
  'n-data': {{
    title: 'UCI Bike Sharing (hour.csv)',
    desc: '17,379 hourly observations (2011–2012, Capital Bikeshare Washington D.C.). Zero missing values, zero duplicates. Target cnt = casual + registered (mean 189.46, median 142, mode 5, std 181.39).',
    owner: 'Swattik Bhattacharjee (25E102B55) · src/eda.py'
  }},
  'n-split': {{
    title: 'Chronological Split & Leakage Guard',
    desc: 'Sorted by (dteday, hr, instant). Excludes instant, dteday, casual, and registered from predictors to prevent target leakage. First 80% (13,903 rows) development; final 20% (3,476 rows) held-out future test.',
    owner: 'Priti Pragya Pradhan (25E116D30) · src/preprocessing.py'
  }},
  'n-feat': {{
    title: 'Feature Engineering & Scaling',
    desc: 'Builds 24 Regime-A predictors (sin/cos cyclical hr/weekday/mnth, is_weekend, is_rush_hour, time_period, temp*hum, temp*wind, temp_feel_gap) + 6 strictly causal past demand lags (Regime B). StandardScaler + OneHotEncoder fitted fold-locally.',
    owner: 'Priti Pragya Pradhan (25E116D30) · src/features.py'
  }},
  'n-track-a': {{
    title: 'Branch A: XGB + HistGB Ensemble',
    desc: 'Benchmarks 10 models on 5-fold TimeSeriesSplit CV (Dummy, Linear, Ridge, DT, RF, GB, XGBoost, Tuned XGBoost, HistGB, MLP, Ensemble). Ensemble (XGB + HistGB) wins CV (MAE 46.36); HistGB hits Test MAE 40.08, R² 0.9187.',
    owner: 'Pratyush Biswal (25E102B91) · src/models.py & src/tuning.py'
  }},
  'n-track-b': {{
    title: 'Branch B: Decomposed + Causal Lags',
    desc: 'Models log1p(casual) and log1p(registered) separately, lifting Regime A R² to 0.9112. Adding strictly past operational lags (lag_1h, lag_2h, lag_24h, rolling 3h/24h) reduces error to MAE 31.10, RMSE 50.56, R² 0.9474.',
    owner: 'Pratyush Biswal (25E102B91) · src/advanced_modeling.py'
  }},
  'n-score-a': {{
    title: 'Efficiency & Pareto Audit',
    desc: 'Benchmarks latency & serialized footprint: XGBoost runs in 2.55 ms per 1,000 predictions at 261.5 KB (82× smaller and 7.5× faster than Random Forest at 21,489 KB).',
    owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/advanced_modeling.py'
  }},
  'n-score-b': {{
    title: 'Conformalized Quantile Regression (CQR)',
    desc: 'Calibrates HistGradientBoosting quantile models (P10, P50, P90) on the chronological dev calibration slice (q_hat = 9.1), lifting empirical 80%-interval coverage from 57.62% to 71.49%.',
    owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/advanced_modeling.py'
  }},
  'n-eval': {{
    title: 'Evaluate Model & Live FastAPI Service',
    desc: 'Computes full MAE, MSE, RMSE, R², permutation importance, hourly/seasonal error profiles, 15 PNG diagnostics, 5 passing unit tests, and serves real-time inference via FastAPI.',
    owner: 'Soumyajyoti Ranbir (25E118A71 · Team Lead) · src/evaluation.py & app.py'
  }},
}};

// 1. PillNav sliding background
function movePill(btn, immediate) {{
  const nav = document.getElementById('pill-nav');
  const bg = document.getElementById('pill-bg');
  if (!nav || !bg || !btn) return;
  const nr = nav.getBoundingClientRect();
  const br = btn.getBoundingClientRect();
  const x = br.left - nr.left - 3;
  const w = br.width;
  document.querySelectorAll('.pill-btn').forEach(b => b.classList.toggle('is-active', b === btn));
  if (immediate || prefersReduced || !window.gsap) {{
    bg.style.transform = `translateX(${{x}}px)`; bg.style.width = `${{w}}px`;
  }} else {{
    gsap.to(bg, {{ x, width: w, duration: 0.3, ease: 'power3.out', overwrite: 'auto' }});
  }}
}}

function switchView(name, btn) {{
  movePill(btn, false);
  const canvasView = document.getElementById('view-canvas');
  canvasView.classList.toggle('is-hidden', name !== 'canvas');
  ['benchmarks', 'figures', 'team'].forEach(v => {{
    document.getElementById('view-' + v).classList.toggle('is-open', v === name);
  }});
  document.querySelectorAll('.rail-btn').forEach((rb, i) => {{
    rb.classList.toggle('is-active', ['canvas', 'benchmarks', 'figures', 'team'][i] === name);
  }});
  if (name === 'team') {{
    document.querySelectorAll('.decrypt-name').forEach((el, i) => setTimeout(() => scrambleText(el), i * 110));
  }}
  if (name === 'canvas') requestAnimationFrame(drawWires);
}}

function switchViewByName(name) {{
  const btn = document.querySelector(`.pill-btn[data-view="${{name}}"]`);
  if (btn) switchView(name, btn);
}}

function switchInspector(tab) {{
  document.getElementById('itab-sim').classList.toggle('is-active', tab === 'sim');
  document.getElementById('itab-props').classList.toggle('is-active', tab === 'props');
  document.getElementById('insp-sim').style.display = tab === 'sim' ? 'block' : 'none';
  document.getElementById('insp-props').style.display = tab === 'props' ? 'block' : 'none';
}}

// 2. Draw Bezier wires + traveling GSAP pulses + MiniMap
let pulseTweens = [];
function drawWires() {{
  const svg = document.getElementById('wires-svg');
  const mini = document.getElementById('minimap-svg');
  if (!svg) return;
  pulseTweens.forEach(t => t.kill());
  pulseTweens = [];
  let pathsHtml = '';
  let miniHtml = '';

  EDGES.forEach(([fromId, toId], idx) => {{
    const a = document.getElementById(fromId);
    const b = document.getElementById(toId);
    if (!a || !b) return;
    const x1 = a.offsetLeft + a.offsetWidth / 2;
    const y1 = a.offsetTop + a.offsetHeight;
    const x2 = b.offsetLeft + b.offsetWidth / 2;
    const y2 = b.offsetTop;
    const cy = (y1 + y2) / 2;
    const d = `M ${{x1}} ${{y1}} C ${{x1}} ${{cy}}, ${{x2}} ${{cy}}, ${{x2}} ${{y2}}`;
    pathsHtml += `<path id="wire-${{idx}}" class="wire-path" d="${{d}}" />`;
    if (!prefersReduced) pathsHtml += `<circle id="pulse-${{idx}}" class="wire-pulse" r="3.5" cx="${{x1}}" cy="${{y1}}" />`;
    miniHtml += `<path d="${{d}}" fill="none" stroke="#94a3b8" stroke-width="3" />`;
  }});

  Object.keys(DEFAULT_POS).forEach(id => {{
    const el = document.getElementById(id);
    if (!el) return;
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
      const len = path.getTotalLength();
      const obj = {{ t: 0 }};
      const tw = gsap.to(obj, {{
        t: 1, duration: 1.9 + (idx % 3) * 0.25, repeat: -1, ease: 'none', delay: idx * 0.18,
        onUpdate: () => {{
          const pt = path.getPointAtLength(obj.t * len);
          dot.setAttribute('cx', pt.x.toFixed(1));
          dot.setAttribute('cy', pt.y.toFixed(1));
        }}
      }});
      pulseTweens.push(tw);
    }});
  }}
}}

// 3. Draggable DAG Nodes + Selection
function selectNode(id) {{
  document.querySelectorAll('.dag-node').forEach(n => n.classList.toggle('is-selected', n.id === id));
  document.querySelectorAll('.pal-item').forEach(p => p.classList.toggle('is-selected', p.dataset.node === id));
  const info = NODE_DETAILS[id];
  if (info) {{
    document.getElementById('active-node-pill').textContent = 'Selected: ' + info.title;
    document.getElementById('node-detail-body').innerHTML =
      `<h4 style="margin:0 0 6px; color:var(--ink); font-size:14px;">${{info.title}}</h4>` +
      `<p style="margin:0 0 8px; line-height:1.5;">${{info.desc}}</p>` +
      `<div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:var(--rail); background:var(--accent-soft); padding:6px 8px; border-radius:6px;">Owner: ${{info.owner}}</div>`;
  }}
  drawWires();
  if (id !== 'n-eval') switchInspector('props');
  else switchInspector('sim');
}}

document.querySelectorAll('.dag-node').forEach(node => {{
  let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0, moved = false;
  node.addEventListener('mousedown', e => {{
    dragging = true; moved = false;
    sx = e.clientX; sy = e.clientY;
    ox = node.offsetLeft; oy = node.offsetTop;
    node.style.zIndex = 20;
  }});
  window.addEventListener('mousemove', e => {{
    if (!dragging) return;
    const dx = (e.clientX - sx) / zoomLevel;
    const dy = (e.clientY - sy) / zoomLevel;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
    node.style.left = Math.max(12, ox + dx) + 'px';
    node.style.top = Math.max(44, oy + dy) + 'px';
    drawWires();
  }});
  window.addEventListener('mouseup', () => {{
    if (!dragging) return;
    dragging = false;
    node.style.zIndex = '';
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
  setZoom(1.0);
  drawWires();
}}

function filterPalette(query) {{
  const q = query.trim().toLowerCase();
  document.querySelectorAll('.pal-item').forEach(btn => {{
    btn.style.display = btn.textContent.toLowerCase().includes(q) ? 'flex' : 'none';
  }});
}}

// 4. Sequential 'Run Pipeline' Wave Animation
function animatePipelineExecution() {{
  switchViewByName('canvas');
  if (prefersReduced || !window.gsap) return;
  const order = ['n-data', 'n-split', 'n-feat', 'n-track-a', 'n-track-b', 'n-score-a', 'n-score-b', 'n-eval'];
  const pill = document.getElementById('run-status-pill');
  pill.textContent = 'Running Pipeline…';
  pill.style.background = '#fef3c7';
  pill.style.color = '#92400e';

  const tl = gsap.timeline({{
    onComplete: () => {{
      pill.textContent = 'Finished · R² 0.9474';
      pill.style.background = '#d1fae5';
      pill.style.color = '#059669';
      document.querySelectorAll('.wire-path').forEach(w => w.classList.remove('is-active'));
    }}
  }});

  order.forEach((id, idx) => {{
    const el = document.getElementById(id);
    tl.call(() => {{
      el.classList.add('is-running');
      selectNode(id);
      document.querySelectorAll('.wire-path').forEach((w, wi) => w.classList.toggle('is-active', wi <= idx));
    }})
    .fromTo(el, {{ scale: 0.97 }}, {{ scale: 1.03, duration: 0.16, yoyo: true, repeat: 1, ease: 'power2.out' }})
    .call(() => el.classList.remove('is-running'));
  }});
}}

// 5. ReactBits DecryptedText for Team Names
function scrambleText(el) {{
  if (prefersReduced) return;
  const target = el.dataset.text || el.textContent;
  const glyphs = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  let iter = 0;
  clearInterval(el._timer);
  el._timer = setInterval(() => {{
    el.textContent = target.split('').map((ch, idx) => {{
      if (ch === ' ') return ' ';
      return idx < iter ? target[idx] : glyphs[Math.floor(Math.random() * glyphs.length)];
    }}).join('');
    if (iter >= target.length) clearInterval(el._timer);
    iter += 0.6;
  }}, 22);
}}

// 6. Live FastAPI Inference Simulator & 24h Curve
function readState() {{
  return {{
    season: +document.getElementById('season').value,
    yr: 1,
    mnth: +document.getElementById('mnth').value,
    hr: +document.getElementById('hr').value,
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
  gsap.to(obj, {{
    val: toVal, duration: 0.38, ease: 'power2.out',
    onUpdate: () => {{ el.textContent = obj.val.toFixed(1); }}
  }});
}}

function renderSvg(curve, activeHr, animateDraw) {{
  const svg = document.getElementById('day-svg');
  const W = 370, H = 140, padL = 32, padR = 10, padT = 10, padB = 20;
  const maxY = Math.max(100, ...curve.p90) * 1.08;
  const xOf = h => padL + (h / 23) * (W - padL - padR);
  const yOf = v => padT + (1 - v / maxY) * (H - padT - padB);

  let grid = '';
  for (let i = 0; i <= 3; i++) {{
    const val = Math.round((maxY / 3) * i);
    const y = yOf(val);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-width="1" />`;
    grid += `<text x="${{padL - 4}}" y="${{y + 3}}" text-anchor="end" font-size="8.5" fill="#64748b" font-family="JetBrains Mono">${{val}}</text>`;
  }}
  for (let h = 0; h < 24; h += 6) {{
    grid += `<text x="${{xOf(h)}}" y="${{H - 5}}" text-anchor="middle" font-size="8.5" fill="#64748b" font-family="JetBrains Mono">${{String(h).padStart(2,'0')}}</text>`;
  }}

  const upper = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p90[i]).toFixed(1)}}`);
  const lower = curve.hours.slice().reverse().map((h, idx) => {{
    const i = 23 - idx;
    return `${{xOf(h).toFixed(1)}},${{yOf(curve.p10[i]).toFixed(1)}}`;
  }});
  const band = `<polygon points="${{upper.concat(lower).join(' ')}}" fill="rgba(2, 132, 199, 0.16)" />`;
  const linePts = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.total[i]).toFixed(1)}}`).join(' ');
  const line = `<polyline id="curve-line" fill="none" stroke="#0f4c81" stroke-width="2.2" points="${{linePts}}" />`;
  const ax = xOf(activeHr), ay = yOf(curve.total[activeHr]);
  const marker = `<line x1="${{ax}}" y1="${{padT}}" x2="${{ax}}" y2="${{H - padB}}" stroke="#d97706" stroke-dasharray="2.5,2.5" /><circle cx="${{ax}}" cy="${{ay}}" r="4" fill="#d97706" stroke="#fff" stroke-width="1.5" />`;

  svg.innerHTML = grid + band + line + marker;
  if (animateDraw && !prefersReduced && window.gsap) {{
    const poly = document.getElementById('curve-line');
    if (poly && poly.getTotalLength) {{
      const len = poly.getTotalLength();
      gsap.fromTo(poly, {{ strokeDasharray: len, strokeDashoffset: len }}, {{ strokeDashoffset: 0, duration: 0.65, ease: 'power2.out' }});
    }}
  }}
}}

async function onInputChange(refreshCurve) {{
  const s = readState();
  syncReadouts(s);

  const pRes = await fetch('/api/predict', {{
    method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s)
  }});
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
    const cRes = await fetch('/api/day_curve', {{
      method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s)
    }});
    cachedCurve = await cRes.json();
    shouldDraw = true;
  }}
  renderSvg(cachedCurve, s.hr, shouldDraw);
}}

function applyPreset(hr, season, mnth, wd, hol, ws, temp, hum, wind) {{
  document.getElementById('hr').value = hr;
  document.getElementById('season').value = season;
  document.getElementById('mnth').value = mnth;
  document.getElementById('workingday').value = wd;
  document.getElementById('holiday').value = hol;
  document.getElementById('weathersit').value = ws;
  document.getElementById('temp_c').value = temp;
  document.getElementById('hum_pct').value = hum;
  document.getElementById('wind_kmh').value = wind;
  onInputChange(true);
}}

window.addEventListener('DOMContentLoaded', () => {{
  const firstPill = document.querySelector('.pill-btn.is-active');
  movePill(firstPill, true);
  selectNode('n-data');
  switchInspector('sim');
  drawWires();
  onInputChange(true);

  if (!prefersReduced && window.gsap) {{
    gsap.from('.dag-node', {{ y: 12, opacity: 0, duration: 0.45, stagger: 0.05, ease: 'power2.out', clearProps: 'transform' }});
  }}
}});
window.addEventListener('resize', () => {{
  const activePill = document.querySelector('.pill-btn.is-active');
  if (activePill) movePill(activePill, true);
  drawWires();
}});
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
