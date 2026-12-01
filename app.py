"""
Interactive Presentation-Grade Viva Web Dashboard (FastAPI + Uvicorn).

Features:
  - Full-width responsive layout (min(94vw, 1560px)) — no cramped center column
  - Warm Espresso / Terracotta-Copper / Champagne-Gold / Sage aesthetic palette
  - Vanta.js WebGL 3D NET hero + Lenis smooth scroll + GSAP ScrollTrigger & SVG draw
  - ReactBits-inspired DecryptedText (scramble reveal), ShinyText, 3D Tilt SpotlightCards,
    and Magnetic buttons for all 4 team members
  - Live Simulator (Hour, Month, Season, Working Day, Holiday, Weather, Temp, Humidity, Wind)
  - Full Model Comparison, Strategy Progression, Efficiency Pareto, Ablation, Permutation
    Importance bars, CQR Uncertainty Calibration, and 15-Figure Diagnostic Gallery

Run with:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import json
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

app = FastAPI(title="SmartRide — Bike Rental Demand Predictor")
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

    eff_rows = _read_table_rows("efficiency_benchmark.csv")
    eff_rows_html = "".join(
        f"<tr><td>{r['Model']}</td><td class='num'>{r['Test MAE']:.2f}</td>"
        f"<td class='num'>{r['Test R2']:.4f}</td>"
        f"<td class='num'>{r['Train Time (s)']:.2f}&nbsp;s</td>"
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
        f"<div class='imp-track'><div class='imp-fill' data-w='{min(100.0, float(r['MAE Increase Mean']) / max_imp * 100):.1f}%'></div></div>"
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
<html lang="en" style="color-scheme: dark;">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#0d0b0a" />
  <title>SmartRide — Urban Bike Demand Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #0d0b0a;
      --surface: rgba(24, 20, 18, 0.88);
      --surface-solid: #181412;
      --line: rgba(235, 222, 205, 0.11);
      --ink: #faf5ef;
      --ink-muted: #b5a99c;
      --copper: #e07a5f;
      --gold: #d4a373;
      --sage: #81b29a;
      --copper-glow: rgba(224, 122, 95, 0.16);
      --sage-glow: rgba(129, 178, 154, 0.14);
      --radius: 12px;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html.lenis, html.lenis body {{ height: auto; }}
    .lenis.lenis-smooth {{ scroll-behavior: auto !important; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
      line-height: 1.5;
      overflow-x: hidden;
      -webkit-font-smoothing: antialiased;
    }}
    .skip-link {{
      position: absolute; left: -9999px; top: 8px;
      background: var(--gold); color: #120d0a; padding: 8px 14px; border-radius: 6px;
      font-size: 13px; font-weight: 600; text-decoration: none; z-index: 200;
    }}
    .skip-link:focus {{ left: 16px; }}
    :focus-visible {{ outline: 2px solid var(--gold); outline-offset: 2px; }}

    .container {{
      width: min(94vw, 1560px);
      margin: 0 auto;
    }}

    /* TOP NAV BAR */
    .topbar {{
      position: sticky; top: 0; z-index: 50;
      background: rgba(13, 11, 10, 0.78);
      backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--line);
    }}
    .topbar-inner {{
      width: min(94vw, 1560px); margin: 0 auto;
      display: flex; justify-content: space-between; align-items: center;
      padding: 12px 0; gap: 16px;
    }}
    .brand {{
      font-family: 'Instrument Serif', serif; font-size: 22px; letter-spacing: 0.01em;
      color: var(--ink); text-decoration: none; display: flex; align-items: center; gap: 10px;
    }}
    .nav-right {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
    .pill-nav {{
      position: relative; display: inline-flex; align-items: center; gap: 2px;
      padding: 4px; border-radius: 999px;
      background: rgba(24, 20, 18, 0.92); border: 1px solid var(--line);
    }}
    .pill-bg {{
      position: absolute; top: 4px; left: 4px; height: calc(100% - 8px); width: 0;
      border-radius: 999px;
      background: linear-gradient(135deg, var(--copper), var(--gold));
      pointer-events: none; z-index: 0;
      box-shadow: 0 2px 12px rgba(224, 122, 95, 0.28);
    }}
    .pill-link {{
      position: relative; z-index: 1;
      color: var(--ink-muted); text-decoration: none; font-size: 12.5px; font-weight: 600;
      padding: 6px 14px; border-radius: 999px; white-space: nowrap;
      transition: color 180ms ease;
    }}
    .pill-link:hover, .pill-link.is-active {{ color: #120b09; }}

    /* HERO WITH VANTA.JS WARM COPPER NET */
    .hero {{
      position: relative;
      min-height: 82vh;
      display: flex;
      align-items: center;
      padding: 56px 0 48px;
      border-bottom: 1px solid var(--line);
      overflow: hidden;
    }}
    #vanta-bg {{ position: absolute; inset: 0; z-index: 0; pointer-events: none; }}
    .hero-scrim {{
      position: absolute; inset: 0; z-index: 1; pointer-events: none;
      background: radial-gradient(circle at 22% 42%, rgba(13,11,10,0.38), rgba(13,11,10,0.92) 78%);
    }}
    .hero-grid {{
      position: relative; z-index: 2;
      display: grid; grid-template-columns: 1.25fr 0.75fr; gap: 32px; align-items: center;
    }}
    @media (max-width: 1020px) {{ .hero-grid {{ grid-template-columns: 1fr; }} }}

    .eyebrow {{
      display: inline-flex; align-items: center; gap: 8px;
      font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
      letter-spacing: 0.09em; text-transform: uppercase; color: var(--gold);
      padding: 6px 13px; border-radius: 999px;
      background: rgba(212, 163, 115, 0.10); border: 1px solid rgba(212, 163, 115, 0.30);
      margin-bottom: 18px;
    }}
    .pulse-dot {{
      width: 7px; height: 7px; border-radius: 50%; background: var(--copper);
      box-shadow: 0 0 10px var(--copper); animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; transform: scale(1); }}
      50% {{ opacity: 0.45; transform: scale(1.35); }}
    }}
    h1 {{
      font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
      font-size: clamp(46px, 5.8vw, 84px); line-height: 0.96;
      letter-spacing: -0.02em; margin: 0 0 18px; text-wrap: balance;
    }}
    .split-word {{ display: inline-block; overflow: hidden; vertical-align: bottom; }}
    .split-inner {{ display: inline-block; }}
    .shiny-text {{
      background: linear-gradient(110deg, var(--ink) 35%, var(--gold) 50%, var(--ink) 65%);
      background-size: 220% 100%;
      -webkit-background-clip: text; background-clip: text; color: transparent;
      animation: shine 5s linear infinite;
    }}
    @keyframes shine {{ 0% {{ background-position: 100% 0; }} 100% {{ background-position: -120% 0; }} }}

    .hero-sub {{
      font-size: clamp(15px, 1.3vw, 18px); color: var(--ink-muted);
      max-width: 60ch; margin: 0 0 26px;
    }}
    .hero-metrics {{
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px;
    }}
    .hero-stat {{
      background: rgba(24, 20, 18, 0.78); backdrop-filter: blur(12px);
      border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px;
    }}
    .hero-stat-val {{
      font-family: 'JetBrains Mono', monospace; font-size: 26px; font-weight: 600;
      color: var(--gold); font-variant-numeric: tabular-nums;
    }}
    .hero-stat-lbl {{ font-size: 12px; color: var(--ink-muted); margin-top: 3px; }}
    .btn-primary {{
      display: inline-flex; align-items: center; gap: 8px;
      background: var(--copper); color: #120b09; font-weight: 700; font-size: 14px;
      padding: 12px 22px; border-radius: 999px; border: none; text-decoration: none;
      cursor: pointer; touch-action: manipulation;
      transition: transform 160ms ease, background-color 160ms ease;
    }}
    .btn-primary:hover {{ background: #eb8c73; transform: translateY(-1px); }}

    /* SECTIONS */
    .section {{ padding: 48px 0; border-bottom: 1px solid var(--line); }}
    .section:last-of-type {{ border-bottom: none; }}
    .sec-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      gap: 16px; margin-bottom: 22px;
    }}
    h2.sec-title {{
      font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
      font-size: clamp(28px, 3.2vw, 40px); margin: 0; line-height: 1.08;
    }}
    .presets {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .preset-btn {{
      appearance: none; border: 1px solid var(--line); background: var(--surface-solid);
      color: var(--ink); padding: 8px 14px; border-radius: 999px; font-size: 12.5px;
      font-weight: 500; cursor: pointer; touch-action: manipulation;
      transition: transform 150ms cubic-bezier(.2,.8,.2,1), border-color 150ms ease, background-color 150ms ease;
    }}
    .preset-btn:hover {{ border-color: var(--copper); background: var(--copper-glow); }}

    /* REACTBITS SPOTLIGHT + 3D TILT CARD */
    .spotlight-card {{
      position: relative;
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 22px;
      overflow: hidden;
      --mx: 50%; --my: 50%;
      transition: border-color 200ms ease;
    }}
    .spotlight-card::before {{
      content: ""; position: absolute; inset: 0;
      background: radial-gradient(400px circle at var(--mx) var(--my), rgba(212, 163, 115, 0.14), transparent 65%);
      opacity: 0; transition: opacity 220ms ease; pointer-events: none;
    }}
    .spotlight-card:hover {{ border-color: rgba(212, 163, 115, 0.36); }}
    .spotlight-card:hover::before {{ opacity: 1; }}
    .spotlight-card > * {{ position: relative; z-index: 1; }}

    .panel-title {{
      font-size: 11.5px; font-family: 'JetBrains Mono', monospace; text-transform: uppercase;
      letter-spacing: 0.08em; color: var(--gold); margin: 0 0 14px;
    }}

    /* SIMULATOR WORKSPACE */
    .workspace {{ display: grid; grid-template-columns: 380px 1fr; gap: 20px; align-items: start; }}
    @media (max-width: 980px) {{ .workspace {{ grid-template-columns: 1fr; }} }}

    .two-col-fields {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .field {{ margin-bottom: 13px; }}
    .field:last-child {{ margin-bottom: 0; }}
    .field-head {{
      display: flex; justify-content: space-between; align-items: baseline;
      font-size: 12.5px; font-weight: 500; margin-bottom: 4px;
    }}
    .val-readout {{
      font-family: 'JetBrains Mono', monospace; font-size: 12px;
      font-variant-numeric: tabular-nums; color: var(--gold);
    }}
    input[type="range"] {{ width: 100%; accent-color: var(--copper); cursor: pointer; touch-action: manipulation; }}
    select {{
      width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--line);
      background: #100d0b; color: var(--ink); font-size: 13px; font-family: inherit; cursor: pointer;
    }}

    .kpi-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }}
    @media (max-width: 640px) {{ .kpi-grid {{ grid-template-columns: 1fr; }} }}
    .kpi-card {{
      background: rgba(13, 11, 10, 0.72); border: 1px solid var(--line);
      border-radius: 8px; padding: 14px 16px; min-width: 0;
    }}
    .kpi-label {{ font-size: 12px; color: var(--ink-muted); margin-bottom: 4px; }}
    .kpi-num {{
      font-size: 30px; font-weight: 700; letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums; line-height: 1.15; color: var(--ink);
    }}
    .kpi-sub {{ font-size: 12px; color: var(--ink-muted); margin-top: 4px; font-variant-numeric: tabular-nums; }}

    .advisory {{
      display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
      padding: 12px 14px; border-radius: 8px; border: 1px solid rgba(129, 178, 154, 0.35);
      background: var(--sage-glow); font-size: 13.5px; margin-bottom: 16px;
    }}
    .advisory.surge {{ background: var(--copper-glow); border-color: rgba(224, 122, 95, 0.45); }}

    .chart-box {{
      border: 1px solid var(--line); border-radius: 8px; padding: 14px 14px 10px;
      background: rgba(13, 11, 10, 0.65);
    }}
    .chart-head {{
      display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 8px;
    }}
    .chart-title {{ font-size: 13.5px; font-weight: 600; }}
    .legend {{ display: flex; gap: 14px; font-size: 11.5px; color: var(--ink-muted); }}
    .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }}
    svg {{ width: 100%; height: auto; display: block; }}

    /* ANALYTICS & TABLES GRID */
    .analytics-grid {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 20px; margin-top: 20px; }}
    .tables-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }}
    @media (max-width: 980px) {{ .analytics-grid, .tables-grid {{ grid-template-columns: 1fr; }} }}

    table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); font-weight: 600; }}
    th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    tbody tr:last-child td {{ border-bottom: none; }}

    /* FEATURE IMPORTANCE BARS */
    .imp-row {{ display: grid; grid-template-columns: 112px 1fr 56px; align-items: center; gap: 10px; margin-bottom: 10px; }}
    .imp-row:last-child {{ margin-bottom: 0; }}
    .imp-name {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--ink); }}
    .imp-track {{ height: 8px; border-radius: 999px; background: rgba(255,255,255,0.07); overflow: hidden; }}
    .imp-fill {{ height: 100%; width: 0; border-radius: 999px; background: linear-gradient(90deg, var(--copper), var(--gold)); }}
    .imp-val {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; text-align: right; color: var(--gold); }}

    /* DIAGNOSTIC GALLERY */
    .gallery-controls {{ display: flex; gap: 12px; align-items: center; margin-bottom: 14px; flex-wrap: wrap; }}
    .gallery-img {{
      width: 100%; max-height: 460px; object-fit: contain; border-radius: 8px;
      background: #ffffff; padding: 8px; border: 1px solid var(--line);
    }}

    /* TEAM SECTION WITH REACTBITS DECRYPTEDTEXT + 3D TILT CARDS */
    .team-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 18px; }}
    @media (max-width: 1100px) {{ .team-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 600px) {{ .team-grid {{ grid-template-columns: 1fr; }} }}
    .team-card {{
      transform-style: preserve-3d;
      transition: transform 200ms ease, border-color 200ms ease;
      cursor: default;
    }}
    .member-badge {{
      display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 11px;
      color: var(--copper); background: var(--copper-glow); border: 1px solid rgba(224,122,95,0.3);
      padding: 3px 9px; border-radius: 999px; margin-bottom: 12px;
    }}
    .member-name {{
      font-family: 'Instrument Serif', serif; font-size: 27px; line-height: 1.12;
      margin: 0 0 6px; color: var(--ink); min-height: 32px;
    }}
    .member-role {{ font-size: 13px; font-weight: 600; color: var(--gold); margin-bottom: 10px; }}
    .member-detail {{ font-size: 12.5px; color: var(--ink-muted); margin: 0 0 12px; }}
    .member-tags {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .m-tag {{
      font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--ink-muted);
      background: rgba(255,255,255,0.05); border: 1px solid var(--line);
      padding: 3px 8px; border-radius: 6px;
    }}

    footer {{
      width: min(94vw, 1560px); margin: 0 auto; padding: 28px 0 42px;
      border-top: 1px solid var(--line); display: flex; justify-content: space-between;
      flex-wrap: wrap; gap: 12px; font-size: 12.5px; color: var(--ink-muted);
    }}

    @media (prefers-reduced-motion: reduce) {{
      .pulse-dot, .shiny-text {{ animation: none; }}
      .preset-btn, .btn-primary, .team-card {{ transition: none; }}
      #bike-stage, .click-ripple, .bike-trail-dot {{ display: none !important; }}
    }}

    /* INTERACTIVE CLICK-TO-RIDE BICYCLE */
    #bike-stage {{
      position: fixed; inset: 0; pointer-events: none; z-index: 90; overflow: hidden;
    }}
    #roam-bike {{
      position: fixed; left: 0; top: 0; width: 64px; height: 40px;
      pointer-events: auto; cursor: pointer;
      filter: drop-shadow(0 6px 14px rgba(224, 122, 95, 0.32));
      will-change: transform;
    }}
    #roam-bike-inner {{
      width: 100%; height: 100%; transform-origin: center bottom;
    }}
    .bike-wheel {{ transform-box: fill-box; transform-origin: center; }}
    .bike-trail-dot {{
      position: fixed; width: 5px; height: 5px; border-radius: 50%;
      background: var(--gold); pointer-events: none; opacity: 0.7;
    }}
    .click-ripple {{
      position: fixed; width: 14px; height: 14px; border-radius: 50%;
      border: 1.5px solid var(--copper); pointer-events: none;
      transform: translate(-50%, -50%);
    }}
    .bike-bubble {{
      position: fixed; pointer-events: none; z-index: 95;
      background: rgba(24, 20, 18, 0.94); border: 1px solid var(--gold);
      color: var(--ink); font-family: 'JetBrains Mono', monospace; font-size: 11px;
      padding: 4px 10px; border-radius: 999px; white-space: nowrap;
    }}
    .nav-toggle {{
      appearance: none; border: 1px solid var(--line); background: var(--surface-solid);
      color: var(--ink-muted); font-size: 12px; padding: 5px 11px; border-radius: 999px;
      cursor: pointer; touch-action: manipulation;
      transition: color 150ms ease, border-color 150ms ease;
    }}
    .nav-toggle:hover {{ color: var(--gold); border-color: var(--gold); }}
  </style>
</head>
<body>
  <a class="skip-link" href="#simulator">Skip to simulator</a>

  <nav class="topbar" aria-label="Primary navigation">
    <div class="topbar-inner">
      <a href="#" class="brand"><span class="pulse-dot"></span>SmartRide</a>
      <div class="nav-right">
        <div class="pill-nav" id="pill-nav">
          <div class="pill-bg" id="pill-bg" aria-hidden="true"></div>
          <a href="#simulator" class="pill-link is-active" data-sec="#simulator" onclick="scrollToId(event, '#simulator')">Live Simulator</a>
          <a href="#benchmarks" class="pill-link" data-sec="#benchmarks" onclick="scrollToId(event, '#benchmarks')">Benchmarks &amp; XAI</a>
          <a href="#diagnostics" class="pill-link" data-sec="#diagnostics" onclick="scrollToId(event, '#diagnostics')">Diagnostic Figures</a>
          <a href="#team" class="pill-link" data-sec="#team" onclick="scrollToId(event, '#team')">Team</a>
        </div>
        <button type="button" id="bike-toggle" class="nav-toggle" onclick="toggleBike()">Bike: On</button>
      </div>
    </div>
  </nav>

  <section class="hero">
    <div id="vanta-bg" aria-hidden="true"></div>
    <div class="hero-scrim" aria-hidden="true"></div>
    <div class="container hero-grid">
      <div>
        <div class="eyebrow" translate="no"><span class="pulse-dot"></span>CSE 2793 · MLW 1 · Project 6 · Capital Bikeshare</div>
        <h1 id="hero-h1" class="shiny-text">SmartRide Demand Intelligence</h1>
        <p class="hero-sub">
          Dual-component <span translate="no">XGBoost</span> (<span translate="no">casual + registered</span>),
          causal short-term operational lags, and Conformalized Quantile Regression (<span translate="no">CQR</span>) intervals trained on 17,379 chronological hourly records.
        </p>
        <a href="#simulator" class="btn-primary magnetic" onclick="scrollToId(event, '#simulator')">Explore Live Simulator ↓</a>
      </div>

      <div class="hero-metrics">
        <div class="hero-stat spotlight-card">
          <div class="hero-stat-val" data-count="0.9474" data-decimals="4">0.9474</div>
          <div class="hero-stat-lbl">Regime B Test R² (Causal Lags)</div>
        </div>
        <div class="hero-stat spotlight-card">
          <div class="hero-stat-val" data-count="31.10" data-decimals="2">31.10</div>
          <div class="hero-stat-lbl">Regime B Test MAE (bikes/hr)</div>
        </div>
        <div class="hero-stat spotlight-card">
          <div class="hero-stat-val" data-count="40.08" data-decimals="2">40.08</div>
          <div class="hero-stat-lbl">Best Regime A MAE (HistGB)</div>
        </div>
        <div class="hero-stat spotlight-card">
          <div class="hero-stat-val" data-count="71.49" data-decimals="2" data-suffix="%">71.49%</div>
          <div class="hero-stat-lbl">CQR Calibrated Interval Coverage</div>
        </div>
      </div>
    </div>
  </section>

  <main class="container">
    <!-- SECTION 1: LIVE SIMULATOR -->
    <section id="simulator" class="section">
      <div class="sec-head">
        <div>
          <div class="panel-title" style="margin-bottom:6px;">Interactive Inference Engine</div>
          <h2 class="sec-title">Simulate Any Hour, Month &amp; Weather Regime</h2>
        </div>
        <div class="presets" aria-label="Scenario presets">
          <button type="button" class="preset-btn magnetic" onclick="applyPreset(8, 3, 9, 1, 0, 1, 24, 55, 10)">8:00 Weekday Rush</button>
          <button type="button" class="preset-btn magnetic" onclick="applyPreset(14, 3, 8, 0, 0, 1, 28, 48, 12)">14:00 Weekend Leisure</button>
          <button type="button" class="preset-btn magnetic" onclick="applyPreset(17, 4, 10, 1, 0, 3, 14, 86, 22)">17:00 Rainy Commute</button>
          <button type="button" class="preset-btn magnetic" onclick="applyPreset(2, 1, 1, 1, 0, 2, 6, 78, 14)">02:00 Winter Night</button>
        </div>
      </div>

      <div class="workspace">
        <section class="spotlight-card reveal" aria-label="Scenario Controls">
          <h3 class="panel-title">Input Conditions</h3>

          <div class="field">
            <div class="field-head">
              <label for="hr">Hour of Day</label>
              <span class="val-readout" id="hr_v">08:00</span>
            </div>
            <input type="range" id="hr" name="hr" min="0" max="23" value="8" oninput="onInputChange(false)" onchange="onInputChange(true)" />
          </div>

          <div class="two-col-fields">
            <div class="field">
              <div class="field-head"><label for="season">Season</label></div>
              <select id="season" name="season" onchange="onInputChange(true)">
                <option value="1">Winter</option>
                <option value="2">Spring</option>
                <option value="3" selected>Summer</option>
                <option value="4">Fall</option>
              </select>
            </div>
            <div class="field">
              <div class="field-head"><label for="mnth">Month</label></div>
              <select id="mnth" name="mnth" onchange="onInputChange(true)">
                <option value="1">Jan</option><option value="2">Feb</option><option value="3">Mar</option>
                <option value="4">Apr</option><option value="5">May</option><option value="6">Jun</option>
                <option value="7">Jul</option><option value="8">Aug</option><option value="9" selected>Sep</option>
                <option value="10">Oct</option><option value="11">Nov</option><option value="12">Dec</option>
              </select>
            </div>
          </div>

          <div class="two-col-fields">
            <div class="field">
              <div class="field-head"><label for="workingday">Day Type</label></div>
              <select id="workingday" name="workingday" onchange="onInputChange(true)">
                <option value="1" selected>Working Day</option>
                <option value="0">Weekend</option>
              </select>
            </div>
            <div class="field">
              <div class="field-head"><label for="holiday">Public Holiday</label></div>
              <select id="holiday" name="holiday" onchange="onInputChange(true)">
                <option value="0" selected>No</option>
                <option value="1">Yes (Holiday)</option>
              </select>
            </div>
          </div>

          <div class="field">
            <div class="field-head"><label for="weathersit">Weather Situation</label></div>
            <select id="weathersit" name="weathersit" onchange="onInputChange(true)">
              <option value="1" selected>1 — Clear / Few Clouds</option>
              <option value="2">2 — Mist / Cloudy</option>
              <option value="3">3 — Light Rain / Snow</option>
              <option value="4">4 — Heavy Rain / Fog</option>
            </select>
          </div>

          <div class="field">
            <div class="field-head">
              <label for="temp_c">Ambient Temperature</label>
              <span class="val-readout" id="temp_v">25°C</span>
            </div>
            <input type="range" id="temp_c" name="temp_c" min="0" max="40" value="25" oninput="onInputChange(false)" onchange="onInputChange(true)" />
          </div>

          <div class="field">
            <div class="field-head">
              <label for="hum_pct">Relative Humidity</label>
              <span class="val-readout" id="hum_v">55%</span>
            </div>
            <input type="range" id="hum_pct" name="hum_pct" min="10" max="100" value="55" oninput="onInputChange(false)" onchange="onInputChange(true)" />
          </div>

          <div class="field">
            <div class="field-head">
              <label for="wind_kmh">Wind Speed</label>
              <span class="val-readout" id="wind_v">12 km/h</span>
            </div>
            <input type="range" id="wind_kmh" name="wind_kmh" min="0" max="50" value="12" oninput="onInputChange(false)" onchange="onInputChange(true)" />
          </div>
        </section>

        <section class="spotlight-card reveal" aria-label="Forecast Output" aria-live="polite">
          <h3 class="panel-title">Predicted Demand &amp; 24-Hour CQR Envelope</h3>

          <div class="kpi-grid">
            <div class="kpi-card">
              <div class="kpi-label">Total Hourly Demand</div>
              <div class="kpi-num" id="total">—</div>
              <div class="kpi-sub" id="interval">80% CQR Interval: —</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Registered Commuters</div>
              <div class="kpi-num" id="registered" style="color:var(--sage);">—</div>
              <div class="kpi-sub" id="reg_share">—</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Casual Riders</div>
              <div class="kpi-num" id="casual" style="color:var(--copper);">—</div>
              <div class="kpi-sub" id="cas_share">—</div>
            </div>
          </div>

          <div class="advisory" id="advisory-box">
            <span id="advisory">Loading forecast…</span>
            <span class="val-readout" id="active-hour-tag">Hour 08:00</span>
          </div>

          <div class="chart-box">
            <div class="chart-head">
              <span class="chart-title">24-Hour Conditional Demand Profile</span>
              <div class="legend">
                <span><span class="dot" style="background:var(--gold);"></span>Predicted <span translate="no">cnt</span></span>
                <span><span class="dot" style="background:rgba(212,163,115,0.35);"></span>80% CQR Band</span>
                <span><span class="dot" style="background:var(--copper);"></span>Selected Hour</span>
              </div>
            </div>
            <svg id="day-svg" viewBox="0 0 760 235" role="img" aria-label="24-hour predicted bike rental demand curve"></svg>
          </div>
        </section>
      </div>
    </section>

    <!-- SECTION 2: BENCHMARKS, ABLATION, EXPLAINABILITY -->
    <section id="benchmarks" class="section">
      <div class="sec-head">
        <div>
          <div class="panel-title" style="margin-bottom:6px;">Empirical Evidence &amp; Model Interpretability</div>
          <h2 class="sec-title">Benchmarks, Feature Attribution &amp; Calibration</h2>
        </div>
      </div>

      <div class="analytics-grid">
        <section class="spotlight-card reveal">
          <h3 class="panel-title">Strategy &amp; Regime Progression (Held-Out Chronological Test)</h3>
          <table>
            <thead>
              <tr><th>Strategy</th><th class="num">MAE</th><th class="num">MSE</th><th class="num">RMSE</th><th class="num">R²</th></tr>
            </thead>
            <tbody>{comp_rows_html}</tbody>
          </table>
        </section>

        <section class="spotlight-card reveal">
          <h3 class="panel-title">Permutation Feature Importance (Held-Out MAE Increase)</h3>
          {perm_html}
        </section>
      </div>

      <div class="tables-grid">
        <section class="spotlight-card reveal">
          <h3 class="panel-title">Accuracy vs. Compute &amp; Memory Efficiency</h3>
          <table>
            <thead>
              <tr><th>Model</th><th class="num">MAE</th><th class="num">R²</th><th class="num">Train</th><th class="num">Latency</th><th class="num">Size</th></tr>
            </thead>
            <tbody>{eff_rows_html}</tbody>
          </table>
        </section>

        <div style="display:grid; gap:20px;">
          <section class="spotlight-card reveal">
            <h3 class="panel-title">Feature Engineering &amp; SelectKBest Ablation (5-Fold CV)</h3>
            <table>
              <thead>
                <tr><th>Feature Variant</th><th class="num">CV MAE</th><th class="num">CV RMSE</th><th class="num">CV R²</th></tr>
              </thead>
              <tbody>{ablation_html}</tbody>
            </table>
          </section>

          <section class="spotlight-card reveal">
            <h3 class="panel-title">Uncertainty Calibration (Raw Quantile vs. Conformal CQR)</h3>
            <table>
              <thead>
                <tr><th>Method</th><th class="num">Coverage</th><th class="num">Width</th><th class="num">P50 R²</th></tr>
              </thead>
              <tbody>{uq_html}</tbody>
            </table>
          </section>
        </div>
      </div>
    </section>

    <!-- SECTION 3: DIAGNOSTIC FIGURES VIEWER -->
    <section id="diagnostics" class="section">
      <div class="sec-head">
        <div>
          <div class="panel-title" style="margin-bottom:6px;">Generated Visual Artifacts (15 Figures)</div>
          <h2 class="sec-title">Interactive Diagnostic Figure Explorer</h2>
        </div>
        <div class="gallery-controls">
          <label for="fig-select" style="font-size:13px; color:var(--ink-muted);">Select Figure:</label>
          <select id="fig-select" onchange="document.getElementById('fig-preview').src = this.value;" style="width:auto; min-width:300px;">
            {fig_options_html}
          </select>
        </div>
      </div>
      <div class="spotlight-card reveal">
        <img id="fig-preview" class="gallery-img" src="{first_fig}" alt="Selected SmartRide diagnostic chart" />
      </div>
    </section>

    <!-- SECTION 4: TEAM SHOWCASE WITH REACTBITS DECRYPTEDTEXT + 3D TILT -->
    <section id="team" class="section">
      <div class="sec-head">
        <div>
          <div class="panel-title" style="margin-bottom:6px;">CSE 2793 · Machine Learning Workshop 1</div>
          <h2 class="sec-title">Project Contributors &amp; Module Ownership</h2>
        </div>
      </div>

      <div class="team-grid">
        <article class="spotlight-card team-card reveal">
          <span class="member-badge">Member 01 · 25E102B55</span>
          <h3 class="member-name decrypt-name" data-text="Swattik Bhattacharjee">Swattik Bhattacharjee</h3>
          <div class="member-role">Data Audit, EDA &amp; Problem Framing</div>
          <p class="member-detail">Chronological data audit, attribute schema with dtypes, target mode/variance stats, and 6 EDA visualizations.</p>
          <div class="member-tags"><span class="m-tag" translate="no">src/eda.py</span><span class="m-tag">Ch. 1 &amp; Ch. 4</span></div>
        </article>

        <article class="spotlight-card team-card reveal">
          <span class="member-badge">Member 02 · 25E116D30</span>
          <h3 class="member-name decrypt-name" data-text="Priti Pragya Pradhan">Priti Pragya Pradhan</h3>
          <div class="member-role">Leak-Free Features &amp; Preprocessing</div>
          <p class="member-detail">Sin/cos cyclical encodings, behavioral commute flags, weather interactions, causal lags, and fold-local scaling.</p>
          <div class="member-tags"><span class="m-tag" translate="no">src/features.py</span><span class="m-tag" translate="no">src/preprocessing.py</span><span class="m-tag">Ch. 3 &amp; Ch. 5</span></div>
        </article>

        <article class="spotlight-card team-card reveal">
          <span class="member-badge">Member 03 · 25E102B91</span>
          <h3 class="member-name decrypt-name" data-text="Pratyush Biswal">Pratyush Biswal</h3>
          <div class="member-role">Ensembles, Tuning &amp; Dual Regimes</div>
          <p class="member-detail">10-model benchmark, 5-fold TimeSeriesSplit CV, Grid/Random search, casual+registered decomposition, and Regime B.</p>
          <div class="member-tags"><span class="m-tag" translate="no">src/models.py</span><span class="m-tag" translate="no">src/tuning.py</span><span class="m-tag">Ch. 2 &amp; Ch. 6</span></div>
        </article>

        <article class="spotlight-card team-card reveal">
          <span class="member-badge">Team Lead · 25E118A71</span>
          <h3 class="member-name decrypt-name" data-text="Soumyajyoti Ranbir">Soumyajyoti Ranbir</h3>
          <h3 class="member-role" style="margin-top:0;">Evaluation, CQR, Tests &amp; Live App</h3>
          <p class="member-detail">MAE/MSE/RMSE/R² evaluation, efficiency Pareto, Conformalized Quantile Regression, unit tests, and FastAPI UI.</p>
          <div class="member-tags"><span class="m-tag" translate="no">src/evaluation.py</span><span class="m-tag" translate="no">app.py</span><span class="m-tag">Ch. 7 &amp; Ch. 8</span></div>
        </article>
      </div>
    </section>
  </main>

  <footer>
    <span>SmartRide · CSE 2793 Machine Learning Workshop 1 · ITER, Siksha ‘O’ Anusandhan</span>
    <span>UCI Bike Sharing Dataset (17,379 hourly records) · Reproducible Seed 42</span>
  </footer>

  <!-- Interactive Click-to-Ride Bicycle Layer -->
  <div id="bike-stage" aria-hidden="true">
    <div id="roam-bike" title="Click anywhere to ride here, or click the bike for a wheelie!">
      <div id="roam-bike-inner">
        <svg viewBox="0 0 80 50" width="64" height="40" fill="none">
          <!-- Rear & Front Wheels -->
          <g class="bike-wheel" id="wheel-rear">
            <circle cx="18" cy="34" r="11" stroke="#d4a373" stroke-width="2.4" />
            <line x1="18" y1="23" x2="18" y2="45" stroke="#d4a373" stroke-width="1" opacity="0.6" />
            <line x1="7" y1="34" x2="29" y2="34" stroke="#d4a373" stroke-width="1" opacity="0.6" />
          </g>
          <g class="bike-wheel" id="wheel-front">
            <circle cx="62" cy="34" r="11" stroke="#d4a373" stroke-width="2.4" />
            <line x1="62" y1="23" x2="62" y2="45" stroke="#d4a373" stroke-width="1" opacity="0.6" />
            <line x1="51" y1="34" x2="73" y2="34" stroke="#d4a373" stroke-width="1" opacity="0.6" />
          </g>
          <!-- Frame -->
          <path d="M18 34 L36 34 L49 18 L29 18 Z" stroke="#e07a5f" stroke-width="2.6" stroke-linejoin="round" />
          <path d="M36 34 L27 14 M23 14 L32 14" stroke="#faf5ef" stroke-width="2.2" stroke-linecap="round" />
          <path d="M62 34 L48 12 L56 12" stroke="#faf5ef" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
          <!-- Headlight glow -->
          <circle cx="57" cy="14" r="2.5" fill="#d4a373" />
        </svg>
      </div>
    </div>
  </div>

  <!-- Animation & WebGL Libraries -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r134/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/vanta@0.5.24/dist/vanta.net.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/ScrollTrigger.min.js"></script>
  <script src="https://unpkg.com/lenis@1.1.18/dist/lenis.min.js"></script>

<script>
const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let lenisInstance = null;
let cachedCurve = null;
let currentTotals = {{ total: 0, reg: 0, cas: 0 }};

// 1. Lenis smooth inertia scroll
if (!prefersReduced && window.Lenis) {{
  lenisInstance = new Lenis({{ duration: 1.15, easing: t => Math.min(1, 1.001 - Math.pow(2, -10 * t)) }});
  if (window.gsap && window.ScrollTrigger) {{
    lenisInstance.on('scroll', ScrollTrigger.update);
    gsap.ticker.add(time => lenisInstance.raf(time * 1000));
    gsap.ticker.lagSmoothing(0);
  }} else {{
    function raf(time) {{ lenisInstance.raf(time); requestAnimationFrame(raf); }}
    requestAnimationFrame(raf);
  }}
}}

function scrollToId(e, sel) {{
  e.preventDefault();
  if (lenisInstance) lenisInstance.scrollTo(sel, {{ offset: -70 }});
  else document.querySelector(sel).scrollIntoView({{ behavior: 'smooth' }});
}}

// ReactBits PillNav Sliding Indicator + ScrollSpy
(function initPillNav() {{
  const nav = document.getElementById('pill-nav');
  const bg = document.getElementById('pill-bg');
  const links = Array.from(document.querySelectorAll('.pill-link'));
  if (!nav || !bg || !links.length) return;

  let activeLink = links[0];

  function movePill(target, immediate) {{
    const navRect = nav.getBoundingClientRect();
    const r = target.getBoundingClientRect();
    const x = r.left - navRect.left - 4;
    const w = r.width;
    links.forEach(l => l.classList.toggle('is-active', l === target));
    if (immediate || prefersReduced || !window.gsap) {{
      bg.style.transform = `translateX(${{x}}px)`;
      bg.style.width = `${{w}}px`;
    }} else {{
      gsap.to(bg, {{ x, width: w, duration: 0.36, ease: 'power3.out', overwrite: 'auto' }});
    }}
  }}

  links.forEach(link => {{
    link.addEventListener('mouseenter', () => movePill(link, false));
    link.addEventListener('click', () => {{ activeLink = link; movePill(link, false); }});
  }});
  nav.addEventListener('mouseleave', () => movePill(activeLink, false));
  window.addEventListener('resize', () => movePill(activeLink, true));
  requestAnimationFrame(() => movePill(activeLink, true));

  // Sync active pill on scroll
  const secIds = ['#simulator', '#benchmarks', '#diagnostics', '#team'];
  window.addEventListener('scroll', () => {{
    const scrollPos = window.scrollY + 140;
    let current = links[0];
    secIds.forEach((id, idx) => {{
      const el = document.querySelector(id);
      if (el && el.offsetTop <= scrollPos) current = links[idx];
    }});
    if (current !== activeLink) {{
      activeLink = current;
      if (!nav.matches(':hover')) movePill(activeLink, false);
    }}
  }}, {{ passive: true }});
}})();

// 2. Vanta.js WebGL NET in Warm Copper/Gold
if (!prefersReduced && window.VANTA && window.VANTA.NET) {{
  VANTA.NET({{
    el: '#vanta-bg',
    mouseControls: true, touchControls: true, gyroControls: false,
    minHeight: 200.0, minWidth: 200.0, scale: 1.0, scaleMobile: 1.0,
    color: 0xe07a5f,
    backgroundColor: 0x0d0b0a,
    points: 11.0, maxDistance: 21.0, spacing: 17.0, showDots: true
  }});
}}

// 3. ReactBits SpotlightCards + 3D Tilt on Team Cards + Magnetic Buttons
document.querySelectorAll('.spotlight-card').forEach(card => {{
  card.addEventListener('mousemove', e => {{
    const r = card.getBoundingClientRect();
    card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
    card.style.setProperty('--my', (e.clientY - r.top) + 'px');
  }});
}});

if (!prefersReduced) {{
  document.querySelectorAll('.team-card').forEach(card => {{
    card.addEventListener('mousemove', e => {{
      const r = card.getBoundingClientRect();
      const rx = ((e.clientY - r.top) / r.height - 0.5) * -7;
      const ry = ((e.clientX - r.left) / r.width - 0.5) * 7;
      card.style.transform = `perspective(700px) rotateX(${{rx.toFixed(2)}}deg) rotateY(${{ry.toFixed(2)}}deg) translateY(-3px)`;
    }});
    card.addEventListener('mouseleave', () => {{ card.style.transform = ''; }});
  }});

  document.querySelectorAll('.magnetic').forEach(btn => {{
    btn.addEventListener('mousemove', e => {{
      const r = btn.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) * 0.16;
      const dy = (e.clientY - (r.top + r.height / 2)) * 0.2;
      btn.style.transform = `translate(${{dx.toFixed(1)}}px, ${{dy.toFixed(1)}}px)`;
    }});
    btn.addEventListener('mouseleave', () => {{ btn.style.transform = ''; }});
  }});
}}

// 4. ReactBits DecryptedText Scramble Animation for Team Names
function scrambleText(el) {{
  if (prefersReduced) return;
  const target = el.dataset.text || el.textContent;
  const glyphs = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789#@&*';
  let iter = 0;
  clearInterval(el._timer);
  el._timer = setInterval(() => {{
    el.textContent = target.split('').map((ch, idx) => {{
      if (ch === ' ') return ' ';
      if (idx < iter) return target[idx];
      return glyphs[Math.floor(Math.random() * glyphs.length)];
    }}).join('');
    if (iter >= target.length) clearInterval(el._timer);
    iter += 0.55;
  }}, 24);
}}

document.querySelectorAll('.team-card').forEach(card => {{
  const nameEl = card.querySelector('.decrypt-name');
  if (nameEl) card.addEventListener('mouseenter', () => scrambleText(nameEl));
}});

// 5. GSAP Hero SplitText, CountUp, Importance Bars & ScrollTrigger Reveals
if (!prefersReduced && window.gsap) {{
  gsap.registerPlugin(ScrollTrigger);
  const h1 = document.getElementById('hero-h1');
  const words = h1.textContent.trim().split(/\\s+/);
  h1.innerHTML = words.map(w => `<span class="split-word"><span class="split-inner">${{w}}</span></span>`).join(' ');

  gsap.from('.split-inner', {{
    yPercent: 115, opacity: 0, duration: 0.85, stagger: 0.08, ease: 'power3.out', clearProps: 'transform'
  }});
  gsap.from('.hero-sub, .hero .btn-primary', {{
    y: 16, opacity: 0, duration: 0.7, delay: 0.25, stagger: 0.1, ease: 'power2.out', clearProps: 'transform'
  }});
  gsap.from('.hero-stat', {{
    y: 20, opacity: 0, duration: 0.65, delay: 0.3, stagger: 0.07, ease: 'power2.out', clearProps: 'transform'
  }});

  document.querySelectorAll('.hero-stat-val[data-count]').forEach(el => {{
    const target = parseFloat(el.dataset.count);
    const dec = parseInt(el.dataset.decimals || '0', 10);
    const suffix = el.dataset.suffix || '';
    const obj = {{ val: 0 }};
    gsap.to(obj, {{
      val: target, duration: 1.35, delay: 0.35, ease: 'power2.out',
      onUpdate: () => {{ el.textContent = obj.val.toFixed(dec) + suffix; }}
    }});
  }});

  gsap.utils.toArray('.reveal').forEach(card => {{
    gsap.from(card, {{
      y: 24, opacity: 0, duration: 0.65, ease: 'power2.out', clearProps: 'transform',
      scrollTrigger: {{ trigger: card, start: 'top 90%', once: true }}
    }});
  }});

  ScrollTrigger.create({{
    trigger: '#benchmarks', start: 'top 80%', once: true,
    onEnter: () => {{
      document.querySelectorAll('.imp-fill[data-w]').forEach(bar => {{
        gsap.to(bar, {{ width: bar.dataset.w, duration: 0.9, ease: 'power2.out' }});
      }});
    }}
  }});

  ScrollTrigger.create({{
    trigger: '#team', start: 'top 82%', once: true,
    onEnter: () => {{
      document.querySelectorAll('.decrypt-name').forEach((el, i) => {{
        setTimeout(() => scrambleText(el), i * 130);
      }});
    }}
  }});
}} else {{
  document.querySelectorAll('.imp-fill[data-w]').forEach(bar => {{ bar.style.width = bar.dataset.w; }});
}}

// 6. Simulator & Kinetic KPI Rollup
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
  document.getElementById('hr_v').textContent = String(s.hr).padStart(2, '0') + ':00';
  document.getElementById('temp_v').textContent = s.temp_c + '°C';
  document.getElementById('hum_v').textContent = s.hum_pct + '%';
  document.getElementById('wind_v').textContent = s.wind_kmh + ' km/h';
  document.getElementById('active-hour-tag').textContent = 'Hour ' + String(s.hr).padStart(2, '0') + ':00';

  const params = new URLSearchParams({{
    hr: s.hr, season: s.season, mnth: s.mnth, wd: s.workingday, hol: s.holiday,
    ws: s.weathersit, t: s.temp_c, h: s.hum_pct, w: s.wind_kmh
  }});
  history.replaceState(null, '', '?' + params.toString());
}}

function animateKpi(elId, fromVal, toVal, suffix) {{
  const el = document.getElementById(elId);
  if (prefersReduced || !window.gsap) {{
    el.textContent = toVal.toFixed(1) + (suffix || '');
    return;
  }}
  const obj = {{ val: fromVal }};
  gsap.to(obj, {{
    val: toVal, duration: 0.42, ease: 'power2.out',
    onUpdate: () => {{ el.textContent = obj.val.toFixed(1) + (suffix || ''); }}
  }});
}}

function renderSvg(curve, activeHr, animateDraw) {{
  const svg = document.getElementById('day-svg');
  const W = 760, H = 235, padL = 44, padR = 14, padT = 16, padB = 28;
  const maxY = Math.max(100, ...curve.p90) * 1.08;
  const xOf = h => padL + (h / 23) * (W - padL - padR);
  const yOf = v => padT + (1 - v / maxY) * (H - padT - padB);

  let grid = '';
  for (let i = 0; i <= 4; i++) {{
    const val = Math.round((maxY / 4) * i);
    const y = yOf(val);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="rgba(235,222,205,0.08)" stroke-width="1" />`;
    grid += `<text x="${{padL - 6}}" y="${{y + 4}}" text-anchor="end" font-size="10" fill="#b5a99c" font-family="JetBrains Mono, monospace">${{val}}</text>`;
  }}
  for (let h = 0; h < 24; h += 3) {{
    const x = xOf(h);
    grid += `<text x="${{x}}" y="${{H - 8}}" text-anchor="middle" font-size="10" fill="#b5a99c" font-family="JetBrains Mono, monospace">${{String(h).padStart(2,'0')}}</text>`;
  }}

  const upperPts = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p90[i]).toFixed(1)}}`);
  const lowerPts = curve.hours.slice().reverse().map((h, idx) => {{
    const i = 23 - idx;
    return `${{xOf(h).toFixed(1)}},${{yOf(curve.p10[i]).toFixed(1)}}`;
  }});
  const band = `<polygon points="${{upperPts.concat(lowerPts).join(' ')}}" fill="rgba(212, 163, 115, 0.22)" />`;

  const linePts = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.total[i]).toFixed(1)}}`).join(' ');
  const line = `<polyline id="curve-line" fill="none" stroke="#d4a373" stroke-width="2.6" points="${{linePts}}" />`;

  const ax = xOf(activeHr), ay = yOf(curve.total[activeHr]);
  const marker = `
    <line x1="${{ax}}" y1="${{padT}}" x2="${{ax}}" y2="${{H - padB}}" stroke="#e07a5f" stroke-dasharray="3,3" stroke-width="1.5" />
    <circle cx="${{ax}}" cy="${{ay}}" r="5.5" fill="#e07a5f" stroke="#0d0b0a" stroke-width="2" />
  `;

  svg.innerHTML = grid + band + line + marker;

  if (animateDraw && !prefersReduced && window.gsap) {{
    const poly = document.getElementById('curve-line');
    if (poly && poly.getTotalLength) {{
      const len = poly.getTotalLength();
      gsap.fromTo(poly, {{ strokeDasharray: len, strokeDashoffset: len }}, {{ strokeDashoffset: 0, duration: 0.75, ease: 'power2.out' }});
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

  animateKpi('total', currentTotals.total, d.total, ' /hr');
  animateKpi('registered', currentTotals.reg, d.registered, '');
  animateKpi('casual', currentTotals.cas, d.casual, '');
  currentTotals = {{ total: d.total, reg: d.registered, cas: d.casual }};

  document.getElementById('interval').textContent = `80% CQR Interval: [${{d.p10}}, ${{d.p90}}]`;
  const sum = Math.max(0.1, d.total);
  document.getElementById('reg_share').textContent = Math.round((d.registered / sum) * 100) + '% of hourly volume';
  document.getElementById('cas_share').textContent = Math.round((d.casual / sum) * 100) + '% of hourly volume';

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

(function initFromUrl() {{
  const q = new URLSearchParams(window.location.search);
  if (q.has('hr')) document.getElementById('hr').value = q.get('hr');
  if (q.has('season')) document.getElementById('season').value = q.get('season');
  if (q.has('mnth')) document.getElementById('mnth').value = q.get('mnth');
  if (q.has('wd')) document.getElementById('workingday').value = q.get('wd');
  if (q.has('hol')) document.getElementById('holiday').value = q.get('hol');
  if (q.has('ws')) document.getElementById('weathersit').value = q.get('ws');
  if (q.has('t')) document.getElementById('temp_c').value = q.get('t');
  if (q.has('h')) document.getElementById('hum_pct').value = q.get('h');
  if (q.has('w')) document.getElementById('wind_kmh').value = q.get('w');
  onInputChange(true);
}})();

// 7. Interactive Click-to-Ride Bicycle Animation
let bikeEnabled = true;
const bikeEl = document.getElementById('roam-bike');
const bikeInner = document.getElementById('roam-bike-inner');
const bikeStage = document.getElementById('bike-stage');
let bikePos = {{ x: 64, y: Math.max(120, window.innerHeight - 86) }};
let wheelAngle = 0;

function toggleBike() {{
  bikeEnabled = !bikeEnabled;
  document.getElementById('bike-toggle').textContent = bikeEnabled ? 'Bike: On' : 'Bike: Off';
  bikeEl.style.display = bikeEnabled ? 'block' : 'none';
}}

function spawnTrailDot(x, y) {{
  if (!bikeStage || prefersReduced) return;
  const dot = document.createElement('div');
  dot.className = 'bike-trail-dot';
  dot.style.left = x + 'px';
  dot.style.top = y + 'px';
  bikeStage.appendChild(dot);
  if (window.gsap) {{
    gsap.to(dot, {{
      opacity: 0, scale: 0.2, duration: 0.55, ease: 'power1.out',
      onComplete: () => dot.remove()
    }});
  }} else {{
    setTimeout(() => dot.remove(), 500);
  }}
}}

function spawnRipple(x, y) {{
  if (!bikeStage || prefersReduced) return;
  const r = document.createElement('div');
  r.className = 'click-ripple';
  r.style.left = x + 'px';
  r.style.top = y + 'px';
  bikeStage.appendChild(r);
  if (window.gsap) {{
    gsap.to(r, {{
      width: 54, height: 54, opacity: 0, duration: 0.6, ease: 'power2.out',
      onComplete: () => r.remove()
    }});
  }} else {{
    setTimeout(() => r.remove(), 500);
  }}
}}

function rideBikeTo(targetX, targetY) {{
  if (!bikeEnabled || prefersReduced || !window.gsap || !bikeEl) return;
  const clampedX = Math.max(20, Math.min(window.innerWidth - 84, targetX - 32));
  const clampedY = Math.max(76, Math.min(window.innerHeight - 54, targetY - 28));
  const dx = clampedX - bikePos.x;
  const dy = clampedY - bikePos.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 10) return;

  const facing = dx >= 0 ? 1 : -1;
  const tiltDeg = Math.max(-14, Math.min(14, (dy / Math.max(120, dist)) * 18)) * facing;
  const dur = Math.max(0.45, Math.min(1.5, dist / 650));

  gsap.set(bikeInner, {{ scaleX: facing, rotation: tiltDeg }});
  let lastTrail = 0;

  gsap.to(bikePos, {{
    x: clampedX, y: clampedY, duration: dur, ease: 'power2.out', overwrite: 'auto',
    onUpdate: () => {{
      gsap.set(bikeEl, {{ x: bikePos.x, y: bikePos.y }});
      wheelAngle += 14 * facing;
      gsap.set('#wheel-rear, #wheel-front', {{ rotation: wheelAngle }});
      const now = performance.now();
      if (now - lastTrail > 45) {{
        lastTrail = now;
        spawnTrailDot(bikePos.x + (facing > 0 ? 12 : 52), bikePos.y + 34);
      }}
    }},
    onComplete: () => {{
      gsap.to(bikeInner, {{ rotation: 0, duration: 0.25, ease: 'power2.out' }});
    }}
  }});
}}

if (!prefersReduced && window.gsap && bikeEl) {{
  gsap.set(bikeEl, {{ x: bikePos.x, y: bikePos.y }});

  // Click anywhere on page -> ripple + bike rides to click
  document.addEventListener('click', e => {{
    if (!bikeEnabled) return;
    if (e.target.closest('#roam-bike') || e.target.closest('#bike-toggle')) return;
    spawnRipple(e.clientX, e.clientY);
    rideBikeTo(e.clientX, e.clientY);
  }});

  // Click on the bike itself -> playful wheelie + dispatch badge
  bikeEl.addEventListener('click', e => {{
    e.stopPropagation();
    gsap.timeline()
      .to(bikeInner, {{ rotation: -24, y: -10, duration: 0.22, ease: 'power2.out' }})
      .to(bikeInner, {{ rotation: 0, y: 0, duration: 0.35, ease: 'bounce.out' }});

    const bubble = document.createElement('div');
    bubble.className = 'bike-bubble';
    const curTotal = document.getElementById('total').textContent || 'SmartRide';
    bubble.textContent = 'SmartRide · ' + curTotal;
    bubble.style.left = Math.min(window.innerWidth - 180, bikePos.x + 8) + 'px';
    bubble.style.top = Math.max(66, bikePos.y - 30) + 'px';
    bikeStage.appendChild(bubble);
    gsap.fromTo(bubble, {{ opacity: 0, y: 6 }}, {{ opacity: 1, y: 0, duration: 0.2 }});
    gsap.to(bubble, {{ opacity: 0, y: -12, delay: 1.1, duration: 0.35, onComplete: () => bubble.remove() }});
  }});

  // Subtle idle patrol every 6s if user hasn't clicked recently
  setInterval(() => {{
    if (!bikeEnabled || gsap.isTweening(bikePos)) return;
    const rx = 80 + Math.random() * (window.innerWidth - 200);
    const ry = Math.max(120, window.innerHeight - 110 + (Math.random() - 0.5) * 40);
    rideBikeTo(rx, ry);
  }}, 6500);
}}
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
