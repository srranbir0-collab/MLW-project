"""
Interactive Presentation-Grade Viva Web Dashboard (FastAPI + Uvicorn).

Combines:
  - Vanta.js (WebGL 3D NET topology in hero)
  - Lenis (butter-smooth inertia scrolling)
  - GSAP + ScrollTrigger (choreographed hero SplitText, kinetic KPI count-ups, SVG curve draw)
  - ReactBits-inspired SpotlightCards (cursor-tracking radial sheen) & Magnetic preset pills
  - Full keyboard/focus-visible accessibility, tabular-nums, and URL state sync

Run with:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.config import OUTPUTS_DIR, TABLES_DIR
from src.features import engineer_features

app = FastAPI(title="SmartRide — Bike Rental Demand Predictor")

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
        "workingday": req.workingday,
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


@app.get("/", response_class=HTMLResponse)
def dashboard():
    comp_rows_html = ""
    comp_path = TABLES_DIR / "decomposition_and_regime_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        for _, r in comp_df.iterrows():
            comp_rows_html += (
                f"<tr>"
                f"<td>{r['Strategy']}</td>"
                f"<td class='num'>{r['MAE']:.2f}</td>"
                f"<td class='num'>{r['MSE']:.1f}</td>"
                f"<td class='num'>{r['RMSE']:.2f}</td>"
                f"<td class='num'>{r['R2']:.4f}</td>"
                f"</tr>"
            )

    eff_rows_html = ""
    eff_path = TABLES_DIR / "efficiency_benchmark.csv"
    if eff_path.exists():
        eff_df = pd.read_csv(eff_path).head(5)
        for _, r in eff_df.iterrows():
            eff_rows_html += (
                f"<tr>"
                f"<td>{r['Model']}</td>"
                f"<td class='num'>{r['Test MAE']:.2f}</td>"
                f"<td class='num'>{r['Test R2']:.4f}</td>"
                f"<td class='num'>{r['Inference Latency (ms/1k)']:.2f}&nbsp;ms</td>"
                f"<td class='num'>{r['Model Size (KB)']:.1f}&nbsp;KB</td>"
                f"</tr>"
            )

    return f"""<!DOCTYPE html>
<html lang="en" style="color-scheme: dark;">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#070b0e" />
  <title>SmartRide — Urban Bike Demand Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #070b0e;
      --surface: rgba(16, 22, 27, 0.86);
      --surface-solid: #10161b;
      --line: rgba(255, 255, 255, 0.10);
      --ink: #f3f6f8;
      --ink-muted: #94a3b8;
      --accent: #14b8a6;
      --accent-glow: rgba(20, 184, 166, 0.22);
      --amber: #f59e0b;
      --amber-glow: rgba(245, 158, 11, 0.16);
      --radius: 12px;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html.lenis, html.lenis body {{ height: auto; }}
    .lenis.lenis-smooth {{ scroll-behavior: auto !important; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      line-height: 1.5;
      overflow-x: hidden;
      -webkit-font-smoothing: antialiased;
    }}
    .skip-link {{
      position: absolute; left: -9999px; top: 8px;
      background: var(--accent); color: #041311; padding: 8px 14px; border-radius: 6px;
      font-size: 13px; font-weight: 600; text-decoration: none; z-index: 200;
    }}
    .skip-link:focus {{ left: 16px; }}
    :focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

    /* HERO WITH VANTA.JS WEBGL NET */
    .hero {{
      position: relative;
      min-height: 88vh;
      display: flex;
      align-items: center;
      padding: 64px 24px 56px;
      border-bottom: 1px solid var(--line);
      overflow: hidden;
    }}
    #vanta-bg {{
      position: absolute;
      inset: 0;
      z-index: 0;
      pointer-events: none;
    }}
    .hero-scrim {{
      position: absolute;
      inset: 0;
      background: radial-gradient(circle at 25% 40%, rgba(7,11,14,0.35), rgba(7,11,14,0.88) 78%);
      z-index: 1;
      pointer-events: none;
    }}
    .wrap {{
      position: relative;
      z-index: 2;
      max-width: 1200px;
      width: 100%;
      margin: 0 auto;
    }}
    .eyebrow {{
      display: inline-flex; align-items: center; gap: 8px;
      font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
      letter-spacing: 0.1em; text-transform: uppercase; color: var(--accent);
      padding: 6px 12px; border-radius: 999px;
      background: rgba(20, 184, 166, 0.08); border: 1px solid rgba(20, 184, 166, 0.28);
      margin-bottom: 18px;
    }}
    .pulse-dot {{
      width: 7px; height: 7px; border-radius: 50%; background: var(--accent);
      box-shadow: 0 0 10px var(--accent);
      animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; transform: scale(1); }}
      50% {{ opacity: 0.45; transform: scale(1.35); }}
    }}
    h1 {{
      font-family: 'Instrument Serif', Georgia, serif;
      font-weight: 400;
      font-size: clamp(44px, 6.4vw, 82px);
      line-height: 0.98;
      letter-spacing: -0.02em;
      margin: 0 0 18px;
      max-width: 16ch;
      text-wrap: balance;
    }}
    .split-word {{ display: inline-block; overflow: hidden; vertical-align: bottom; }}
    .split-inner {{ display: inline-block; }}
    .hero-sub {{
      font-size: clamp(15px, 1.4vw, 18px);
      color: var(--ink-muted);
      max-width: 58ch;
      margin: 0 0 28px;
    }}
    .hero-metrics {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 30px;
    }}
    @media (max-width: 820px) {{ .hero-metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .hero-stat {{
      background: rgba(16, 22, 27, 0.72);
      backdrop-filter: blur(12px);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .hero-stat-val {{
      font-family: 'JetBrains Mono', monospace;
      font-size: 24px; font-weight: 600; color: var(--ink);
      font-variant-numeric: tabular-nums;
    }}
    .hero-stat-lbl {{ font-size: 12px; color: var(--ink-muted); margin-top: 2px; }}

    .cta-row {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }}
    .btn-primary {{
      display: inline-flex; align-items: center; gap: 8px;
      background: var(--accent); color: #041311; font-weight: 600; font-size: 14px;
      padding: 12px 20px; border-radius: 999px; border: none; text-decoration: none;
      cursor: pointer; touch-action: manipulation;
      transition: transform 160ms ease, background-color 160ms ease;
    }}
    .btn-primary:hover {{ background: #2dd4bf; transform: translateY(-1px); }}

    /* MAIN SIMULATOR SECTION */
    .section {{ max-width: 1200px; margin: 0 auto; padding: 56px 24px; }}
    .sec-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      gap: 16px; margin-bottom: 24px;
    }}
    h2.sec-title {{
      font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
      font-size: clamp(28px, 3.6vw, 40px); margin: 0; line-height: 1.08;
    }}
    .presets {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .preset-btn {{
      appearance: none; border: 1px solid var(--line); background: var(--surface-solid);
      color: var(--ink); padding: 8px 14px; border-radius: 999px; font-size: 12.5px;
      font-weight: 500; cursor: pointer; touch-action: manipulation;
      transition: transform 150ms cubic-bezier(.2,.8,.2,1), border-color 150ms ease, background-color 150ms ease;
    }}
    .preset-btn:hover {{ border-color: var(--accent); background: rgba(20, 184, 166, 0.12); }}

    .workspace {{ display: grid; grid-template-columns: 360px 1fr; gap: 20px; align-items: start; }}
    @media (max-width: 940px) {{ .workspace {{ grid-template-columns: 1fr; }} }}

    /* REACTBITS-STYLE SPOTLIGHT CARD */
    .spotlight-card {{
      position: relative;
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 22px;
      overflow: hidden;
      --mx: 50%;
      --my: 50%;
    }}
    .spotlight-card::before {{
      content: "";
      position: absolute;
      inset: 0;
      background: radial-gradient(380px circle at var(--mx) var(--my), rgba(20, 184, 166, 0.14), transparent 65%);
      opacity: 0;
      transition: opacity 220ms ease;
      pointer-events: none;
    }}
    .spotlight-card:hover::before {{ opacity: 1; }}
    .spotlight-card > * {{ position: relative; z-index: 1; }}

    .panel-title {{
      font-size: 11.5px; font-family: 'JetBrains Mono', monospace; text-transform: uppercase;
      letter-spacing: 0.08em; color: var(--accent); margin: 0 0 16px;
    }}
    .field {{ margin-bottom: 15px; }}
    .field:last-child {{ margin-bottom: 0; }}
    .field-head {{
      display: flex; justify-content: space-between; align-items: baseline;
      font-size: 13px; font-weight: 500; margin-bottom: 5px;
    }}
    .val-readout {{
      font-family: 'JetBrains Mono', monospace; font-size: 12.5px;
      font-variant-numeric: tabular-nums; color: var(--accent);
    }}
    input[type="range"] {{
      width: 100%; accent-color: var(--accent); cursor: pointer; touch-action: manipulation;
    }}
    select {{
      width: 100%; padding: 9px 10px; border-radius: 8px; border: 1px solid var(--line);
      background: #0a1014; color: var(--ink); font-size: 13.5px; font-family: inherit; cursor: pointer;
    }}

    .kpi-grid {{
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px;
    }}
    @media (max-width: 600px) {{ .kpi-grid {{ grid-template-columns: 1fr; }} }}
    .kpi-card {{
      background: rgba(7, 11, 14, 0.72); border: 1px solid var(--line);
      border-radius: 8px; padding: 14px 16px; min-width: 0;
    }}
    .kpi-label {{ font-size: 12px; color: var(--ink-muted); margin-bottom: 4px; }}
    .kpi-num {{
      font-size: 30px; font-weight: 700; letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums; line-height: 1.15; color: var(--ink);
    }}
    .kpi-sub {{
      font-size: 12px; color: var(--ink-muted); margin-top: 4px;
      font-variant-numeric: tabular-nums;
    }}
    .advisory {{
      display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
      padding: 12px 14px; border-radius: 8px; border: 1px solid rgba(20, 184, 166, 0.35);
      background: var(--accent-glow); font-size: 13.5px; margin-bottom: 18px;
    }}
    .advisory.surge {{ background: var(--amber-glow); border-color: rgba(245, 158, 11, 0.45); }}

    .chart-box {{
      border: 1px solid var(--line); border-radius: 8px; padding: 14px 14px 10px;
      background: rgba(7, 11, 14, 0.65);
    }}
    .chart-head {{
      display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px;
      margin-bottom: 8px;
    }}
    .chart-title {{ font-size: 13.5px; font-weight: 600; }}
    .legend {{ display: flex; gap: 14px; font-size: 11.5px; color: var(--ink-muted); }}
    .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }}
    svg {{ width: 100%; height: auto; display: block; }}

    .tables-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 22px; }}
    @media (max-width: 940px) {{ .tables-grid {{ grid-template-columns: 1fr; }} }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); font-weight: 600; }}
    th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    tbody tr:last-child td {{ border-bottom: none; }}

    @media (prefers-reduced-motion: reduce) {{
      .pulse-dot {{ animation: none; }}
      .preset-btn, .btn-primary {{ transition: none; }}
    }}
  </style>
</head>
<body>
  <a class="skip-link" href="#simulator">Skip to simulator</a>

  <section class="hero">
    <div id="vanta-bg" aria-hidden="true"></div>
    <div class="hero-scrim" aria-hidden="true"></div>
    <div class="wrap">
      <div class="eyebrow" translate="no"><span class="pulse-dot"></span>CSE 2793 · MLW 1 · Project 6</div>
      <h1 id="hero-h1">SmartRide Demand Intelligence</h1>
      <p class="hero-sub">
        Dual-component <span translate="no">XGBoost</span> (<span translate="no">casual + registered</span>),
        causal short-term operational lags, and 80% quantile prediction intervals built on 17,379 hourly Capital Bikeshare records.
      </p>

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
          <div class="hero-stat-val" data-count="2.55" data-decimals="2" data-suffix=" ms">2.55 ms</div>
          <div class="hero-stat-lbl">XGBoost Latency / 1k rows</div>
        </div>
        <div class="hero-stat spotlight-card">
          <div class="hero-stat-val" data-count="261.5" data-decimals="1" data-suffix=" KB">261.5 KB</div>
          <div class="hero-stat-lbl">Model Size (82× smaller than RF)</div>
        </div>
      </div>

      <div class="cta-row">
        <a href="#simulator" class="btn-primary magnetic" onclick="scrollToSim(event)">Launch Live Simulator ↓</a>
      </div>
    </div>
  </section>

  <main id="simulator" class="section">
    <div class="sec-head">
      <div>
        <div class="panel-title" style="margin-bottom:6px;">Interactive Inference Engine</div>
        <h2 class="sec-title">Simulate Any Hour &amp; Weather Regime</h2>
      </div>
      <div class="presets" aria-label="Scenario presets">
        <button type="button" class="preset-btn magnetic" onclick="applyPreset(8, 3, 1, 1, 24, 55, 10)">8:00 Weekday Rush</button>
        <button type="button" class="preset-btn magnetic" onclick="applyPreset(14, 3, 0, 1, 28, 48, 12)">14:00 Weekend Leisure</button>
        <button type="button" class="preset-btn magnetic" onclick="applyPreset(17, 4, 1, 3, 14, 86, 22)">17:00 Rainy Commute</button>
        <button type="button" class="preset-btn magnetic" onclick="applyPreset(2, 1, 1, 2, 6, 78, 14)">02:00 Winter Night</button>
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
          <div class="field-head"><label for="workingday">Day Type</label></div>
          <select id="workingday" name="workingday" onchange="onInputChange(true)">
            <option value="1" selected>Working Day (Commute Profile)</option>
            <option value="0">Weekend / Holiday (Leisure Profile)</option>
          </select>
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
        <h3 class="panel-title">Predicted Demand &amp; 24-Hour Curve</h3>

        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Total Hourly Demand</div>
            <div class="kpi-num" id="total">—</div>
            <div class="kpi-sub" id="interval">80% Interval: —</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Registered Commuters</div>
            <div class="kpi-num" id="registered">—</div>
            <div class="kpi-sub" id="reg_share">—</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Casual Riders</div>
            <div class="kpi-num" id="casual">—</div>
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
              <span><span class="dot" style="background:#14b8a6;"></span>Predicted <span translate="no">cnt</span></span>
              <span><span class="dot" style="background:rgba(20,184,166,0.35);"></span>80% Interval (<span translate="no">P10–P90</span>)</span>
              <span><span class="dot" style="background:#f59e0b;"></span>Selected Hour</span>
            </div>
          </div>
          <svg id="day-svg" viewBox="0 0 700 220" role="img" aria-label="24-hour predicted bike rental demand curve"></svg>
        </div>
      </section>
    </div>

    <div class="tables-grid">
      <section class="spotlight-card reveal">
        <h3 class="panel-title">Strategy &amp; Regime Progression (Held-Out Test)</h3>
        <table>
          <thead>
            <tr><th>Strategy</th><th class="num">MAE</th><th class="num">MSE</th><th class="num">RMSE</th><th class="num">R²</th></tr>
          </thead>
          <tbody>{comp_rows_html}</tbody>
        </table>
      </section>

      <section class="spotlight-card reveal">
        <h3 class="panel-title">Top Models — Accuracy vs. Compute Efficiency</h3>
        <table>
          <thead>
            <tr><th>Model</th><th class="num">MAE</th><th class="num">R²</th><th class="num">Latency</th><th class="num">Size</th></tr>
          </thead>
          <tbody>{eff_rows_html}</tbody>
        </table>
      </section>
    </div>
  </main>

  <!-- Animation & WebGL Libraries (graceful fallback if offline) -->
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

// 1. Lenis smooth scroll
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

function scrollToSim(e) {{
  e.preventDefault();
  if (lenisInstance) lenisInstance.scrollTo('#simulator', {{ offset: -12 }});
  else document.getElementById('simulator').scrollIntoView({{ behavior: 'smooth' }});
}}

// 2. Vanta.js WebGL NET background in hero
if (!prefersReduced && window.VANTA && window.VANTA.NET) {{
  VANTA.NET({{
    el: '#vanta-bg',
    mouseControls: true,
    touchControls: true,
    gyroControls: false,
    minHeight: 200.0,
    minWidth: 200.0,
    scale: 1.0,
    scaleMobile: 1.0,
    color: 0x14b8a6,
    backgroundColor: 0x070b0e,
    points: 11.0,
    maxDistance: 21.0,
    spacing: 17.0,
    showDots: true
  }});
}}

// 3. ReactBits-inspired SpotlightCards + MagneticButtons
document.querySelectorAll('.spotlight-card').forEach(card => {{
  card.addEventListener('mousemove', e => {{
    const r = card.getBoundingClientRect();
    card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
    card.style.setProperty('--my', (e.clientY - r.top) + 'px');
  }});
}});

if (!prefersReduced) {{
  document.querySelectorAll('.magnetic').forEach(btn => {{
    btn.addEventListener('mousemove', e => {{
      const r = btn.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) * 0.18;
      const dy = (e.clientY - (r.top + r.height / 2)) * 0.22;
      btn.style.transform = `translate(${{dx.toFixed(1)}}px, ${{dy.toFixed(1)}}px)`;
    }});
    btn.addEventListener('mouseleave', () => {{ btn.style.transform = ''; }});
  }});
}}

// 4. GSAP Hero SplitText & ScrollTrigger Reveals
if (!prefersReduced && window.gsap) {{
  gsap.registerPlugin(ScrollTrigger);
  const h1 = document.getElementById('hero-h1');
  const words = h1.textContent.trim().split(/\\s+/);
  h1.innerHTML = words.map(w => `<span class="split-word"><span class="split-inner">${{w}}</span></span>`).join(' ');

  gsap.from('.split-inner', {{
    yPercent: 115, opacity: 0, duration: 0.85, stagger: 0.08, ease: 'power3.out', clearProps: 'transform'
  }});
  gsap.from('.hero-sub, .cta-row', {{
    y: 18, opacity: 0, duration: 0.75, delay: 0.25, stagger: 0.1, ease: 'power2.out', clearProps: 'transform'
  }});
  gsap.from('.hero-stat', {{
    y: 20, opacity: 0, duration: 0.7, delay: 0.35, stagger: 0.07, ease: 'power2.out', clearProps: 'transform'
  }});

  document.querySelectorAll('.hero-stat-val[data-count]').forEach(el => {{
    const target = parseFloat(el.dataset.count);
    const dec = parseInt(el.dataset.decimals || '0', 10);
    const suffix = el.dataset.suffix || '';
    const obj = {{ val: 0 }};
    gsap.to(obj, {{
      val: target, duration: 1.35, delay: 0.4, ease: 'power2.out',
      onUpdate: () => {{ el.textContent = obj.val.toFixed(dec) + suffix; }}
    }});
  }});

  gsap.utils.toArray('.reveal').forEach(card => {{
    gsap.from(card, {{
      y: 28, opacity: 0, duration: 0.7, ease: 'power2.out', clearProps: 'transform',
      scrollTrigger: {{ trigger: card, start: 'top 88%', once: true }}
    }});
  }});
}}

// 5. Simulator & Kinetic KPI Rollup
function readState() {{
  return {{
    season: +document.getElementById('season').value,
    yr: 1, mnth: 9,
    hr: +document.getElementById('hr').value,
    holiday: 0,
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
    hr: s.hr, season: s.season, wd: s.workingday, ws: s.weathersit,
    t: s.temp_c, h: s.hum_pct, w: s.wind_kmh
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
    val: toVal, duration: 0.45, ease: 'power2.out',
    onUpdate: () => {{ el.textContent = obj.val.toFixed(1) + (suffix || ''); }}
  }});
}}

function renderSvg(curve, activeHr, animateDraw) {{
  const svg = document.getElementById('day-svg');
  const W = 700, H = 220, padL = 42, padR = 14, padT = 16, padB = 28;
  const maxY = Math.max(100, ...curve.p90) * 1.08;
  const xOf = h => padL + (h / 23) * (W - padL - padR);
  const yOf = v => padT + (1 - v / maxY) * (H - padT - padB);

  let grid = '';
  for (let i = 0; i <= 4; i++) {{
    const val = Math.round((maxY / 4) * i);
    const y = yOf(val);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="rgba(255,255,255,0.08)" stroke-width="1" />`;
    grid += `<text x="${{padL - 6}}" y="${{y + 4}}" text-anchor="end" font-size="10" fill="#94a3b8" font-family="JetBrains Mono, monospace">${{val}}</text>`;
  }}
  for (let h = 0; h < 24; h += 3) {{
    const x = xOf(h);
    grid += `<text x="${{x}}" y="${{H - 8}}" text-anchor="middle" font-size="10" fill="#94a3b8" font-family="JetBrains Mono, monospace">${{String(h).padStart(2,'0')}}</text>`;
  }}

  const upperPts = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p90[i]).toFixed(1)}}`);
  const lowerPts = curve.hours.slice().reverse().map((h, idx) => {{
    const i = 23 - idx;
    return `${{xOf(h).toFixed(1)}},${{yOf(curve.p10[i]).toFixed(1)}}`;
  }});
  const band = `<polygon points="${{upperPts.concat(lowerPts).join(' ')}}" fill="rgba(20, 184, 166, 0.20)" />`;

  const linePts = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.total[i]).toFixed(1)}}`).join(' ');
  const line = `<polyline id="curve-line" fill="none" stroke="#14b8a6" stroke-width="2.6" points="${{linePts}}" />`;

  const ax = xOf(activeHr), ay = yOf(curve.total[activeHr]);
  const marker = `
    <line x1="${{ax}}" y1="${{padT}}" x2="${{ax}}" y2="${{H - padB}}" stroke="#f59e0b" stroke-dasharray="3,3" stroke-width="1.4" />
    <circle cx="${{ax}}" cy="${{ay}}" r="5.5" fill="#f59e0b" stroke="#070b0e" stroke-width="2" />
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

  document.getElementById('interval').textContent = `80% Interval: [${{d.p10}}, ${{d.p90}}]`;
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

function applyPreset(hr, season, wd, ws, temp, hum, wind) {{
  document.getElementById('hr').value = hr;
  document.getElementById('season').value = season;
  document.getElementById('workingday').value = wd;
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
  if (q.has('wd')) document.getElementById('workingday').value = q.get('wd');
  if (q.has('ws')) document.getElementById('weathersit').value = q.get('ws');
  if (q.has('t')) document.getElementById('temp_c').value = q.get('t');
  if (q.has('h')) document.getElementById('hum_pct').value = q.get('h');
  if (q.has('w')) document.getElementById('wind_kmh').value = q.get('w');
  onInputChange(true);
}})();
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
