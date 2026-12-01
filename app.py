"""
Interactive Viva Web Dashboard (FastAPI + Uvicorn).

Designed with clean editorial mobility-analytics typography, tabular-nums alignment,
full keyboard/focus-visible accessibility, URL state sync, and a live 24-hour
demand & uncertainty curve.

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

    p10 = float(np.maximum(0.0, min(total, UQ["p10"].predict(X_new)[0])))
    p90 = float(np.maximum(total, UQ["p90"].predict(X_new)[0]))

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
    p10 = np.maximum(0.0, np.minimum(total, UQ["p10"].predict(X_day)))
    p90 = np.maximum(total, UQ["p90"].predict(X_day))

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
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#f5f3ee" />
  <title>SmartRide — Hourly Bike Demand Simulator</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>
    :root {{
      --bg: #f5f3ee;
      --surface: #ffffff;
      --surface-muted: #efece4;
      --ink: #14171a;
      --ink-muted: #525866;
      --line: #ddd8cc;
      --accent: #0f766e;
      --accent-soft: #e6f4f1;
      --amber: #b45309;
      --amber-soft: #fef3c7;
      --radius: 8px;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    html {{
      background: var(--bg);
      color: var(--ink);
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      -webkit-font-smoothing: antialiased;
    }}
    body {{ margin: 0; line-height: 1.5; }}
    .skip-link {{
      position: absolute; left: -9999px; top: 8px;
      background: var(--ink); color: #fff; padding: 8px 14px; border-radius: 6px;
      font-size: 13px; text-decoration: none; z-index: 100;
    }}
    .skip-link:focus {{ left: 16px; }}
    :focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

    .page {{ max-width: 1180px; margin: 0 auto; padding: 28px 24px 56px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
      gap: 16px; padding-bottom: 20px; border-bottom: 1px solid var(--line); margin-bottom: 24px;
    }}
    .eyebrow {{
      font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.08em;
      text-transform: uppercase; color: var(--accent); margin-bottom: 6px;
    }}
    h1 {{
      font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
      font-size: clamp(30px, 4vw, 42px); line-height: 1.08; margin: 0;
      letter-spacing: -0.015em; text-wrap: balance;
    }}
    .subtitle {{ color: var(--ink-muted); font-size: 14px; margin: 6px 0 0; max-width: 62ch; }}
    .presets {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .preset-btn {{
      appearance: none; border: 1px solid var(--line); background: var(--surface);
      color: var(--ink); padding: 7px 12px; border-radius: 999px; font-size: 12.5px;
      font-weight: 500; cursor: pointer; touch-action: manipulation;
      transition: background-color 140ms ease, border-color 140ms ease, transform 120ms ease;
    }}
    .preset-btn:hover {{ background: var(--surface-muted); border-color: #bfb8a8; transform: translateY(-1px); }}
    .preset-btn:active {{ transform: translateY(0); }}

    .workspace {{ display: grid; grid-template-columns: 360px 1fr; gap: 20px; align-items: start; }}
    @media (max-width: 920px) {{ .workspace {{ grid-template-columns: 1fr; }} }}

    .panel {{
      background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
      padding: 20px;
    }}
    .panel-title {{
      font-size: 12px; font-family: 'JetBrains Mono', monospace; text-transform: uppercase;
      letter-spacing: 0.07em; color: var(--ink-muted); margin: 0 0 14px;
    }}
    .field {{ margin-bottom: 14px; }}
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
      width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--line);
      background: var(--surface); color: var(--ink); font-size: 13.5px;
      font-family: inherit; cursor: pointer;
    }}

    .kpi-grid {{
      display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px;
    }}
    @media (max-width: 600px) {{ .kpi-grid {{ grid-template-columns: 1fr; }} }}
    .kpi-card {{
      background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px;
      min-width: 0;
    }}
    .kpi-label {{ font-size: 12px; color: var(--ink-muted); margin-bottom: 4px; }}
    .kpi-num {{
      font-size: 28px; font-weight: 600; letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums; line-height: 1.15;
    }}
    .kpi-sub {{
      font-size: 12px; color: var(--ink-muted); margin-top: 4px;
      font-variant-numeric: tabular-nums;
    }}
    .advisory {{
      display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
      padding: 12px 14px; border-radius: 6px; border: 1px solid var(--line);
      background: var(--accent-soft); font-size: 13.5px; margin-bottom: 18px;
    }}
    .advisory.surge {{ background: var(--amber-soft); border-color: #f59e0b; }}
    .advisory strong {{ font-weight: 600; }}

    .chart-box {{
      border: 1px solid var(--line); border-radius: 6px; padding: 14px 14px 10px; background: #fcfbf9;
    }}
    .chart-head {{
      display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px;
      margin-bottom: 8px;
    }}
    .chart-title {{ font-size: 13.5px; font-weight: 600; }}
    .legend {{ display: flex; gap: 14px; font-size: 11.5px; color: var(--ink-muted); }}
    .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }}
    svg {{ width: 100%; height: auto; display: block; }}

    .tables-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }}
    @media (max-width: 920px) {{ .tables-grid {{ grid-template-columns: 1fr; }} }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; }}
    th {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-muted); font-weight: 600; }}
    th.num, td.num {{ text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
    tbody tr:last-child td {{ border-bottom: none; }}

    @media (prefers-reduced-motion: reduce) {{
      .preset-btn {{ transition: none; }}
    }}
  </style>
</head>
<body>
  <a class="skip-link" href="#simulator">Skip to simulator</a>
  <div class="page">
    <header>
      <div>
        <div class="eyebrow" translate="no">CSE 2793 · MLW 1 · Project 6 · Capital Bikeshare</div>
        <h1>SmartRide Hourly Demand Simulator</h1>
        <p class="subtitle">
          Decomposed <span translate="no">XGBoost</span> (<span translate="no">casual + registered</span>) with 80% quantile prediction intervals.
          Adjust conditions to inspect hourly demand and daily curves.
        </p>
      </div>
      <div class="presets" aria-label="Scenario presets">
        <button type="button" class="preset-btn" onclick="applyPreset(8, 3, 1, 1, 24, 55, 10)">8:00 Weekday Rush</button>
        <button type="button" class="preset-btn" onclick="applyPreset(14, 3, 0, 1, 28, 48, 12)">14:00 Weekend Leisure</button>
        <button type="button" class="preset-btn" onclick="applyPreset(17, 4, 1, 3, 14, 86, 22)">17:00 Rainy Commute</button>
        <button type="button" class="preset-btn" onclick="applyPreset(2, 1, 1, 2, 6, 78, 14)">02:00 Winter Night</button>
      </div>
    </header>

    <main id="simulator">
      <div class="workspace">
        <section class="panel" aria-label="Scenario Controls">
          <h2 class="panel-title">Input Conditions</h2>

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

        <section class="panel" aria-label="Forecast Output" aria-live="polite">
          <h2 class="panel-title">Predicted Demand &amp; 24-Hour Curve</h2>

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
                <span><span class="dot" style="background:#0f766e;"></span>Predicted <span translate="no">cnt</span></span>
                <span><span class="dot" style="background:#99d5cf;"></span>80% Interval (<span translate="no">P10–P90</span>)</span>
                <span><span class="dot" style="background:#b45309;"></span>Selected Hour</span>
              </div>
            </div>
            <svg id="day-svg" viewBox="0 0 700 220" role="img" aria-label="24-hour predicted bike rental demand curve"></svg>
          </div>
        </section>
      </div>

      <div class="tables-grid">
        <section class="panel">
          <h2 class="panel-title">Strategy &amp; Regime Progression (Held-Out Test)</h2>
          <table>
            <thead>
              <tr><th>Strategy</th><th class="num">MAE</th><th class="num">MSE</th><th class="num">RMSE</th><th class="num">R²</th></tr>
            </thead>
            <tbody>{comp_rows_html}</tbody>
          </table>
        </section>

        <section class="panel">
          <h2 class="panel-title">Top Models — Accuracy vs. Compute Efficiency</h2>
          <table>
            <thead>
              <tr><th>Model</th><th class="num">MAE</th><th class="num">R²</th><th class="num">Latency</th><th class="num">Size</th></tr>
            </thead>
            <tbody>{eff_rows_html}</tbody>
          </table>
        </section>
      </div>
    </main>
  </div>

<script>
let cachedCurve = null;

function readState() {{
  return {{
    season: +document.getElementById('season').value,
    yr: 1,
    mnth: 9,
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

function renderSvg(curve, activeHr) {{
  const svg = document.getElementById('day-svg');
  const W = 700, H = 220, padL = 42, padR = 14, padT = 16, padB = 28;
  const maxY = Math.max(100, ...curve.p90) * 1.08;
  const xOf = h => padL + (h / 23) * (W - padL - padR);
  const yOf = v => padT + (1 - v / maxY) * (H - padT - padB);

  let grid = '';
  for (let i = 0; i <= 4; i++) {{
    const val = Math.round((maxY / 4) * i);
    const y = yOf(val);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#e6e1d6" stroke-width="1" />`;
    grid += `<text x="${{padL - 6}}" y="${{y + 4}}" text-anchor="end" font-size="10" fill="#6b7280" font-family="JetBrains Mono, monospace">${{val}}</text>`;
  }}
  for (let h = 0; h < 24; h += 3) {{
    const x = xOf(h);
    grid += `<text x="${{x}}" y="${{H - 8}}" text-anchor="middle" font-size="10" fill="#6b7280" font-family="JetBrains Mono, monospace">${{String(h).padStart(2,'0')}}</text>`;
  }}

  const upperPts = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.p90[i]).toFixed(1)}}`);
  const lowerPts = curve.hours.slice().reverse().map((h, idx) => {{
    const i = 23 - idx;
    return `${{xOf(h).toFixed(1)}},${{yOf(curve.p10[i]).toFixed(1)}}`;
  }});
  const band = `<polygon points="${{upperPts.concat(lowerPts).join(' ')}}" fill="#99d5cf" fill-opacity="0.45" />`;

  const linePts = curve.hours.map((h, i) => `${{xOf(h).toFixed(1)}},${{yOf(curve.total[i]).toFixed(1)}}`).join(' ');
  const line = `<polyline fill="none" stroke="#0f766e" stroke-width="2.4" points="${{linePts}}" />`;

  const ax = xOf(activeHr), ay = yOf(curve.total[activeHr]);
  const marker = `
    <line x1="${{ax}}" y1="${{padT}}" x2="${{ax}}" y2="${{H - padB}}" stroke="#b45309" stroke-dasharray="3,3" stroke-width="1.3" />
    <circle cx="${{ax}}" cy="${{ay}}" r="5" fill="#b45309" stroke="#ffffff" stroke-width="2" />
  `;

  svg.innerHTML = grid + band + line + marker;
}}

async function onInputChange(refreshCurve) {{
  const s = readState();
  syncReadouts(s);

  const pRes = await fetch('/api/predict', {{
    method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s)
  }});
  const d = await pRes.json();

  document.getElementById('total').textContent = d.total + ' /hr';
  document.getElementById('interval').textContent = `80% Interval: [${{d.p10}}, ${{d.p90}}]`;
  document.getElementById('registered').textContent = d.registered;
  document.getElementById('casual').textContent = d.casual;

  const sum = Math.max(0.1, d.total);
  document.getElementById('reg_share').textContent = Math.round((d.registered / sum) * 100) + '% of hourly volume';
  document.getElementById('cas_share').textContent = Math.round((d.casual / sum) * 100) + '% of hourly volume';

  const advBox = document.getElementById('advisory-box');
  advBox.className = 'advisory' + (d.status_level === 'surge' ? ' surge' : '');
  document.getElementById('advisory').textContent = d.advisory;

  if (refreshCurve || !cachedCurve) {{
    const cRes = await fetch('/api/day_curve', {{
      method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(s)
    }});
    cachedCurve = await cRes.json();
  }}
  renderSvg(cachedCurve, s.hr);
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
