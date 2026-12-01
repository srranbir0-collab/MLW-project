"""
Interactive Viva Web Dashboard (FastAPI + Uvicorn).

Run with:
    python app.py
Then open http://127.0.0.1:8000 in your browser for live interactive predictions,
casual vs. registered rider decomposition, and 80% uncertainty bounds.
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


@app.post("/api/predict")
def predict_demand(req: PredictRequest):
    temp_norm = float(np.clip(req.temp_c / 41.0, 0.0, 1.0))
    row = pd.DataFrame(
        [
            {
                "season": req.season,
                "yr": req.yr,
                "mnth": req.mnth,
                "hr": req.hr,
                "holiday": req.holiday,
                "weekday": req.weekday,
                "workingday": req.workingday,
                "weathersit": req.weathersit,
                "temp": temp_norm,
                "atemp": temp_norm,
                "hum": float(np.clip(req.hum_pct / 100.0, 0.0, 1.0)),
                "windspeed": float(np.clip(req.wind_kmh / 67.0, 0.0, 1.0)),
            }
        ]
    )
    X_new = engineer_features(row)
    casual = float(np.maximum(0.0, DECOMP["casual"].predict(X_new)[0]))
    registered = float(np.maximum(0.0, DECOMP["registered"].predict(X_new)[0]))
    total = casual + registered

    p10 = float(np.maximum(0.0, min(total, UQ["p10"].predict(X_new)[0])))
    p90 = float(np.maximum(total, UQ["p90"].predict(X_new)[0]))

    if total >= 400:
        advisory = "High Demand Surge: Pre-position bikes at transit & downtown hubs."
    elif total >= 180:
        advisory = "Moderate Demand: Standard rebalancing schedule recommended."
    else:
        advisory = "Low Demand Window: Ideal time for maintenance & dock charging."

    return {
        "total": round(total, 1),
        "casual": round(casual, 1),
        "registered": round(registered, 1),
        "p10": round(p10, 0),
        "p90": round(p90, 0),
        "advisory": advisory,
    }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    comp_html = ""
    comp_path = TABLES_DIR / "decomposition_and_regime_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        comp_html = comp_df.to_html(index=False, classes="tbl")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>SmartRide | CSE 2793 Live Demand Simulator</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 28px; }}
    .wrap {{ max-width: 980px; margin: auto; }}
    h1 {{ margin: 0 0 6px; font-size: 26px; color: #38bdf8; }}
    .sub {{ color: #94a3b8; margin-bottom: 22px; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 20px; }}
    .card {{ background: #1e293b; border-radius: 12px; padding: 20px; border: 1px solid #334155; }}
    label {{ display: flex; justify-content: space-between; font-size: 13px; margin: 10px 0 4px; color: #cbd5e1; }}
    input[type=range], select {{ width: 100%; padding: 6px; border-radius: 6px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; }}
    .kpi {{ font-size: 44px; font-weight: 700; color: #38bdf8; margin: 6px 0; }}
    .pill {{ display: inline-block; padding: 6px 12px; border-radius: 999px; background: #0f172a; border: 1px solid #38bdf8; font-size: 13px; margin: 6px 6px 6px 0; }}
    .adv {{ margin-top: 14px; padding: 12px; border-radius: 8px; background: #0f172a; border-left: 4px solid #22c55e; font-size: 14px; }}
    .tbl {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
    .tbl th, .tbl td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }}
    .tbl th {{ color: #38bdf8; }}
  </style>
</head>
<body>
<div class="wrap">
  <h1>SmartRide — Live Bike Rental Demand Simulator</h1>
  <div class="sub">CSE 2793 (MLW 1) Project 6 | Decomposed XGBoost (Casual + Registered) &amp; 80% Quantile Prediction Intervals</div>
  <div class="grid">
    <div class="card">
      <label>Hour of Day <span id="hr_v">8:00</span></label>
      <input type="range" id="hr" min="0" max="23" value="8" oninput="update()" />

      <label>Season</label>
      <select id="season" onchange="update()">
        <option value="1">Winter</option>
        <option value="2">Spring</option>
        <option value="3" selected>Summer</option>
        <option value="4">Fall</option>
      </select>

      <label>Day Type</label>
      <select id="workingday" onchange="update()">
        <option value="1" selected>Working Day (Commute Pattern)</option>
        <option value="0">Weekend / Holiday (Leisure Pattern)</option>
      </select>

      <label>Weather Condition</label>
      <select id="weathersit" onchange="update()">
        <option value="1" selected>1 - Clear / Few Clouds</option>
        <option value="2">2 - Mist / Cloudy</option>
        <option value="3">3 - Light Rain / Snow</option>
        <option value="4">4 - Heavy Rain / Fog</option>
      </select>

      <label>Temperature (°C) <span id="temp_v">25°C</span></label>
      <input type="range" id="temp_c" min="0" max="40" value="25" oninput="update()" />

      <label>Relative Humidity (%) <span id="hum_v">55%</span></label>
      <input type="range" id="hum_pct" min="10" max="100" value="55" oninput="update()" />

      <label>Wind Speed (km/h) <span id="wind_v">12 km/h</span></label>
      <input type="range" id="wind_kmh" min="0" max="50" value="12" oninput="update()" />
    </div>

    <div class="card">
      <div style="font-size:13px; color:#94a3b8;">PREDICTED HOURLY DEMAND</div>
      <div class="kpi" id="total">--</div>
      <div>
        <span class="pill" id="casual">Casual: --</span>
        <span class="pill" id="registered">Registered: --</span>
      </div>
      <div class="pill" id="interval" style="border-color:#f59e0b;">80% Interval (P10–P90): --</div>
      <div class="adv" id="advisory">Adjust controls to simulate hourly demand...</div>
    </div>
  </div>

  <div class="card" style="margin-top:20px;">
    <div style="font-weight:600; color:#e2e8f0;">Benchmark Summary (Held-Out Chronological Test)</div>
    {comp_html}
  </div>
</div>

<script>
async function update() {{
  const hr = +document.getElementById('hr').value;
  const workingday = +document.getElementById('workingday').value;
  const temp_c = +document.getElementById('temp_c').value;
  const hum_pct = +document.getElementById('hum_pct').value;
  const wind_kmh = +document.getElementById('wind_kmh').value;
  document.getElementById('hr_v').innerText = hr + ':00';
  document.getElementById('temp_v').innerText = temp_c + '°C';
  document.getElementById('hum_v').innerText = hum_pct + '%';
  document.getElementById('wind_v').innerText = wind_kmh + ' km/h';

  const res = await fetch('/api/predict', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{
      season: +document.getElementById('season').value,
      yr: 1, mnth: 9, hr, holiday: 0,
      weekday: workingday ? 2 : 6,
      workingday,
      weathersit: +document.getElementById('weathersit').value,
      temp_c, hum_pct, wind_kmh
    }})
  }});
  const d = await res.json();
  document.getElementById('total').innerText = d.total + ' bikes/hr';
  document.getElementById('casual').innerText = 'Casual: ' + d.casual;
  document.getElementById('registered').innerText = 'Registered: ' + d.registered;
  document.getElementById('interval').innerText = '80% Interval (P10–P90): [' + d.p10 + ', ' + d.p90 + ']';
  document.getElementById('advisory').innerText = d.advisory;
}}
update();
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
