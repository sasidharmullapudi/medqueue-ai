"""MedQueue AI dashboard backend (FastAPI).

Serves a dependency-free frontend and JSON APIs:
  GET  /api/health          liveness
  GET  /api/state           live simulated ED state (ticks on each poll)
  GET  /api/forecast        next-hours arrival forecast
  GET  /api/predict-wait    wait prediction by acuity, with interval
  POST /api/whatif          re-run simulation with slider staffing/surge
  GET  /api/optimization    baseline vs recommended staffing
  GET  /api/metrics         full metrics from the last pipeline run

The "live" state is a clearly-labelled simulation for demonstration; it
is not connected to any real hospital system. Clinical safety: acuity
priority is never overridden by ML; recommendations need staff approval.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from medqueue.config import CONFIG  # noqa: E402
from medqueue.data import hourly_rate  # noqa: E402
from medqueue.ml import ARRIVAL_FEATURES, predict_wait  # noqa: E402
from medqueue.optimization import what_if  # noqa: E402

app = FastAPI(title="MedQueue AI", version="1.0.0")

# ------------------------------------------------------------------ models
def _load_models():
    try:
        import joblib
        arrival = joblib.load(ROOT / "models" / "arrival_forecast.joblib")
        wait = joblib.load(ROOT / "models" / "wait_models.joblib")
        return arrival, wait
    except Exception:
        return None, None


ARRIVAL_MODEL, WAIT_MODELS = _load_models()


def _metrics() -> dict:
    p = ROOT / "results" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------- live state
class LiveED:
    """Tiny ticking simulation for the dashboard demo.

    Each poll advances simulated time (1 real second = 1 sim minute),
    adds Poisson arrivals at the current hour's expected rate, and
    completes treatments. Queue is acuity-ordered, always.
    """

    def __init__(self):
        self.rng = np.random.default_rng(7)
        self.sim_minutes = 9 * 60.0  # start at 09:00, morning build-up
        self.last_real = time.time()
        self.queue: list[dict] = []        # waiting for treatment
        self.in_treatment: list[dict] = []  # {acuity, remaining_min}
        self.doctors, self.nurses, self.beds = (
            CONFIG.doctors, CONFIG.nurses, CONFIG.beds)
        self.treated_today = 0
        self.lwbs_today = 0
        probs = (_metrics().get("mimic_demo") or {}).get(
            "acuity_mix_used_smoothed") or list(CONFIG.acuity_probs)
        self.acuity_probs = np.array(probs) / np.sum(probs)

    def _now_ts(self) -> pd.Timestamp:
        base = pd.Timestamp.now().normalize()
        return base + pd.Timedelta(minutes=self.sim_minutes)

    def tick(self) -> dict:
        real_now = time.time()
        elapsed = min(real_now - self.last_real, 30.0)  # cap catch-up
        self.last_real = real_now
        steps = max(1, int(elapsed))  # 1 sim-minute per real second
        for _ in range(steps):
            self.sim_minutes = (self.sim_minutes + 1) % (24 * 60)
            ts = self._now_ts()
            lam_per_min = hourly_rate(ts) / 60.0
            for _ in range(self.rng.poisson(lam_per_min)):
                acuity = int(self.rng.choice([1, 2, 3, 4, 5],
                                              p=self.acuity_probs))
                self.queue.append({"acuity": acuity, "waited_min": 0.0,
                                   "patience": float(self.rng.exponential(
                                       CONFIG.patience_mean_min[acuity - 1]))})
            # Age the queue; LWBS when patience expires.
            still = []
            for p in self.queue:
                p["waited_min"] += 1
                if p["waited_min"] > p["patience"]:
                    self.lwbs_today += 1
                else:
                    still.append(p)
            self.queue = still
            # Progress treatments.
            remaining = []
            for t in self.in_treatment:
                t["remaining_min"] -= 1
                if t["remaining_min"] <= 0:
                    self.treated_today += 1
                else:
                    remaining.append(t)
            self.in_treatment = remaining
            # Start treatments: acuity first, FCFS within acuity. Never
            # overridden by ML (clinical-safety invariant).
            self.queue.sort(key=lambda p: (p["acuity"], -p["waited_min"]))
            while (len(self.in_treatment) < min(self.doctors, self.beds)
                   and self.queue):
                p = self.queue.pop(0)
                mean = CONFIG.service_mean_min[p["acuity"] - 1]
                service = float(self.rng.lognormal(
                    mean=np.log(mean) - 0.18, sigma=0.6))
                self.in_treatment.append(
                    {"acuity": p["acuity"], "remaining_min": service})
        return self.snapshot()

    def snapshot(self) -> dict:
        queue_by_acuity = {str(a): sum(1 for p in self.queue
                                        if p["acuity"] == a)
                           for a in range(1, 6)}
        beds_occupied = len(self.in_treatment)
        alerts = []
        if len(self.queue) >= 15:
            alerts.append(f"Queue length {len(self.queue)} — consider "
                          "opening overflow / calling in staff.")
        if queue_by_acuity["1"] + queue_by_acuity["2"] >= 4:
            alerts.append("High-acuity queue building — senior review "
                          "recommended.")
        if beds_occupied >= 0.9 * self.beds:
            alerts.append("Beds >90% occupied — expedite discharges.")
        if not alerts:
            alerts.append("No bottleneck alerts.")
        return {
            "simulated_clock": self._now_ts().strftime("%H:%M"),
            "note": "Simulated live demo state — not a real hospital feed.",
            "queue_total": len(self.queue),
            "queue_by_acuity": queue_by_acuity,
            "in_treatment": beds_occupied,
            "beds_occupied": beds_occupied,
            "beds_total": self.beds,
            "doctors_on": self.doctors,
            "nurses_on": self.nurses,
            "treated_today": self.treated_today,
            "lwbs_today": self.lwbs_today,
            "alerts": alerts,
        }


LIVE = LiveED()


# ------------------------------------------------------------------- APIs
@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": ARRIVAL_MODEL is not None}


@app.get("/api/state")
def state():
    return LIVE.tick()


@app.get("/api/forecast")
def forecast(hours: int = Query(12, ge=1, le=48)):
    """Next-hours forecast. Uses the trained model when available, with
    lag features taken from the generated hourly history; falls back to
    the expected-rate pattern and says so."""
    now = pd.Timestamp.now().floor("h")
    rows = []
    hourly_path = ROOT / "data" / "hourly_arrivals.csv"
    history = (pd.read_csv(hourly_path, parse_dates=["timestamp"])
               if hourly_path.exists() else None)
    for h in range(1, hours + 1):
        ts = now + pd.Timedelta(hours=h)
        expected = float(hourly_rate(ts))
        predicted, source = expected, "expected-rate pattern (no model)"
        if ARRIVAL_MODEL is not None and history is not None:
            recent = history["arrivals"].values
            feats = {
                "hour": ts.hour, "weekday": ts.weekday(),
                "doy_sin": np.sin(2 * np.pi * ts.day_of_year / 365),
                "doy_cos": np.cos(2 * np.pi * ts.day_of_year / 365),
                "hour_sin": np.sin(2 * np.pi * ts.hour / 24),
                "hour_cos": np.cos(2 * np.pi * ts.hour / 24),
                "lag_1h": float(recent[-1]), "lag_24h": float(recent[-24]),
                "lag_168h": float(recent[-168]),
                "rolling_24h_mean": float(recent[-24:].mean()),
            }
            x = pd.DataFrame([{k: feats[k] for k in ARRIVAL_FEATURES}])
            predicted = float(max(0.0, ARRIVAL_MODEL.predict(x)[0]))
            source = "HistGradientBoosting model"
        rows.append({"time": ts.strftime("%a %H:00"),
                     "predicted_arrivals": round(predicted, 1),
                     "expected_rate": round(expected, 1)})
    return {"source": source, "forecast": rows}


@app.get("/api/predict-wait")
def predict_wait_endpoint(acuity: int = Query(3, ge=1, le=5)):
    snap = LIVE.snapshot()
    now = LIVE._now_ts()
    features = {
        "acuity": acuity,
        "queue_at_arrival": snap["queue_total"],
        "beds_occupied_at_arrival": snap["beds_occupied"],
        "doctors_on": snap["doctors_on"], "nurses_on": snap["nurses_on"],
        "beds_total": snap["beds_total"], "hour": now.hour,
        "weekday": now.weekday(),
        "arrivals_prev_hour": round(float(hourly_rate(
            now - pd.Timedelta(hours=1))), 1),
    }
    if WAIT_MODELS is None:
        return JSONResponse({"error": "wait model not trained; "
                              "run python run_pipeline.py first"},
                            status_code=503)
    return {"acuity": acuity, **predict_wait(WAIT_MODELS, features),
            "based_on": features}


class WhatIfRequest(BaseModel):
    doctors: int = Field(CONFIG.doctors, ge=3, le=15)
    nurses: int = Field(CONFIG.nurses, ge=2, le=15)
    beds: int = Field(CONFIG.beds, ge=10, le=60)
    surge: float = Field(1.0, ge=0.5, le=2.5)


@app.post("/api/whatif")
def whatif(req: WhatIfRequest):
    probs = (_metrics().get("mimic_demo") or {}).get(
        "acuity_mix_used_smoothed")
    result = what_if(req.doctors, req.nurses, req.beds, surge=req.surge,
                     acuity_probs=probs)
    return {"request": req.model_dump(), "result": result,
            "note": "3-day simulation, fixed seed; decision support only, "
                    "staff approval required."}


@app.get("/api/optimization")
def optimization():
    opt = _metrics().get("optimization")
    if not opt:
        return JSONResponse({"error": "no metrics yet; "
                              "run python run_pipeline.py first"},
                            status_code=503)
    return {"baseline": opt["baseline"], "recommended": opt["recommended"],
            "top_5": opt["top_5"],
            "mean_wait_change_pct_vs_baseline":
                opt["mean_wait_change_pct_vs_baseline"]}


@app.get("/api/metrics")
def metrics():
    m = _metrics()
    if not m:
        return JSONResponse({"error": "no metrics yet; "
                              "run python run_pipeline.py first"},
                            status_code=503)
    return m
