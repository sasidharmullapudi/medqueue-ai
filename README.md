# MedQueue AI — Patient Flow Prediction and Waiting-Time Optimisation for Hospitals

**Student:** Sasidhar Mullapudi · **Institution:** Parul University ·
**Enrollment number:** ____________ (fill in before submission)

A decision-support platform that forecasts hourly ED arrivals, predicts
individual waiting time with an uncertainty range, simulates patient flow
(triage → waiting → treatment → discharge, including leaving without being
seen), searches staffing/scheduling policies inside the simulation, and
shows everything on a real-time web dashboard.

> **Clinical safety:** triage priority is determined by acuity and is
> **never** overridden by ML. Optimisation applies to staffing and to
> ordering *within* the same acuity level only, subject to staff approval.
>
> **Dataset honesty:** full MIMIC-IV-ED requires PhysioNet credentialing,
> CITI training and a data use agreement — it was **not** used. The open
> MIMIC-IV-ED demo (in `data/mimic_demo/`) is used for calibration only;
> training/simulation use calibrated synthetic data. A plug-in loader
> (`medqueue.data.load_mimic_ed`) accepts credentialed CSVs later.

## Quick start (exact commands)

```bash
cd medqueue-ai
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Generate data + train models + optimise + charts + report (one command)
python run_pipeline.py

# 2) Run the tests
python -m pytest tests/ -v

# 3) Launch the dashboard (one command), then open http://127.0.0.1:8000
python run_dashboard.py
```

Outputs of step 1: `data/*.csv`, `models/*.joblib`,
`results/metrics.json`, `charts/*.png`, `RESULTS.md`, `REPORT.md`.

## Architecture

```mermaid
flowchart LR
    A[MIMIC-IV-ED demo<br/>calibration only] --> B[Synthetic ED generator<br/>NHPP arrivals, acuity 1-5]
    B --> C[Discrete-event simulation<br/>triage → wait → treatment → discharge + LWBS]
    C --> D[Queue-derived waiting times]
    B --> E[Arrival forecasting<br/>HistGradientBoosting vs baseline]
    D --> F[Waiting-time prediction<br/>point + 10-90% interval]
    C --> G[Staffing/policy optimisation<br/>cost-aware objective, common random numbers]
    E --> H[FastAPI dashboard]
    F --> H
    G --> H
    H --> I[Live queue · forecast · alerts<br/>what-if sliders · recommendation]
```

## Project structure

```
medqueue-ai/
├── run_pipeline.py          # one command: data → ML → optimisation → report
├── run_dashboard.py         # one command: launch dashboard
├── requirements.txt
├── README.md  RESULTS.md  REPORT.md
├── src/medqueue/
│   ├── config.py            # all assumptions in one place
│   ├── data.py              # synthetic generator + MIMIC demo/full loaders
│   ├── ml.py                # arrival forecasting + wait prediction
│   ├── simulation.py        # discrete-event simulation (acuity-safe)
│   ├── optimization.py      # staffing/policy search in simulation
│   ├── charts.py            # result charts
│   └── report.py            # RESULTS/REPORT generated from real metrics
├── app/
│   ├── main.py              # FastAPI backend + live simulated state
│   └── static/index.html    # frontend, no CDN dependence
├── tests/                   # data, ML, simulation invariants, API
├── data/                    # generated CSVs + mimic_demo/
├── models/                  # trained models (joblib)
├── results/metrics.json     # every reported number, machine-readable
└── charts/                  # PNG result charts
```

## Dashboard API

| Endpoint | Purpose |
|---|---|
| `GET /` | dashboard UI |
| `GET /api/health` | liveness + models loaded |
| `GET /api/state` | live simulated queue/beds/staff/alerts (ticks per poll) |
| `GET /api/forecast?hours=12` | next-hours arrival forecast |
| `GET /api/predict-wait?acuity=3` | wait prediction + 10–90% interval |
| `POST /api/whatif` | re-run simulation with doctors/nurses/beds/surge |
| `GET /api/optimization` | baseline vs recommended staffing |
| `GET /api/metrics` | full metrics JSON |

## Honest limitations
Synthetic data (demo-calibrated), simplified care process (no labs/imaging/
inpatient blocking beyond bed boarding), illustrative staffing costs,
LWBS-censored wait training, no clinical validation. See REPORT.md §6.
