# MedQueue AI — Results (from an actual pipeline run)

Generated: 2026-12-30T05:45:48.137210+00:00 · Synthetic data seed 42 ·
180 days · 26354 patients ·
146.4 patients/day

> Dataset honesty: full MIMIC-IV-ED was NOT used (it requires PhysioNet
> credentialing, training and a data use agreement). The open
> MIMIC-IV-ED demo was used for calibration only
> (64 patients, 222 ED stays);
> training/simulation used calibrated synthetic data.

## 1. Hourly arrival forecasting (time-based split)
Test period starts 2026-05-30 09:00:00 (831 hours,
mean 6.27 arrivals/hour).

| Model | MAE (patients/hour) | RMSE |
|---|---|---|
| Historical-average baseline (hour-of-week) | 2.171 | 2.804 |
| HistGradientBoosting | 2.093 | 2.706 |

MAE improvement vs baseline: **3.6%**.

## 2. Individual waiting-time prediction (time-based split)
Test patients: 4761 (from 2026-05-29 13:47:49.134268900);
mean actual wait 50.3 min.

| Model | MAE (min) | RMSE (min) |
|---|---|---|
| Acuity-mean baseline | 50.0 | — |
| HistGradientBoosting | 25.2 | 57.0 |

10–90% prediction-interval coverage: **75.2%**
(target 80%), mean interval width 60.4 min.

## 3. Simulation optimisation
120 staffing/policy configurations,
each on identical arrival streams, 5 seeds ×
7 days.
Objective: mean_wait + 0.5*p90_wait + 300*LWBS_rate + staffing_cost_per_patient (lower is better).

| | Baseline | Recommended |
|---|---|---|
| Doctors / nurses / beds | 8 / 6 / 30 | 10 / 5 / 26 |
| Within-acuity policy | fcfs | shortest_service |
| Mean wait (min) | 29.1 | 14.0 |
| p90 wait (min) | 73.2 | 22.9 |
| LWBS rate | 5.32% | 2.54% |
| Doctor utilisation | 64.8% | 52.8% |
| Nurse utilisation | 42.2% | 51.5% |
| Bed utilisation | 42.2% | 49.8% |
| Objective | 245.63 | 209.82 |

Mean-wait change vs baseline: **-52.1%**
(negative = improvement).

### Waiting time by acuity
| Acuity | Baseline mean wait (min) | Baseline p90 | Recommended mean wait (min) | Recommended p90 | Baseline LWBS | Recommended LWBS |
|---|---|---|---|---|---|---|
| 1 | 9.4 | 17.2 | 8.3 | 14.2 | 0.4% | 0.4% |
| 2 | 12.5 | 24.8 | 8.9 | 15.4 | 1.4% | 1.0% |
| 3 | 31.2 | 99.6 | 13.7 | 26.9 | 4.9% | 2.2% |
| 4 | 63.5 | 215.0 | 25.0 | 61.7 | 12.3% | 5.8% |
| 5 | 60.4 | 174.5 | 24.8 | 66.2 | 17.4% | 7.7% |

## Charts
![Arrivals by hour](charts/arrivals_by_hour.png)
![Forecast vs actual](charts/forecast_vs_actual.png)
![Wait by acuity](charts/wait_by_acuity.png)
![Optimisation objective](charts/optimization_objective.png)
