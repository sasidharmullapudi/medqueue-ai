"""Generate RESULTS.md and REPORT.md from actual run metrics.

Every number written here comes from the metrics dict produced by the
pipeline run — nothing is hard-coded.
"""
from __future__ import annotations


def _f(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _acuity_table(base, best):
    rows = ["| Acuity | Baseline mean wait (min) | Baseline p90 | "
            "Recommended mean wait (min) | Recommended p90 | "
            "Baseline LWBS | Recommended LWBS |",
            "|---|---|---|---|---|---|---|"]
    for a in map(str, range(1, 6)):
        b, r = base["by_acuity"][a], best["by_acuity"][a]
        rows.append(
            f"| {a} | {_f(b['mean_wait_min'],1)} | {_f(b['p90_wait_min'],1)} "
            f"| {_f(r['mean_wait_min'],1)} | {_f(r['p90_wait_min'],1)} "
            f"| {100*b['lwbs_rate']:.1f}% | {100*r['lwbs_rate']:.1f}% |")
    return "\n".join(rows)


def results_md(m: dict) -> str:
    fc, wt, opt = m["arrival_forecast"], m["wait_prediction"], m["optimization"]
    base, best = opt["baseline"], opt["recommended"]
    demo = m.get("mimic_demo") or {}
    return f"""# MedQueue AI — Results (from an actual pipeline run)

Generated: {m['generated_at']} · Synthetic data seed {m['seed']} ·
{m['dataset']['days']} days · {m['dataset']['n_patients']} patients ·
{m['dataset']['patients_per_day']:.1f} patients/day

> Dataset honesty: full MIMIC-IV-ED was NOT used (it requires PhysioNet
> credentialing, training and a data use agreement). The open
> MIMIC-IV-ED demo was used for calibration only
> ({demo.get('n_patients', 'n/a')} patients, {demo.get('n_ed_stays', 'n/a')} ED stays);
> training/simulation used calibrated synthetic data.

## 1. Hourly arrival forecasting (time-based split)
Test period starts {fc['test_start']} ({fc['test_hours']} hours,
mean {fc['mean_hourly_arrivals_test']:.2f} arrivals/hour).

| Model | MAE (patients/hour) | RMSE |
|---|---|---|
| Historical-average baseline (hour-of-week) | {fc['baseline_mae']:.3f} | {fc['baseline_rmse']:.3f} |
| HistGradientBoosting | {fc['model_mae']:.3f} | {fc['model_rmse']:.3f} |

MAE improvement vs baseline: **{fc['mae_improvement_pct']:.1f}%**.

## 2. Individual waiting-time prediction (time-based split)
Test patients: {wt['test_patients']} (from {wt['test_start']});
mean actual wait {wt['mean_actual_wait_test_min']:.1f} min.

| Model | MAE (min) | RMSE (min) |
|---|---|---|
| Acuity-mean baseline | {wt['baseline_mae_min']:.1f} | — |
| HistGradientBoosting | {wt['model_mae_min']:.1f} | {wt['model_rmse_min']:.1f} |

10–90% prediction-interval coverage: **{100*wt['interval_10_90_coverage']:.1f}%**
(target 80%), mean interval width {wt['interval_mean_width_min']:.1f} min.

## 3. Simulation optimisation
{opt['n_configurations_evaluated']} staffing/policy configurations,
each on identical arrival streams, {len(opt['seeds'])} seeds ×
{opt['evaluation_days_per_seed']} days.
Objective: {opt['objective_formula']} (lower is better).

| | Baseline | Recommended |
|---|---|---|
| Doctors / nurses / beds | {base['doctors']} / {base['nurses']} / {base['beds']} | {best['doctors']} / {best['nurses']} / {best['beds']} |
| Within-acuity policy | {base['policy']} | {best['policy']} |
| Mean wait (min) | {base['mean_wait_min']:.1f} | {best['mean_wait_min']:.1f} |
| p90 wait (min) | {base['p90_wait_min']:.1f} | {best['p90_wait_min']:.1f} |
| LWBS rate | {100*base['lwbs_rate']:.2f}% | {100*best['lwbs_rate']:.2f}% |
| Doctor utilisation | {100*base['doctor_utilization']:.1f}% | {100*best['doctor_utilization']:.1f}% |
| Nurse utilisation | {100*base['nurse_utilization']:.1f}% | {100*best['nurse_utilization']:.1f}% |
| Bed utilisation | {100*base['bed_utilization']:.1f}% | {100*best['bed_utilization']:.1f}% |
| Objective | {base['objective']:.2f} | {best['objective']:.2f} |

Mean-wait change vs baseline: **{opt['mean_wait_change_pct_vs_baseline']:.1f}%**
(negative = improvement).

### Waiting time by acuity
{_acuity_table(base, best)}

## Charts
![Arrivals by hour](charts/arrivals_by_hour.png)
![Forecast vs actual](charts/forecast_vs_actual.png)
![Wait by acuity](charts/wait_by_acuity.png)
![Optimisation objective](charts/optimization_objective.png)
"""


def report_md(m: dict) -> str:
    fc, wt, opt = m["arrival_forecast"], m["wait_prediction"], m["optimization"]
    base, best = opt["baseline"], opt["recommended"]
    demo = m.get("mimic_demo") or {}
    return f"""# MedQueue AI — Patient Flow Prediction and Waiting-Time Optimisation for Hospitals

**Student:** Sasidhar Mullapudi · **Institution:** Parul University ·
**Enrollment number:** ____________ (to be filled in)

## Abstract
Emergency departments (EDs) suffer overcrowding because staffing is planned
manually while demand varies strongly by hour, weekday and season.
MedQueue AI is a decision-support platform that (1) forecasts hourly
patient arrivals, (2) predicts individual waiting time with an uncertainty
range, (3) simulates patient flow (triage → waiting → treatment →
discharge, including patients leaving without being seen) with a
discrete-event simulation, (4) searches staffing/scheduling policies inside
that simulation with a cost-aware objective, and (5) presents queue state,
forecasts, bottleneck alerts and what-if controls on a real-time web
dashboard. On {m['dataset']['days']} days of calibrated synthetic data
({m['dataset']['n_patients']} patients), arrival-forecast MAE was
{fc['model_mae']:.2f} patients/hour vs {fc['baseline_mae']:.2f} for a
historical-average baseline; waiting-time MAE was {wt['model_mae_min']:.1f}
minutes. The recommended staffing ({best['doctors']} doctors,
{best['nurses']} nurses, {best['beds']} beds, policy: {best['policy']})
changed mean wait by {opt['mean_wait_change_pct_vs_baseline']:.1f}% vs the
baseline configuration in simulation. All numbers are from an actual run
(see RESULTS.md); none are fabricated.

**Clinical safety:** triage priority is determined by acuity and is never
overridden by ML. Optimisation applies to staffing and to ordering within
the same acuity level only, subject to staff approval.

## 1. Problem statement
ED overcrowding causes long waits, patients leaving without being seen
(LWBS), worse outcomes for time-critical conditions, and staff burnout.
First-come, first-served scheduling with fixed staffing ignores both
historical demand patterns and the current queue state, so resources are
overwhelmed at peak hours and under-used at quiet times.

## 2. Background
- **Demand forecasting:** ED arrivals follow strong hour-of-day and
  weekday patterns; gradient-boosted trees capture these non-linearities
  and lag effects well on tabular time-series features.
- **Waiting-time prediction:** waits depend on queue state (queue length,
  beds occupied, staff on duty) as much as on the patient; quantile
  regression gives an uncertainty range, which is more honest than a
  single number.
- **Discrete-event simulation (DES):** the standard tool for ED flow,
  because queues, priorities and resource constraints interact in ways
  closed-form queueing formulas (which assume simple distributions)
  cannot capture.
- **Optimisation in simulation:** candidate rosters are evaluated on
  identical arrival streams (common random numbers) so differences are
  due to the policy, not luck.

## 3. Dataset
Full MIMIC-IV-ED requires PhysioNet credentialing, CITI training and a
data use agreement; it was **not** used and is not claimed. The openly
available MIMIC-IV-ED demo (edstays file: {demo.get('n_patients','n/a')} subjects,
{demo.get('n_ed_stays','n/a')} ED stays, median length of stay
{demo.get('median_los_hours_demo','n/a')} h in the demo) was downloaded
without credentials and used only to calibrate the acuity mix (smoothed
50:50 with literature-typical defaults because the demo is small).
Training and simulation use calibrated synthetic data: non-homogeneous
Poisson arrivals with hour-of-day, weekday and seasonal multipliers plus
random surge days; acuity 1–5; lognormal treatment times by acuity;
exponential patience before LWBS. Waiting times are *queue-derived* from
the simulation, not drawn independently. A plug-in loader
(`load_mimic_ed`) accepts credentialed MIMIC-IV-ED CSVs later.

Synthetic dataset: {m['dataset']['days']} days,
{m['dataset']['n_patients']} patients
({m['dataset']['patients_per_day']:.1f}/day), baseline LWBS rate in the
generated history {100*m['dataset']['history_lwbs_rate']:.2f}%.

## 4. Methodology
### 4.1 Arrival forecasting
Features: hour, weekday, cyclical encodings, lag-1h/24h/168h arrivals,
trailing 24h mean (all shifted — no leakage). Model:
HistGradientBoostingRegressor. Baseline: historical mean for the same
hour-of-week. Strict time-based split (last 20% of hours as test).

### 4.2 Waiting-time prediction
Features: acuity, queue length at arrival, beds occupied, doctors/nurses/
beds on duty, hour, weekday, arrivals in the previous hour. Point model
plus 10th/90th-percentile quantile models for a prediction interval.
Time-based split; LWBS patients excluded (censored waits — a limitation).

### 4.3 Discrete-event simulation
Custom event-driven DES (heap-ordered events): arrival → nurse triage →
acuity-priority waiting queue → treatment requiring one doctor + one bed
→ discharge; LWBS when patience expires before treatment starts.
Invariants tested: no patient lost (treated + LWBS = total), acuity
priority respected, waits non-negative.

### 4.4 Optimisation
Grid search over doctors (7–11), nurses (5–8), beds (20/26/32) and
within-acuity policy (FCFS vs shortest-expected-service-first):
{opt['n_configurations_evaluated']} configurations × {len(opt['seeds'])}
seeds × {opt['evaluation_days_per_seed']} days, identical arrival streams.
Objective per patient: {opt['objective_formula']}.

### 4.5 Dashboard
FastAPI backend + dependency-free HTML/CSS/JS frontend (canvas charts, no
CDN): live simulated queue by acuity, beds/staff, next-12-hours forecast,
predicted wait by acuity with interval, bottleneck alerts, what-if sliders
that re-run the simulation, and the optimisation recommendation panel.

## 5. Results
See RESULTS.md for full tables and charts. Headlines:
- Arrival forecast MAE {fc['model_mae']:.2f} vs baseline
  {fc['baseline_mae']:.2f} patients/hour
  ({fc['mae_improvement_pct']:.1f}% improvement; if this were negative it
  would be reported as-is).
- Waiting-time MAE {wt['model_mae_min']:.1f} min (baseline
  {wt['baseline_mae_min']:.1f} min); interval coverage
  {100*wt['interval_10_90_coverage']:.1f}% vs 80% target.
- Baseline staffing mean/p90 wait {base['mean_wait_min']:.1f}/
  {base['p90_wait_min']:.1f} min, LWBS {100*base['lwbs_rate']:.2f}%;
  recommended {best['mean_wait_min']:.1f}/{best['p90_wait_min']:.1f} min,
  LWBS {100*best['lwbs_rate']:.2f}%, doctor utilisation
  {100*best['doctor_utilization']:.1f}%.

{_acuity_table(base, best)}

![Arrivals by hour](charts/arrivals_by_hour.png)
![Forecast vs actual](charts/forecast_vs_actual.png)
![Wait by acuity](charts/wait_by_acuity.png)
![Optimisation objective](charts/optimization_objective.png)

## 6. Limitations
- Synthetic data: patterns are plausible and demo-calibrated, but a real
  hospital's case-mix, staffing rules and discharge processes differ.
  Results demonstrate the method, not a deployable roster.
- The MIMIC-IV-ED demo is tiny (calibration only); no claim is made about
  performance on real MIMIC-IV-ED.
- LWBS waits are censored, so the wait model is trained on treated
  patients only and may under-predict waits in extreme congestion.
- Treatment is modelled as one doctor + one bed; real care involves
  labs, imaging, specialists and inpatient-bed blocking, none modelled.
- Staffing costs in the objective are illustrative units, not rupees from
  a specific hospital; the recommended roster moves if costs change.
- No clinical validation; decision support only, staff approval required.

## 7. Future work
Credentialed MIMIC-IV-ED (or a partner hospital's data) via the plug-in
loader; roster optimisation by hour of day rather than fixed staffing;
inpatient-bed blocking and discharge lounge modelling; fairness audits of
wait predictions across acuity/demographic groups; live EHR integration.

## 8. Viva Q&A
**Q: Why not train on MIMIC-IV-ED?**
A: Full access needs PhysioNet credentialing, CITI training and a DUA,
which I don't have. I used the open demo for calibration and
calibrated synthetic data for training, and built a loader for the real
CSVs. Claiming otherwise would be fabrication.

**Q: How do you prevent data leakage?**
A: Time-based splits everywhere; lag/rolling features are shifted so they
only use past hours; baselines are computed on the training period only.

**Q: Why gradient boosting?**
A: Tabular features with non-linear interactions (hour × weekday × recent
load); HistGradientBoosting is fast, handles missing values, and supports
quantile loss for prediction intervals.

**Q: Can ML override triage?**
A: No. The queue key sorts by acuity first, always. Policies only reorder
within the same acuity. This is enforced in code and covered by a test.

**Q: Why simulate instead of using queueing formulas?**
A: Priority queues with multiple resource types (nurses, doctors, beds),
LWBS abandonment and non-stationary arrivals violate M/M/c assumptions.
DES handles all of them and lets us test rosters safely.

**Q: How is the optimisation objective chosen?**
A: Mean wait + 0.5·p90 wait + 300·LWBS rate + staffing cost per patient,
so extra staff must earn their cost in reduced waiting/LWBS. Weights are
explicit in config and can be sensitivity-tested.

**Q: Are baseline and recommended compared fairly?**
A: Yes — identical arrival streams (common random numbers), multiple
seeds, metrics averaged; standard deviation of mean wait is reported in
the metrics JSON.

**Q: What does the prediction interval mean?**
A: Quantile models estimate the 10th and 90th percentiles of wait; about
80% of actual waits should fall inside. Observed coverage is reported
honestly in RESULTS.md.

**Q: Biggest weakness?**
A: Synthetic data and a simplified care process (no labs/imaging/inpatient
blocking). The pipeline is built so real data can replace synthetic data
without code changes to the models.

**Q: How would this deploy in a hospital?**
A: Read-only feed from the ED tracking system → forecast + wait
predictions on the dashboard → charge nurse reviews staffing
recommendations. No automated clinical decisions.
"""
