"""Staffing / scheduling-policy optimisation inside the simulation.

Searches doctor/nurse/bed combinations and within-acuity scheduling
policies. Objective (lower is better), per patient:

    mean_wait + 0.5 * p90_wait + 300 * LWBS_rate + staffing_cost_per_patient

so a configuration only wins if its waiting-time benefit justifies its
staffing cost. Baseline and candidates are evaluated on IDENTICAL arrival
streams (common random numbers) across multiple seeds.

CLINICAL SAFETY: policies differ only in ordering within the same acuity
level. Acuity priority is never overridden (see simulation._queue_key).
Recommendations are decision support, subject to staff approval.
"""
from __future__ import annotations

import itertools

import numpy as np

from .config import CONFIG, EDConfig
from .data import generate_arrivals
from .simulation import make_patients, simulate


def objective(summary: dict, days: float, config: EDConfig = CONFIG) -> float:
    staff_cost = (summary["doctors"] * config.doctor_cost_day
                  + summary["nurses"] * config.nurse_cost_day
                  + summary["beds"] * config.bed_cost_day) * days
    cost_per_patient = staff_cost / max(summary["n_patients"], 1)
    return float(summary["mean_wait_min"] + 0.5 * summary["p90_wait_min"]
                 + 300 * summary["lwbs_rate"] + cost_per_patient)


def _streams(days: int, seeds, acuity_probs, config, surge=1.0):
    streams = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        arr, acu, _ = generate_arrivals(days, rng, config, acuity_probs,
                                        surge_multiplier=surge)
        streams.append(make_patients(arr, acu, rng, config))
    return streams


def evaluate(doctors, nurses, beds, policy, streams, days, config=CONFIG):
    """Mean metrics across seeds for one configuration."""
    summaries = [simulate(s, doctors, nurses, beds, policy).summary()
                 for s in streams]
    agg = {
        "doctors": doctors, "nurses": nurses, "beds": beds, "policy": policy,
        "mean_wait_min": float(np.mean([s["mean_wait_min"] for s in summaries])),
        "mean_wait_std": float(np.std([s["mean_wait_min"] for s in summaries])),
        "p90_wait_min": float(np.mean([s["p90_wait_min"] for s in summaries])),
        "lwbs_rate": float(np.mean([s["lwbs_rate"] for s in summaries])),
        "doctor_utilization": float(np.mean(
            [s["doctor_utilization"] for s in summaries])),
        "nurse_utilization": float(np.mean(
            [s["nurse_utilization"] for s in summaries])),
        "bed_utilization": float(np.mean(
            [s["bed_utilization"] for s in summaries])),
        "n_patients_per_run": float(np.mean(
            [s["n_patients"] for s in summaries])),
    }
    # Objective uses a representative summary (n_patients = per-run mean).
    agg["objective"] = objective(
        {**agg, "n_patients": agg["n_patients_per_run"]}, days, config)
    by_acuity = {}
    for a in map(str, range(1, 6)):
        by_acuity[a] = {
            "mean_wait_min": float(np.mean(
                [s["by_acuity"][a]["mean_wait_min"] or 0 for s in summaries])),
            "p90_wait_min": float(np.mean(
                [s["by_acuity"][a]["p90_wait_min"] or 0 for s in summaries])),
            "lwbs_rate": float(np.mean(
                [s["by_acuity"][a]["lwbs_rate"] for s in summaries])),
        }
    agg["by_acuity"] = by_acuity
    return agg


def optimize(days: int = 7, seeds=(101, 202, 303, 404, 505),
             acuity_probs=None, config: EDConfig = CONFIG) -> dict:
    streams = _streams(days, seeds, acuity_probs, config)
    baseline = evaluate(config.doctors, config.nurses, config.beds,
                        "fcfs", streams, days, config)
    candidates = []
    for doctors, nurses, beds, policy in itertools.product(
            (7, 8, 9, 10, 11), (5, 6, 7, 8), (20, 26, 32),
            ("fcfs", "shortest_service")):
        candidates.append(evaluate(doctors, nurses, beds, policy,
                                   streams, days, config))
    candidates.sort(key=lambda c: c["objective"])
    best = candidates[0]
    return {
        "evaluation_days_per_seed": days,
        "seeds": list(seeds),
        "objective_formula": ("mean_wait + 0.5*p90_wait + 300*LWBS_rate "
                              "+ staffing_cost_per_patient"),
        "baseline": baseline,
        "recommended": best,
        "top_5": candidates[:5],
        "n_configurations_evaluated": len(candidates),
        "mean_wait_change_pct_vs_baseline": float(
            100 * (best["mean_wait_min"] - baseline["mean_wait_min"])
            / baseline["mean_wait_min"]),
    }


def what_if(doctors, nurses, beds, surge=1.0, days=3, seed=777,
            acuity_probs=None, config: EDConfig = CONFIG) -> dict:
    """Single what-if simulation for the dashboard sliders."""
    streams = _streams(days, (seed,), acuity_probs, config, surge=surge)
    return evaluate(doctors, nurses, beds, "fcfs", streams, days, config)
