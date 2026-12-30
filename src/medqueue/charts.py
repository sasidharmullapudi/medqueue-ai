"""Result charts (matplotlib, saved as PNG; no external services)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def make_charts(hourly: pd.DataFrame, forecast_test: pd.DataFrame,
                optimization: dict, out_dir: str | Path) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made = []

    # 1. Average arrivals by hour of day
    hourly = hourly.copy()
    hourly["hour"] = hourly["timestamp"].dt.hour
    by_hour = hourly.groupby("hour")["arrivals"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(by_hour.index, by_hour.values, color="#2563eb")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean arrivals / hour")
    ax.set_title("Synthetic ED arrivals by hour of day (180 days)")
    fig.tight_layout(); fig.savefig(out / "arrivals_by_hour.png", dpi=150)
    plt.close(fig); made.append("arrivals_by_hour.png")

    # 2. Forecast vs actual, first 7 test days
    sample = forecast_test.head(24 * 7)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sample["timestamp"], sample["arrivals"], label="Actual", lw=1.2)
    ax.plot(sample["timestamp"], sample["model_pred"], label="Model", lw=1.2)
    ax.plot(sample["timestamp"], sample["baseline_pred"],
            label="Historical-average baseline", lw=1.0, ls="--")
    ax.set_ylabel("Arrivals / hour"); ax.legend()
    ax.set_title("Hourly arrival forecast vs actual (first 7 test days)")
    fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(out / "forecast_vs_actual.png", dpi=150)
    plt.close(fig); made.append("forecast_vs_actual.png")

    # 3. Mean wait by acuity: baseline vs recommended
    base, best = optimization["baseline"], optimization["recommended"]
    acuities = ["1", "2", "3", "4", "5"]
    x = range(len(acuities)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - w / 2 for i in x],
           [base["by_acuity"][a]["mean_wait_min"] for a in acuities],
           width=w, label="Baseline staffing, FCFS within acuity")
    ax.bar([i + w / 2 for i in x],
           [best["by_acuity"][a]["mean_wait_min"] for a in acuities],
           width=w, label="Recommended staffing/policy")
    ax.set_xticks(list(x)); ax.set_xticklabels([f"Acuity {a}" for a in acuities])
    ax.set_ylabel("Mean wait (minutes)"); ax.legend()
    ax.set_title("Mean waiting time by acuity: baseline vs recommended")
    fig.tight_layout(); fig.savefig(out / "wait_by_acuity.png", dpi=150)
    plt.close(fig); made.append("wait_by_acuity.png")

    # 4. Objective of top configurations
    top = optimization["top_5"]
    labels = [f"{c['doctors']}D/{c['nurses']}N/{c['beds']}B\n{c['policy']}"
              for c in top]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(labels, [c["objective"] for c in top], color="#0f766e")
    ax.axhline(base["objective"], color="#dc2626", ls="--",
               label="Baseline objective")
    ax.set_ylabel("Objective (lower is better)"); ax.legend()
    ax.set_title("Top 5 staffing/policy configurations by objective")
    fig.tight_layout(); fig.savefig(out / "optimization_objective.png", dpi=150)
    plt.close(fig); made.append("optimization_objective.png")
    return made
