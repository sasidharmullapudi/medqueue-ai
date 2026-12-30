"""Synthetic ED data generation + MIMIC-IV-ED (demo / full) loading.

Dataset honesty:
* Full MIMIC-IV-ED requires PhysioNet credentialing, CITI training and a
  data use agreement. This project does NOT use it and does not claim to.
* The openly downloadable MIMIC-IV-ED *demo* (100 patients, 222 ED stays)
  is used only to calibrate the acuity mix and to sanity-check length of
  stay. It is far too small to train on.
* Training/simulation therefore use calibrated synthetic data, generated
  here with a non-homogeneous Poisson arrival process.
* `load_mimic_ed()` is a plug-in loader: if credentialed access is later
  approved, point it at the real CSVs and the same pipeline can use them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG, EDConfig, HOUR_FACTORS, WEEKDAY_FACTORS
from .simulation import make_patients, patients_to_frame, simulate

START = pd.Timestamp("2026-01-05")  # a Monday


def hourly_rate(ts: pd.Timestamp, config: EDConfig = CONFIG,
                surge: float = 1.0) -> float:
    """Expected arrivals in the hour starting at `ts` (NHPP intensity)."""
    seasonal = 1.0 + 0.12 * np.sin(2 * np.pi * (ts.day_of_year - 30) / 365.0)
    return (config.base_rate_per_hour * HOUR_FACTORS[ts.hour]
            * WEEKDAY_FACTORS[ts.weekday()] * seasonal * surge)


def generate_arrivals(days: int, rng: np.random.Generator,
                      config: EDConfig = CONFIG,
                      acuity_probs=None, surge_multiplier: float = 1.0,
                      start: pd.Timestamp = START):
    """Non-homogeneous Poisson arrivals, hour by hour.

    Returns (arrival_minutes_from_start, acuities, hourly_counts_frame).
    Random 'surge days' (about 6% of days, x1.35-1.6) model flu waves,
    major incidents and other demand shocks.
    """
    probs = np.array(acuity_probs if acuity_probs is not None
                     else config.acuity_probs, dtype=float)
    probs = probs / probs.sum()
    arrival_min, acuities, hourly = [], [], []
    for day in range(days):
        date = start + pd.Timedelta(days=day)
        surge_day = rng.uniform(1.35, 1.6) if rng.random() < 0.06 else 1.0
        for hour in range(24):
            ts = date + pd.Timedelta(hours=hour)
            lam = hourly_rate(ts, config, surge_day * surge_multiplier)
            n = int(rng.poisson(lam))
            hourly.append({"timestamp": ts, "arrivals": n,
                           "expected_rate": round(lam, 3),
                           "surge_day": surge_day > 1.0})
            for _ in range(n):
                arrival_min.append(day * 1440 + hour * 60 + rng.uniform(0, 60))
                acuities.append(int(rng.choice([1, 2, 3, 4, 5], p=probs)))
    order = np.argsort(arrival_min)
    return (np.array(arrival_min)[order], np.array(acuities)[order],
            pd.DataFrame(hourly))


def generate_dataset(days: int = CONFIG.days, seed: int = CONFIG.seed,
                     acuity_probs=None, config: EDConfig = CONFIG):
    """Generate arrivals, then derive waiting times from the DES queue
    (waits are queue-derived, not drawn independently — that is what makes
    the waiting-time prediction task learnable and realistic)."""
    rng = np.random.default_rng(seed)
    arr_min, acuities, hourly = generate_arrivals(days, rng, config, acuity_probs)
    patients = make_patients(arr_min, acuities, rng, config)
    result = simulate(patients, config.doctors, config.nurses, config.beds,
                      policy="fcfs")
    frame = patients_to_frame(result, START)
    # Arrivals in the previous hour: a legitimate, leakage-free feature.
    counts = hourly.set_index("timestamp")["arrivals"]
    frame["arrivals_prev_hour"] = [
        int(counts.get(t.floor("h") - pd.Timedelta(hours=1), 0))
        for t in frame["arrival_time"]]
    return frame, hourly, result.summary()


def load_mimic_demo(demo_dir: str | Path) -> dict:
    """Summarise the open MIMIC-IV-ED demo; return calibration stats.

    Returns {} if the demo files are not present (pipeline still runs on
    default assumptions, and says so in the metrics file).
    """
    demo_dir = Path(demo_dir)
    edstays, triage = demo_dir / "edstays.csv.gz", demo_dir / "triage.csv.gz"
    if not (edstays.exists() and triage.exists()):
        return {}
    stays = pd.read_csv(edstays, parse_dates=["intime", "outtime"])
    tri = pd.read_csv(triage)
    acuity = tri["acuity"].dropna()
    mix = acuity.value_counts(normalize=True).reindex([1, 2, 3, 4, 5]).fillna(0)
    # Smooth toward the default mix: 222 stays is a small calibration sample.
    default = np.array(CONFIG.acuity_probs)
    smoothed = 0.5 * mix.values + 0.5 * default
    smoothed = smoothed / smoothed.sum()
    los_h = (stays["outtime"] - stays["intime"]).dt.total_seconds() / 3600
    return {
        "source": "MIMIC-IV-ED demo v2.2 (open, PhysioNet) — calibration only",
        "n_patients": int(stays["subject_id"].nunique()),
        "n_ed_stays": int(len(stays)),
        "acuity_mix_demo": {str(int(k)): round(float(v), 4)
                            for k, v in mix.items()},
        "acuity_mix_used_smoothed": [round(float(x), 4) for x in smoothed],
        "median_los_hours_demo": round(float(los_h.median()), 2),
        "dispositions": stays["disposition"].value_counts().to_dict(),
    }


def load_mimic_ed(ed_dir: str | Path) -> pd.DataFrame:
    """Plug-in loader for credentialed full MIMIC-IV-ED CSVs.

    Expects `edstays.csv(.gz)` and `triage.csv(.gz)` in `ed_dir` (the
    layout PhysioNet distributes). Returns one row per ED stay joined
    with triage acuity. NOT used unless the user supplies the files —
    full MIMIC-IV-ED requires credentialing and a data use agreement.
    """
    ed_dir = Path(ed_dir)

    def _read(name):
        for suffix in (".csv.gz", ".csv"):
            p = ed_dir / f"{name}{suffix}"
            if p.exists():
                return pd.read_csv(p)
        raise FileNotFoundError(f"{name}.csv(.gz) not found in {ed_dir}")

    stays = _read("edstays")
    triage = _read("triage")[["stay_id", "acuity", "chiefcomplaint"]]
    df = stays.merge(triage, on="stay_id", how="left")
    df["intime"] = pd.to_datetime(df["intime"])
    df["outtime"] = pd.to_datetime(df["outtime"])
    df["los_min"] = (df["outtime"] - df["intime"]).dt.total_seconds() / 60
    return df.sort_values("intime").reset_index(drop=True)


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(load_mimic_demo("data/mimic_demo"), indent=2))
