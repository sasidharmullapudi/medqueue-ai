"""Discrete-event simulation (DES) of ED patient flow.

Flow: arrival -> triage (nurse) -> waiting -> treatment (doctor + bed)
-> discharge. Patients whose wait for treatment exceeds their patience
leave without being seen (LWBS).

CLINICAL SAFETY: the treatment queue is always ordered first by acuity
(1 = most urgent). A scheduling *policy* may only change ordering WITHIN
the same acuity level. No policy in this file can let a lower-acuity
patient overtake a higher-acuity patient who is already waiting.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CONFIG, EDConfig

POLICIES = ("fcfs", "shortest_service")


@dataclass
class Patient:
    pid: int
    arrival_min: float          # minutes from simulation start
    acuity: int                 # 1 (most urgent) .. 5
    service_min: float          # treatment time needed
    patience_min: float         # max wait for treatment before LWBS
    triage_min: float = 6.0
    boarding_min: float = 90.0  # bed held after doctor finishes (observation/boarding)
    # Filled in by the simulation:
    triage_start: float | None = None
    treatment_start: float | None = None
    departure_min: float | None = None
    outcome: str = "waiting"    # treated | lwbs
    queue_at_arrival: int = 0
    beds_occupied_at_arrival: int = 0


@dataclass
class SimResult:
    patients: list[Patient]
    doctors: int
    nurses: int
    beds: int
    policy: str
    horizon_min: float
    doctor_busy_min: float = 0.0
    nurse_busy_min: float = 0.0
    bed_busy_min: float = 0.0

    def summary(self) -> dict:
        """Aggregate metrics, overall and by acuity."""
        treated = [p for p in self.patients if p.outcome == "treated"]
        lwbs = [p for p in self.patients if p.outcome == "lwbs"]
        waits = np.array([p.treatment_start - p.arrival_min for p in treated])
        by_acuity = {}
        for a in range(1, 6):
            w = [p.treatment_start - p.arrival_min for p in treated if p.acuity == a]
            n_a = sum(1 for p in self.patients if p.acuity == a)
            lw_a = sum(1 for p in lwbs if p.acuity == a)
            by_acuity[str(a)] = {
                "n": int(n_a),
                "mean_wait_min": float(np.mean(w)) if w else None,
                "p90_wait_min": float(np.percentile(w, 90)) if w else None,
                "lwbs_rate": float(lw_a / n_a) if n_a else 0.0,
            }
        horizon = max(self.horizon_min, 1.0)
        return {
            "n_patients": len(self.patients),
            "n_treated": len(treated),
            "n_lwbs": len(lwbs),
            "lwbs_rate": float(len(lwbs) / len(self.patients)) if self.patients else 0.0,
            "mean_wait_min": float(np.mean(waits)) if len(waits) else None,
            "median_wait_min": float(np.median(waits)) if len(waits) else None,
            "p90_wait_min": float(np.percentile(waits, 90)) if len(waits) else None,
            "doctor_utilization": float(self.doctor_busy_min / (self.doctors * horizon)),
            "nurse_utilization": float(self.nurse_busy_min / (self.nurses * horizon)),
            "bed_utilization": float(self.bed_busy_min / (self.beds * horizon)),
            "by_acuity": by_acuity,
            "doctors": self.doctors, "nurses": self.nurses,
            "beds": self.beds, "policy": self.policy,
        }


def _queue_key(p: Patient, policy: str):
    """Ordering key. Acuity ALWAYS dominates; policy breaks ties only
    within the same acuity level (clinical-safety invariant)."""
    if policy == "shortest_service":
        return (p.acuity, p.service_min, p.arrival_min)
    return (p.acuity, p.arrival_min, p.pid)  # fcfs within acuity


def simulate(patients_in: list[Patient], doctors: int, nurses: int, beds: int,
             policy: str = "fcfs") -> SimResult:
    """Run the DES until every patient is treated or has left (drain).

    The input list is copied so the same arrival stream can be replayed
    under different staffing/policy settings (common random numbers),
    which makes policy comparisons fair.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")
    if min(doctors, nurses, beds) < 1:
        raise ValueError("doctors, nurses and beds must all be >= 1")

    patients = [Patient(**{k: getattr(p, k) for k in
                            ("pid", "arrival_min", "acuity", "service_min",
                             "patience_min", "triage_min", "boarding_min")})
                for p in patients_in]
    by_pid = {p.pid: p for p in patients}

    events: list[tuple] = []
    counter = itertools.count()
    for p in patients:
        heapq.heappush(events, (p.arrival_min, next(counter), "arrival", p.pid))

    free_nurses, free_doctors, free_beds = nurses, doctors, beds
    triage_queue: list[Patient] = []
    treatment_queue: list[Patient] = []
    result = SimResult(patients, doctors, nurses, beds, policy, horizon_min=0.0)
    now = 0.0

    def start_triage():
        nonlocal free_nurses
        while free_nurses > 0 and triage_queue:
            # Triage itself is also acuity-ordered.
            triage_queue.sort(key=lambda p: (p.acuity, p.arrival_min))
            p = triage_queue.pop(0)
            free_nurses -= 1
            p.triage_start = now
            result.nurse_busy_min += p.triage_min
            heapq.heappush(events, (now + p.triage_min, next(counter),
                                    "triage_end", p.pid))

    def start_treatment():
        nonlocal free_doctors, free_beds, free_nurses
        while (free_doctors > 0 and free_beds > 0 and free_nurses > 0
               and treatment_queue):
            treatment_queue.sort(key=lambda p: _queue_key(p, policy))
            p = treatment_queue[0]
            # Patience check: if they have already waited too long, they
            # leave instead of starting treatment.
            if now - p.arrival_min > p.patience_min:
                treatment_queue.pop(0)
                p.outcome = "lwbs"
                p.departure_min = p.arrival_min + p.patience_min
                continue
            treatment_queue.pop(0)
            free_doctors -= 1
            free_beds -= 1
            free_nurses -= 1
            p.treatment_start = now
            # Nurse supports the first part of treatment, then is released
            # while doctor+bed continue; bed is held for boarding after
            # the doctor finishes. This makes all three resources bind.
            nurse_min = min(35.0, 0.5 * p.service_min)
            result.doctor_busy_min += p.service_min
            result.nurse_busy_min += nurse_min
            result.bed_busy_min += p.service_min + p.boarding_min
            heapq.heappush(events, (now + nurse_min, next(counter),
                                    "nurse_end", p.pid))
            heapq.heappush(events, (now + p.service_min, next(counter),
                                    "treatment_end", p.pid))

    while events:
        now, _, kind, pid = heapq.heappop(events)
        p = by_pid[pid]
        if kind == "arrival":
            p.queue_at_arrival = len(treatment_queue)
            p.beds_occupied_at_arrival = beds - free_beds
            triage_queue.append(p)
            start_triage()
        elif kind == "triage_end":
            free_nurses += 1
            # A patient can also give up during/just after triage.
            if now - p.arrival_min > p.patience_min:
                p.outcome = "lwbs"
                p.departure_min = p.arrival_min + p.patience_min
            else:
                treatment_queue.append(p)
                start_treatment()
            start_triage()
        elif kind == "nurse_end":
            free_nurses += 1
            start_triage()
            start_treatment()
        elif kind == "treatment_end":
            free_doctors += 1
            p.outcome = "treated"
            # Bed remains occupied during observation/boarding.
            heapq.heappush(events, (now + p.boarding_min, next(counter),
                                    "bed_end", p.pid))
            start_treatment()
        elif kind == "bed_end":
            free_beds += 1
            p.departure_min = now
            start_treatment()
        result.horizon_min = max(result.horizon_min, now)

    # Anyone still queued after the last event has, by definition, waited
    # beyond the drain horizon; resolve them as LWBS at patience expiry so
    # no patient is ever "lost" (treated + lwbs == total invariant).
    for p in treatment_queue + triage_queue:
        if p.outcome == "waiting":
            p.outcome = "lwbs"
            p.departure_min = p.arrival_min + p.patience_min
    return result


def make_patients(arrival_minutes: np.ndarray, acuities: np.ndarray,
                  rng: np.random.Generator,
                  config: EDConfig = CONFIG) -> list[Patient]:
    """Attach service/patience/triage times to an arrival stream."""
    patients = []
    for i, (t, a) in enumerate(zip(arrival_minutes, acuities)):
        a = int(a)
        # Lognormal service times: right-skewed, as real treatment times are.
        mean = config.service_mean_min[a - 1]
        service = float(rng.lognormal(mean=np.log(mean) - 0.18, sigma=0.6))
        patience = float(rng.exponential(config.patience_mean_min[a - 1]))
        triage = float(max(2.0, rng.normal(config.triage_mean_min, 1.5)))
        boarding = float(rng.lognormal(mean=np.log(90.0) - 0.245, sigma=0.7))
        patients.append(Patient(i, float(t), a, service, patience, triage,
                                boarding))
    return patients


def patients_to_frame(result: SimResult, start: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for p in result.patients:
        arrival = start + pd.Timedelta(minutes=p.arrival_min)
        rows.append({
            "patient_id": p.pid,
            "arrival_time": arrival,
            "hour": arrival.hour,
            "weekday": arrival.weekday(),
            "acuity": p.acuity,
            "queue_at_arrival": p.queue_at_arrival,
            "beds_occupied_at_arrival": p.beds_occupied_at_arrival,
            "doctors_on": result.doctors,
            "nurses_on": result.nurses,
            "beds_total": result.beds,
            "service_min": round(p.service_min, 2),
            "wait_min": (round(p.treatment_start - p.arrival_min, 2)
                         if p.treatment_start is not None else np.nan),
            "los_min": round(p.departure_min - p.arrival_min, 2),
            "outcome": p.outcome,
        })
    return pd.DataFrame(rows)
