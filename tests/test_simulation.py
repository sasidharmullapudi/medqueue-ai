import numpy as np
import pytest

from medqueue.data import generate_arrivals
from medqueue.optimization import evaluate, objective, what_if
from medqueue.simulation import Patient, make_patients, simulate


def _stream(days=3, seed=11):
    rng = np.random.default_rng(seed)
    arr, acu, _ = generate_arrivals(days, rng)
    return make_patients(arr, acu, rng)


def test_no_patient_lost_and_waits_nonnegative():
    result = simulate(_stream(), doctors=8, nurses=6, beds=30)
    s = result.summary()
    assert s["n_treated"] + s["n_lwbs"] == s["n_patients"]
    for p in result.patients:
        assert p.outcome in ("treated", "lwbs")
        if p.outcome == "treated":
            assert p.treatment_start >= p.arrival_min
            assert p.departure_min >= p.treatment_start


def test_acuity_priority_never_overridden():
    # One doctor/bed/nurse. A low-acuity patient arrives first and starts
    # treatment; while they are treated, acuity-5 then acuity-1 arrive.
    # When the doctor frees up, acuity-1 MUST go before acuity-5 under
    # every policy, including shortest-service.
    def make():
        return [
            Patient(0, 0, 3, service_min=60, patience_min=1000, triage_min=1),
            Patient(1, 5, 5, service_min=5, patience_min=1000, triage_min=1),
            Patient(2, 6, 1, service_min=50, patience_min=1000, triage_min=1),
        ]
    for policy in ("fcfs", "shortest_service"):
        result = simulate(make(), doctors=1, nurses=3, beds=3, policy=policy)
        starts = {p.pid: p.treatment_start for p in result.patients}
        assert starts[2] < starts[1], f"acuity violated under {policy}"


def test_more_doctors_does_not_increase_mean_wait():
    stream = _stream(days=5)
    few = simulate(stream, doctors=6, nurses=6, beds=30).summary()
    many = simulate(stream, doctors=11, nurses=6, beds=30).summary()
    assert many["mean_wait_min"] <= few["mean_wait_min"] + 1e-9
    assert many["lwbs_rate"] <= few["lwbs_rate"] + 1e-9


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        simulate(_stream(days=1), doctors=0, nurses=6, beds=30)
    with pytest.raises(ValueError):
        simulate(_stream(days=1), doctors=8, nurses=6, beds=30,
                 policy="ml_overrides_acuity")


def test_objective_penalises_lwbs_and_staff_cost():
    base = {"doctors": 8, "nurses": 6, "beds": 30, "n_patients": 1000,
            "mean_wait_min": 30.0, "p90_wait_min": 80.0, "lwbs_rate": 0.05}
    worse_lwbs = {**base, "lwbs_rate": 0.20}
    more_staff = {**base, "doctors": 12}
    assert objective(worse_lwbs, days=7) > objective(base, days=7)
    assert objective(more_staff, days=7) > objective(base, days=7)


def test_what_if_surge_increases_wait():
    calm = what_if(8, 6, 30, surge=0.8, days=3)
    surge = what_if(8, 6, 30, surge=1.8, days=3)
    assert surge["mean_wait_min"] > calm["mean_wait_min"]


def test_evaluate_aggregates_seeds():
    streams = [_stream(days=2, seed=s) for s in (1, 2)]
    agg = evaluate(8, 6, 30, "fcfs", streams, days=2)
    assert agg["n_patients_per_run"] > 0
    assert set(agg["by_acuity"]) == {"1", "2", "3", "4", "5"}
