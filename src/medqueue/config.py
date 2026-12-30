"""Central configuration for MedQueue AI.

All tunable assumptions live here so they can be explained (and challenged)
in one place during a viva, instead of being buried in the code.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class EDConfig:
    """Baseline emergency-department configuration."""

    days: int = 180                 # synthetic history length
    seed: int = 42
    # Mean arrivals per hour before hour/weekday/seasonal multipliers.
    # ~6.2/h average after multipliers -> roughly 150 patients/day,
    # a busy but plausible medium-size ED.
    base_rate_per_hour: float = 6.0
    # Baseline staffing (the "current practice" comparator).
    doctors: int = 8
    nurses: int = 6
    beds: int = 30
    # Mean treatment (doctor+bed) minutes by acuity 1 (most urgent) .. 5.
    service_mean_min: tuple = (95.0, 80.0, 58.0, 38.0, 24.0)
    # Mean patience before leaving without being seen, by acuity.
    # Acuity-1 patients effectively never leave; low-acuity patients do.
    patience_mean_min: tuple = (1200.0, 900.0, 650.0, 520.0, 420.0)
    triage_mean_min: float = 6.0
    # Default acuity mix; replaced by MIMIC-IV-ED demo mix when available.
    acuity_probs: tuple = (0.03, 0.18, 0.42, 0.25, 0.12)
    # Staffing cost units per day, used only for the optimisation objective.
    doctor_cost_day: float = 1500.0
    nurse_cost_day: float = 750.0
    bed_cost_day: float = 150.0


CONFIG = EDConfig()

# Relative arrival intensity by hour of day (00..23). Quiet overnight,
# building through the morning, peaking late morning to early evening.
HOUR_FACTORS = (
    0.45, 0.38, 0.33, 0.30, 0.32, 0.42, 0.58, 0.78,
    1.00, 1.18, 1.30, 1.38, 1.42, 1.40, 1.36, 1.32,
    1.28, 1.24, 1.18, 1.08, 0.98, 0.86, 0.72, 0.58,
)
# Monday is busiest; weekends slightly quieter for this synthetic ED.
WEEKDAY_FACTORS = (1.12, 1.06, 1.03, 1.02, 1.00, 0.94, 0.92)
