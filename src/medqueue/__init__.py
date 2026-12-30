"""MedQueue AI — patient-flow prediction and waiting-time optimisation.

Clinical-safety invariant (applies everywhere in this package):
triage priority is determined by acuity and is NEVER overridden by ML.
Optimisation applies only to staffing levels and to ordering *within* the
same acuity level, and any recommendation is subject to staff approval.
"""

__version__ = "1.0.0"
