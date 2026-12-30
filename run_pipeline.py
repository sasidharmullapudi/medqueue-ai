#!/usr/bin/env python3
"""One-command pipeline: data -> ML -> simulation optimisation -> charts,
metrics JSON, RESULTS.md and REPORT.md.

Usage:  python run_pipeline.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402

from medqueue.charts import make_charts  # noqa: E402
from medqueue.config import CONFIG  # noqa: E402
from medqueue.data import generate_dataset, load_mimic_demo  # noqa: E402
from medqueue.ml import train_arrival_forecast, train_wait_model  # noqa: E402
from medqueue.optimization import optimize  # noqa: E402
from medqueue.report import report_md, results_md  # noqa: E402


def main() -> dict:
    for d in ("data", "models", "results", "charts"):
        (ROOT / d).mkdir(exist_ok=True)

    print("[1/5] MIMIC-IV-ED demo calibration (open demo only) ...")
    demo = load_mimic_demo(ROOT / "data" / "mimic_demo")
    acuity_probs = demo.get("acuity_mix_used_smoothed") if demo else None
    print(f"      demo: {demo.get('n_patients', 'not present')} patients, "
          f"{demo.get('n_ed_stays', '-')} stays")

    print(f"[2/5] Generating {CONFIG.days} days of synthetic ED data ...")
    patients, hourly, history_summary = generate_dataset(
        acuity_probs=acuity_probs)
    patients.to_csv(ROOT / "data" / "synthetic_patients.csv", index=False)
    hourly.to_csv(ROOT / "data" / "hourly_arrivals.csv", index=False)
    patients.head(1000).to_csv(ROOT / "data" / "synthetic_patients_sample.csv",
                               index=False)
    print(f"      {len(patients)} patients "
          f"({len(patients)/CONFIG.days:.1f}/day), "
          f"history LWBS {100*history_summary['lwbs_rate']:.2f}%")

    print("[3/5] Training ML models (time-based splits) ...")
    arrival_model, fc_metrics, forecast_test = train_arrival_forecast(hourly)
    wait_models, wt_metrics = train_wait_model(patients)
    joblib.dump(arrival_model, ROOT / "models" / "arrival_forecast.joblib")
    joblib.dump(wait_models, ROOT / "models" / "wait_models.joblib")
    forecast_test.to_csv(ROOT / "results" / "forecast_test.csv", index=False)
    print(f"      forecast MAE {fc_metrics['model_mae']:.3f} vs baseline "
          f"{fc_metrics['baseline_mae']:.3f} patients/hour")
    print(f"      wait MAE {wt_metrics['model_mae_min']:.1f} min, interval "
          f"coverage {100*wt_metrics['interval_10_90_coverage']:.1f}%")

    print("[4/5] Optimising staffing/policy in simulation ...")
    opt = optimize(acuity_probs=acuity_probs)
    best, base = opt["recommended"], opt["baseline"]
    print(f"      baseline {base['doctors']}D/{base['nurses']}N/{base['beds']}B "
          f"mean wait {base['mean_wait_min']:.1f} min")
    print(f"      recommended {best['doctors']}D/{best['nurses']}N/"
          f"{best['beds']}B policy={best['policy']} "
          f"mean wait {best['mean_wait_min']:.1f} min")

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": CONFIG.seed,
        "mimic_demo": demo,
        "dataset": {
            "days": CONFIG.days,
            "n_patients": int(len(patients)),
            "patients_per_day": float(len(patients) / CONFIG.days),
            "history_lwbs_rate": history_summary["lwbs_rate"],
            "history_mean_wait_min": history_summary["mean_wait_min"],
        },
        "arrival_forecast": fc_metrics,
        "wait_prediction": wt_metrics,
        "optimization": opt,
    }

    print("[5/5] Charts + RESULTS.md + REPORT.md ...")
    metrics["charts"] = make_charts(hourly, forecast_test, opt, ROOT / "charts")
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str))
    (ROOT / "RESULTS.md").write_text(results_md(metrics))
    (ROOT / "REPORT.md").write_text(report_md(metrics))
    print("Done. See RESULTS.md / REPORT.md / results/metrics.json")
    return metrics


if __name__ == "__main__":
    main()
