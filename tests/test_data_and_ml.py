import numpy as np
import pandas as pd

from medqueue.data import generate_arrivals, generate_dataset, load_mimic_ed
from medqueue.ml import arrival_features, train_arrival_forecast, train_wait_model


def test_arrival_generation_patterns():
    rng = np.random.default_rng(1)
    arr, acu, hourly = generate_arrivals(days=30, rng=rng)
    assert len(arr) == len(acu) == hourly["arrivals"].sum()
    assert set(np.unique(acu)).issubset({1, 2, 3, 4, 5})
    assert (np.diff(arr) >= 0).all()  # sorted arrival stream
    # Daytime busier than overnight (the pattern the forecaster must learn).
    hourly["hour"] = hourly["timestamp"].dt.hour
    by_hour = hourly.groupby("hour")["arrivals"].mean()
    assert by_hour.loc[10:16].mean() > by_hour.loc[1:5].mean()


def test_dataset_waits_are_queue_derived_and_valid():
    patients, hourly, summary = generate_dataset(days=14, seed=3)
    treated = patients[patients["outcome"] == "treated"]
    assert len(treated) > 0
    assert (treated["wait_min"] >= 0).all()
    assert summary["n_treated"] + summary["n_lwbs"] == summary["n_patients"]


def test_arrival_features_no_leakage():
    _, hourly, _ = generate_dataset(days=14, seed=3)
    feats = arrival_features(hourly)
    # lag_1h must equal the previous hour's arrivals, never the current.
    # feats drops the first 168 rows (lag warm-up); lag_1h at row i must
    # equal arrivals at row i-1 of the original hourly series.
    raw = hourly.sort_values("timestamp")["arrivals"].values
    offset = len(raw) - len(feats)
    assert (feats["lag_1h"].values == raw[offset - 1:-1]).all()
    assert (feats["arrivals"].values == raw[offset:]).all()


def test_ml_pipelines_produce_finite_metrics():
    patients, hourly, _ = generate_dataset(days=40, seed=5)
    _, fc, test_out = train_arrival_forecast(hourly)
    assert np.isfinite(fc["model_mae"]) and np.isfinite(fc["baseline_mae"])
    assert len(test_out) == fc["test_hours"]
    _, wt = train_wait_model(patients)
    assert np.isfinite(wt["model_mae_min"])
    assert 0.0 <= wt["interval_10_90_coverage"] <= 1.0


def test_mimic_loader_roundtrip(tmp_path):
    # Loader must work on PhysioNet-layout CSVs (synthetic stand-ins here;
    # real full MIMIC-IV-ED requires credentialing and is not bundled).
    pd.DataFrame({
        "subject_id": [1, 2], "hadm_id": [10.0, 11.0], "stay_id": [100, 101],
        "intime": ["2150-01-01 08:00:00", "2150-01-01 09:00:00"],
        "outtime": ["2150-01-01 12:00:00", "2150-01-01 15:30:00"],
        "gender": ["F", "M"], "race": ["X", "Y"],
        "arrival_transport": ["WALK IN", "AMBULANCE"],
        "disposition": ["HOME", "ADMITTED"],
    }).to_csv(tmp_path / "edstays.csv", index=False)
    pd.DataFrame({
        "subject_id": [1, 2], "stay_id": [100, 101], "acuity": [3.0, 2.0],
        "chiefcomplaint": ["FEVER", "CHEST PAIN"],
    }).to_csv(tmp_path / "triage.csv", index=False)
    df = load_mimic_ed(tmp_path)
    assert len(df) == 2
    assert df["los_min"].tolist() == [240.0, 390.0]
    assert df["acuity"].tolist() == [3.0, 2.0]
