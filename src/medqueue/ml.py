"""Machine-learning models: arrival forecasting + waiting-time prediction.

Both use strict time-based splits (train on the past, test on the future)
so no future information leaks into training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


# ---------------------------------------------------------------- arrivals
def arrival_features(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.day_of_week
    df["doy_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.day_of_year / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.day_of_year / 365)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    # Lag/rolling features use only past hours (shifted) -> no leakage.
    df["lag_1h"] = df["arrivals"].shift(1)
    df["lag_24h"] = df["arrivals"].shift(24)
    df["lag_168h"] = df["arrivals"].shift(168)
    df["rolling_24h_mean"] = df["arrivals"].shift(1).rolling(24).mean()
    return df.dropna().reset_index(drop=True)


ARRIVAL_FEATURES = ["hour", "weekday", "doy_sin", "doy_cos", "hour_sin",
                    "hour_cos", "lag_1h", "lag_24h", "lag_168h",
                    "rolling_24h_mean"]


def train_arrival_forecast(hourly: pd.DataFrame, test_fraction: float = 0.2):
    df = arrival_features(hourly)
    split = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:split], df.iloc[split:]

    # Baseline: historical average for the same hour-of-week, train only.
    baseline_map = train.groupby(["weekday", "hour"])["arrivals"].mean()
    base_pred = np.array([baseline_map.get((w, h), train["arrivals"].mean())
                          for w, h in zip(test["weekday"], test["hour"])])

    # Hyperparameters are selected on a validation slice taken from the
    # END of the training period (never the test set), then refit on all
    # training data. Poisson counts are noisy, so heavily regularised
    # configurations are included in the search.
    candidates = [
        dict(loss="squared_error", max_iter=400, learning_rate=0.06,
             max_leaf_nodes=31, min_samples_leaf=20),
        dict(loss="poisson", max_iter=300, learning_rate=0.05,
             max_leaf_nodes=15, min_samples_leaf=40),
        dict(loss="poisson", max_iter=150, learning_rate=0.05,
             max_leaf_nodes=7, min_samples_leaf=60),
        dict(loss="squared_error", max_iter=150, learning_rate=0.05,
             max_leaf_nodes=7, min_samples_leaf=60, l2_regularization=1.0),
        dict(loss="absolute_error", max_iter=200, learning_rate=0.05,
             max_leaf_nodes=15, min_samples_leaf=40),
    ]
    v_split = int(len(train) * 0.8)
    sub_train, val = train.iloc[:v_split], train.iloc[v_split:]
    scored = []
    for cfg in candidates:
        m = HistGradientBoostingRegressor(random_state=42, **cfg)
        m.fit(sub_train[ARRIVAL_FEATURES], sub_train["arrivals"])
        val_mae = mean_absolute_error(
            val["arrivals"],
            np.clip(m.predict(val[ARRIVAL_FEATURES]), 0, None))
        scored.append((float(val_mae), cfg))
    scored.sort(key=lambda x: x[0])
    best_val_mae, best_cfg = scored[0]
    model = HistGradientBoostingRegressor(random_state=42, **best_cfg)
    model.fit(train[ARRIVAL_FEATURES], train["arrivals"])
    pred = np.clip(model.predict(test[ARRIVAL_FEATURES]), 0, None)

    metrics = {
        "train_hours": int(len(train)), "test_hours": int(len(test)),
        "test_start": str(test["timestamp"].iloc[0]),
        "baseline_mae": float(mean_absolute_error(test["arrivals"], base_pred)),
        "baseline_rmse": _rmse(test["arrivals"], base_pred),
        "model_mae": float(mean_absolute_error(test["arrivals"], pred)),
        "model_rmse": _rmse(test["arrivals"], pred),
        "mean_hourly_arrivals_test": float(test["arrivals"].mean()),
        "selected_config": {k: str(v) for k, v in best_cfg.items()},
        "validation_mae": best_val_mae,
    }
    metrics["mae_improvement_pct"] = float(
        100 * (metrics["baseline_mae"] - metrics["model_mae"])
        / metrics["baseline_mae"])
    test_out = test[["timestamp", "arrivals"]].copy()
    test_out["baseline_pred"] = base_pred
    test_out["model_pred"] = pred
    return model, metrics, test_out


# ------------------------------------------------------------------- waits
WAIT_FEATURES = ["acuity", "queue_at_arrival", "beds_occupied_at_arrival",
                 "doctors_on", "nurses_on", "beds_total", "hour", "weekday",
                 "arrivals_prev_hour"]


def train_wait_model(patients: pd.DataFrame, test_fraction: float = 0.2):
    """Predict waiting time (minutes) + 10-90% prediction interval.

    Only treated patients have an observed wait; LWBS patients are excluded
    from training (their wait is censored) — noted as a limitation.
    """
    df = patients[patients["outcome"] == "treated"].copy()
    df = df.sort_values("arrival_time")
    split = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:split], df.iloc[split:]

    # Baseline: mean wait for the same acuity in the training period.
    acuity_mean = train.groupby("acuity")["wait_min"].mean()
    base_pred = test["acuity"].map(acuity_mean).values

    def _fit(loss, alpha=None):
        kw = dict(max_iter=500, learning_rate=0.06, max_leaf_nodes=31,
                  min_samples_leaf=30, random_state=42, loss=loss)
        if alpha is not None:
            kw["quantile"] = alpha
        m = HistGradientBoostingRegressor(**kw)
        m.fit(train[WAIT_FEATURES], train["wait_min"])
        return m

    model = _fit("squared_error")
    lo_model = _fit("quantile", 0.10)
    hi_model = _fit("quantile", 0.90)
    pred = np.clip(model.predict(test[WAIT_FEATURES]), 0, None)
    lo = np.clip(lo_model.predict(test[WAIT_FEATURES]), 0, None)
    hi = np.maximum(lo, np.clip(hi_model.predict(test[WAIT_FEATURES]), 0, None))
    covered = ((test["wait_min"].values >= lo)
               & (test["wait_min"].values <= hi)).mean()

    by_acuity = {}
    for a in range(1, 6):
        mask = test["acuity"].values == a
        if mask.sum():
            by_acuity[str(a)] = {
                "n_test": int(mask.sum()),
                "mae_min": float(mean_absolute_error(
                    test["wait_min"].values[mask], pred[mask])),
                "mean_actual_wait_min": float(test["wait_min"].values[mask].mean()),
            }
    metrics = {
        "train_patients": int(len(train)), "test_patients": int(len(test)),
        "test_start": str(test["arrival_time"].iloc[0]),
        "baseline_mae_min": float(mean_absolute_error(test["wait_min"], base_pred)),
        "model_mae_min": float(mean_absolute_error(test["wait_min"], pred)),
        "model_rmse_min": _rmse(test["wait_min"], pred),
        "mean_actual_wait_test_min": float(test["wait_min"].mean()),
        "interval_10_90_coverage": float(covered),
        "interval_mean_width_min": float(np.mean(hi - lo)),
        "by_acuity": by_acuity,
    }
    models = {"point": model, "lo": lo_model, "hi": hi_model}
    return models, metrics


def predict_wait(models: dict, features: dict) -> dict:
    """Single-patient wait prediction with uncertainty range."""
    x = pd.DataFrame([{k: features.get(k, 0) for k in WAIT_FEATURES}])
    point = float(max(0.0, models["point"].predict(x)[0]))
    lo = float(max(0.0, models["lo"].predict(x)[0]))
    hi = float(max(lo, models["hi"].predict(x)[0]))
    return {"predicted_wait_min": round(point, 1),
            "interval_10_90_min": [round(lo, 1), round(hi, 1)]}
