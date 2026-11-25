"""Registry and shared helpers for the two added forecasting models.

Added models (both scored on the audit's identical product-origin rows):

* ``calendar_ensemble``: equal-weight average of ``xgb_calendar`` (the tabular XGBoost
  reference plus known-future target calendar and weekday-aligned history) and
  ``weekday_baseline`` (holiday-aware mean of the last four same-weekday sales).
* ``fm_calendar_ensemble``: the same average with two zero-shot, covariate-aware time
  series foundation models added: ``chronos2`` and ``tabpfn_ts``.

The components are written as their own prediction sets so every ensemble member can be
audited with the same paired inference as the paper's models.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import calendar_frame, day_name, load_new_models_config
from focused_audit.common import OUT, ROOT, file_sha256, model_dir, prediction_path, write_json

PREDICTION_KEYS = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
PREDICTION_COLUMNS = PREDICTION_KEYS + ["seed", "model", "y_true", "y_pred"]
COMPONENT_MODELS = ["weekday_baseline", "xgb_calendar", "chronos2", "tabpfn_ts"]
ENSEMBLE_MODELS = ["calendar_ensemble", "fm_calendar_ensemble"]
PAST_ONLY_COVARIATES = ("production", "delivery", "factory_issue")
KNOWN_FUTURE_COVARIATES = ("public_holiday", "eid_holiday", "days_from_eid")


def ensemble_spec(config: dict, name: str) -> tuple[list[str], np.ndarray]:
    spec = config["ensembles"][name]
    weights = np.asarray(spec["weights"], dtype=float)
    if len(weights) != len(spec["components"]) or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"Ensemble {name} needs one non-negative weight per component, summing to 1")
    return list(spec["components"]), weights


def package_versions(*names: str) -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def code_sha256(*modules: str) -> str:
    digest = hashlib.sha256()
    for module in modules:
        digest.update((ROOT / "src" / "focused_audit" / f"{module}.py").read_bytes())
    return digest.hexdigest()


def write_predictions(source: pd.DataFrame, prediction: np.ndarray, model: str, horizon: int, lag_window: int,
                      seed: int, manifest: dict) -> Path:
    """Write predictions in the paper's prediction-file contract plus per-split metrics."""
    out = source[PREDICTION_KEYS].copy()
    out["seed"] = seed
    out["model"] = model
    out["y_true"] = source["target"].astype(float).to_numpy() if "target" in source else source["y_true"].astype(float).to_numpy()
    out["y_pred"] = np.maximum(np.asarray(prediction, dtype=float), 0.0)
    if not np.isfinite(out["y_pred"]).all():
        raise ValueError(f"{model} produced non-finite predictions for H={horizon}, L={lag_window}, seed={seed}")
    path = prediction_path(model, horizon, lag_window, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[PREDICTION_COLUMNS].to_parquet(path, index=False)
    metrics = []
    for split, part in out.groupby("split"):
        error = part["y_true"] - part["y_pred"]
        metrics.append({"model": model, "horizon": horizon, "lag_window": lag_window, "seed": seed, "split": split,
                        "mae": float(error.abs().mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                        "observations": int(len(part))})
    directory = model_dir(model, horizon, lag_window, seed)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(directory / "metrics.csv", index=False)
    write_json(directory / "run_manifest.json", {"model": model, "horizon": horizon, "lag_window": lag_window,
                                                  "seed": seed, "prediction_path": str(path), **manifest})
    return path


def combine_predictions(frames: list[pd.DataFrame], weights: np.ndarray) -> pd.DataFrame:
    """Weighted mean of component predictions that must cover identical rows and labels."""
    if not frames:
        raise ValueError("No component predictions supplied")
    base = frames[0][PREDICTION_KEYS + ["y_true"]].sort_values(PREDICTION_KEYS, kind="mergesort").reset_index(drop=True)
    combined = np.zeros(len(base))
    for frame, weight in zip(frames, weights):
        ordered = frame.sort_values(PREDICTION_KEYS, kind="mergesort").reset_index(drop=True)
        if len(ordered) != len(base) or ordered.duplicated(PREDICTION_KEYS).any():
            raise ValueError("Component predictions must cover the same rows exactly once")
        if not ordered[PREDICTION_KEYS].equals(base[PREDICTION_KEYS]):
            raise ValueError("Component predictions cover different product-origin-target rows")
        if not np.allclose(ordered["y_true"].to_numpy(float), base["y_true"].to_numpy(float)):
            raise ValueError("Component predictions disagree on the realized target")
        combined += weight * ordered["y_pred"].to_numpy(float)
    out = base.copy()
    out["y_pred"] = combined
    return out


def panel_wide(panel: pd.DataFrame, nodes: list[str]) -> dict[str, pd.DataFrame]:
    wide = {}
    for operation in ("sales_order",) + PAST_ONLY_COVARIATES:
        table = panel.pivot(index="date", columns="node_id", values=operation).sort_index()
        table.index = pd.DatetimeIndex(table.index)
        wide[operation] = table[nodes].astype(float)
    return wide


def future_dates(origin: pd.Timestamp, max_horizon: int) -> pd.DatetimeIndex:
    """Dates origin, origin+1, ..., origin+max_horizon. Step index H is target origin+H."""
    return pd.date_range(origin, origin + pd.Timedelta(days=max_horizon), freq="D")


def chronos_inputs(wide: dict[str, pd.DataFrame], nodes: list[str], origin: pd.Timestamp, max_horizon: int,
                   config: dict) -> list[dict]:
    """One Chronos-2 task per product with history strictly before the origin."""
    history = wide["sales_order"].index[wide["sales_order"].index < origin]
    if len(history) == 0:
        raise ValueError(f"No history before origin {origin.date()}")
    future = future_dates(origin, max_horizon)
    past_calendar = calendar_frame(history, config)
    next_calendar = calendar_frame(future, config)
    tasks = []
    for node in nodes:
        past = {op: wide[op].loc[history, node].to_numpy(np.float32) for op in PAST_ONLY_COVARIATES}
        past["day_name"] = day_name(history)
        future_cov = {"day_name": day_name(future)}
        for column in KNOWN_FUTURE_COVARIATES:
            past[column] = past_calendar[column].to_numpy(np.float32)
            future_cov[column] = next_calendar[column].to_numpy(np.float32)
        tasks.append({"target": wide["sales_order"].loc[history, node].to_numpy(np.float32),
                      "past_covariates": past, "future_covariates": future_cov})
    return tasks


def tabpfn_frames(wide: dict[str, pd.DataFrame], nodes: list[str], origin: pd.Timestamp, max_horizon: int,
                  config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TabPFN-TS context/future frames; only known-future covariates are usable by TabPFN-TS."""
    history = wide["sales_order"].index[wide["sales_order"].index < origin]
    future = future_dates(origin, max_horizon)
    past_calendar = calendar_frame(history, config)[list(KNOWN_FUTURE_COVARIATES)]
    next_calendar = calendar_frame(future, config)[list(KNOWN_FUTURE_COVARIATES)]
    context, ahead = [], []
    for node in nodes:
        block = past_calendar.copy()
        block.insert(0, "target", wide["sales_order"].loc[history, node].to_numpy(float))
        block.insert(0, "timestamp", history)
        block.insert(0, "item_id", node)
        context.append(block.reset_index(drop=True))
        nxt = next_calendar.copy()
        nxt.insert(0, "timestamp", future)
        nxt.insert(0, "item_id", node)
        ahead.append(nxt.reset_index(drop=True))
    return pd.concat(context, ignore_index=True), pd.concat(ahead, ignore_index=True)


def foundation_cache_path(model: str, variant: str) -> Path:
    return OUT / "foundation_cache" / model / f"{variant}.parquet"


def holiday_calendar_sha256() -> str:
    return file_sha256(ROOT / load_new_models_config()["holiday_calendar"])
