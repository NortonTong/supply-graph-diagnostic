from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from focused_audit.common import (Config, KEY_COLUMNS, OUT, config_fingerprint, feature_path, file_sha256,
                                  load_manifest, model_dir, prediction_frame,
                                  prediction_path, write_json)


def require_xgboost():
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("Install requirements-audit.txt before running XGBoost tasks") from exc
    return XGBRegressor


def load_data(horizon: int, lag_window: int) -> tuple[pd.DataFrame, dict]:
    path = feature_path(horizon, lag_window)
    if not path.exists(): raise FileNotFoundError(f"Missing feature store: {path}")
    return pd.read_parquet(path), load_manifest(horizon, lag_window)


def columns_for(manifest: dict, variant: str) -> list[str]:
    groups = manifest["feature_groups"]
    columns = groups["own_history"] + groups["calendar"] + groups["metadata"]
    if variant in {"xgb_static_graph", "xgb_neighbor_graph"} or variant.startswith("xgb_control_"):
        columns += groups["static_graph"]
    if variant == "xgb_neighbor_graph" or variant.startswith("xgb_control_"):
        columns += groups["neighbor_graph"]
    return columns


def matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = sorted(set(columns) - set(frame.columns))
    if missing: raise KeyError(f"Missing model features: {missing}")
    return frame[columns].astype(float)


def parameter_grid(config: Config) -> Iterable[dict]:
    keys = tuple(config.xgb_search)
    for values in itertools.product(*(config.xgb_search[key] for key in keys)):
        yield dict(zip(keys, values))


def tuning_path(horizon: int, lag_window: int, seed: int) -> Path:
    return OUT / "tuning" / f"xgb_tabular_h{horizon}_l{lag_window}_seed{seed}.json"


def tune_tabular(config: Config, horizon: int, lag_window: int, seed: int) -> dict:
    XGBRegressor = require_xgboost(); frame, manifest = load_data(horizon, lag_window)
    cols = columns_for(manifest, "xgb_tabular"); train = frame[frame.split == "train"]; val = frame[frame.split == "val"]
    records, best = [], None
    for trial, params in enumerate(parameter_grid(config)):
        model = XGBRegressor(n_estimators=3000, objective="reg:absoluteerror", tree_method="hist",
            random_state=seed, n_jobs=-1, eval_metric="mae", early_stopping_rounds=75, **params)
        model.fit(matrix(train, cols), train.target, eval_set=[(matrix(val, cols), val.target)], verbose=False)
        pred = np.maximum(model.predict(matrix(val, cols)), 0); score = mean_absolute_error(val.target, pred)
        record = {"trial": trial, "validation_mae": score, "best_iteration": int(model.best_iteration), **params}; records.append(record)
        if best is None or score < best[0]: best = (score, record)
    result = {"horizon": horizon, "lag_window": lag_window, "seed": seed, "feature_store_sha256": file_sha256(feature_path(horizon, lag_window)), "feature_columns": cols, "best": best[1], "search": records}
    write_json(tuning_path(horizon, lag_window, seed), result); pd.DataFrame(records).to_csv(tuning_path(horizon, lag_window, seed).with_suffix(".csv"), index=False)
    return result


def load_tuning(horizon: int, lag_window: int, seed: int) -> dict:
    path = tuning_path(horizon, lag_window, seed)
    if not path.exists(): raise FileNotFoundError(f"Run tune_xgb_tabular.py first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def train_xgb_variant(config: Config, horizon: int, lag_window: int, seed: int, variant: str,
                      frame_override: pd.DataFrame | None = None) -> dict:
    XGBRegressor = require_xgboost(); base, manifest = load_data(horizon, lag_window)
    frame = frame_override if frame_override is not None else base
    tuning = load_tuning(horizon, lag_window, config.tuning_seed); best = tuning["best"]
    params = {k: best[k] for k in config.xgb_search}; params["n_estimators"] = int(best["best_iteration"]) + 1
    model = XGBRegressor(objective="reg:absoluteerror", tree_method="hist", random_state=seed, n_jobs=-1, eval_metric="mae", **params)
    columns = columns_for(manifest, variant); train = frame[frame.split == "train"]
    model.fit(matrix(train, columns), train.target, verbose=False)
    output_rows, metrics = [], []
    for split in ("val", "test"):
        part = frame[frame.split == split].copy(); pred = np.maximum(model.predict(matrix(part, columns)), 0)
        output_rows.append(prediction_frame(part, pred, variant, seed))
        metrics.append({"model": variant, "horizon": horizon, "lag_window": lag_window, "seed": seed, "split": split,
                        "mae": mean_absolute_error(part.target, pred), "rmse": root_mean_squared_error(part.target, pred), "observations": len(part)})
    pred_path = prediction_path(variant, horizon, lag_window, seed); pred_path.parent.mkdir(parents=True, exist_ok=True); pd.concat(output_rows).to_parquet(pred_path, index=False)
    directory = model_dir(variant, horizon, lag_window, seed); directory.mkdir(parents=True, exist_ok=True); model.save_model(directory / "model.json")
    pd.DataFrame(metrics).to_csv(directory / "metrics.csv", index=False)
    run = {"model": variant, "horizon": horizon, "lag_window": lag_window, "seed": seed, "features": columns,
           "frozen_from": str(tuning_path(horizon, lag_window, config.tuning_seed)), "parameters": params,
           "config_sha256": config_fingerprint(config),
           "feature_store_sha256": file_sha256(feature_path(horizon, lag_window)), "prediction_path": str(pred_path)}
    write_json(directory / "run_manifest.json", run); return run
