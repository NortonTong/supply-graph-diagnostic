"""Added model 1: calendar-aware XGBoost averaged with a holiday-aware weekday baseline.

``xgb_calendar`` keeps every non-graph input of the matched tabular reference and adds
known-future calendar fields of the target date plus weekday-aligned own-sales history.
It reuses the tabular-selected configuration and tree count (the paper's fixed-capacity
contract), so the comparison isolates the added inputs rather than extra tuning.
``weekday_baseline`` needs no fitting. ``calendar_ensemble`` is their pre-registered
equal-weight average.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from focused_audit.calendar_features import (CALENDAR_COLUMNS, WEEKDAY_COLUMNS, add_target_calendar,
                                             add_weekday_history, load_new_models_config, weekday_baseline)
from focused_audit.combine_forecasts import build
from focused_audit.common import OUT, Config, config_fingerprint, config_path, ensure_requested, feature_path, file_sha256
from focused_audit.modeling import columns_for, load_data, load_tuning, matrix, require_xgboost
from focused_audit.new_models import code_sha256, holiday_calendar_sha256, package_versions, write_predictions


def calendar_feature_frame(horizon: int, lag_window: int, new_config: dict) -> tuple[pd.DataFrame, list[str]]:
    frame, manifest = load_data(horizon, lag_window)
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    frame = add_weekday_history(add_target_calendar(frame, new_config), panel, new_config)
    columns = columns_for(manifest, "xgb_tabular") + CALENDAR_COLUMNS + WEEKDAY_COLUMNS
    return frame, columns


def train(config: Config, horizon: int, lag_window: int, seed: int, new_config: dict) -> dict:
    XGBRegressor = require_xgboost()
    frame, columns = calendar_feature_frame(horizon, lag_window, new_config)
    tuning = load_tuning(horizon, lag_window, config.tuning_seed)
    best = tuning["best"]
    params = {key: best[key] for key in config.xgb_search}
    params["n_estimators"] = int(best["best_iteration"]) + 1
    model = XGBRegressor(objective="reg:absoluteerror", tree_method="hist", random_state=seed, n_jobs=-1,
                         eval_metric="mae", **params)
    train_rows = frame[frame["split"].eq("train")]
    model.fit(matrix(train_rows, columns), train_rows["target"], verbose=False)
    scored = frame[frame["split"].isin(["val", "test"])].copy()
    shared = {"config_sha256": config_fingerprint(config), "feature_store_sha256": file_sha256(feature_path(horizon, lag_window)),
              "holiday_calendar_sha256": holiday_calendar_sha256(),
              "code_sha256": code_sha256("calendar_features", "new_models", "train_calendar_ensemble"),
              "versions": package_versions("xgboost", "pandas", "numpy")}
    write_predictions(scored, model.predict(matrix(scored, columns)), "xgb_calendar", horizon, lag_window, seed, {
        **shared, "features": columns, "parameters": params, "contract": "fixed_capacity",
        "frozen_from": str(OUT / "tuning" / f"xgb_tabular_h{horizon}_l{lag_window}_seed{config.tuning_seed}.json"),
        "added_feature_groups": {"target_calendar": CALENDAR_COLUMNS, "weekday_history": WEEKDAY_COLUMNS}})
    write_predictions(scored, weekday_baseline(scored, new_config), "weekday_baseline", horizon, lag_window, seed, {
        **shared, "rule": "mean of the last four same-weekday non-holiday sales observed by origin-1; zero on Eid holidays",
        "fitted": False})
    path = build("calendar_ensemble", horizon, lag_window, seed, new_config)
    return {"horizon": horizon, "lag_window": lag_window, "seed": seed, "prediction_path": str(path)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--lag-window", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config = Config.load(a.config)
    ensure_requested(config, a.horizon, a.lag_window)
    print(train(config, a.horizon, a.lag_window, a.seed, load_new_models_config(a.new_models_config)))


if __name__ == "__main__":
    main()
