"""Build a pre-registered equal-weight forecast combination from component predictions.

Used for added model 2 (``fm_calendar_ensemble``) and available for ``calendar_ensemble``.
Components must cover the identical product-origin-target rows and labels; the
combination is checked against the matched tabular reference rows before writing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import Config, config_path, ensure_requested, prediction_path
from focused_audit.new_models import (ENSEMBLE_MODELS, PREDICTION_KEYS, code_sha256, combine_predictions, ensemble_spec,
                                      holiday_calendar_sha256, write_predictions)


def build(name: str, horizon: int, lag_window: int, seed: int, new_config: dict) -> Path:
    components, weights = ensemble_spec(new_config, name)
    missing = [m for m in components if not prediction_path(m, horizon, lag_window, seed).exists()]
    if missing:
        raise FileNotFoundError(f"{name} needs component predictions first: {missing}")
    combined = combine_predictions([pd.read_parquet(prediction_path(m, horizon, lag_window, seed)) for m in components], weights)
    reference = prediction_path("xgb_tabular", horizon, lag_window, seed)
    if reference.exists():
        tabular = pd.read_parquet(reference)[PREDICTION_KEYS].sort_values(PREDICTION_KEYS, kind="mergesort").reset_index(drop=True)
        if not tabular.equals(combined[PREDICTION_KEYS].reset_index(drop=True)):
            raise ValueError(f"{name} rows differ from the matched xgb_tabular rows for H={horizon}, L={lag_window}")
    return write_predictions(combined, combined["y_pred"].to_numpy(), name, horizon, lag_window, seed, {
        "components": components, "weights": weights.tolist(), "weights_selected_on": "pre-registered",
        "matched_to": "xgb_tabular" if reference.exists() else None,
        "holiday_calendar_sha256": holiday_calendar_sha256(), "code_sha256": code_sha256("new_models", "combine_forecasts")})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--ensemble", choices=ENSEMBLE_MODELS, required=True)
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--lag-window", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config = Config.load(a.config)
    ensure_requested(config, a.horizon, a.lag_window)
    print(build(a.ensemble, a.horizon, a.lag_window, a.seed, load_new_models_config(a.new_models_config)))


if __name__ == "__main__":
    main()
