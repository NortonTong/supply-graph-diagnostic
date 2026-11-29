"""XGBoost family of the calendar study: Level-3 null graphs for the equal-budget runs.

The XGBoost fits themselves are the paper's ``run_fair_tuning_sensitivity`` (equal budget,
run through ``calendar_audit`` so every variant carries the calendar features). This module
adds the Level-3 nulls in the study layout, matched to the other families:

* target model ``xgb_neighbor_graph``, as in the paper's structural-specificity controls;
* null feature stores from the paper's ``build_control_frame`` (random, degree-preserving,
  permuted) with null seed ``20261125 + draw``;
* draw ``k`` refits the validation-selected configuration and lag of seed ``k mod 3`` with
  ``n_estimators = best_iteration + 1`` and model seed ``k``, as the paper's
  ``train_control_model`` does with its tuned configuration.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import OUT, Config, config_path
from focused_audit.modeling import columns_for, load_data, matrix, require_xgboost
from focused_audit.study_common import null_done, null_sources, provenance, require_calendar_pipeline, source_of, study_settings, write_null

MODEL = "xgb_neighbor_graph"
MODULES = ("train_xgb_study", "study_common")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--stage", choices=["nulls"], default="nulls")
    p.add_argument("--settings", choices=["full", "selected", "first"])
    p.add_argument("--horizons", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int, help="Ignored: null draws always use the study's seeds")
    p.add_argument("--draws", type=int)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    study = new_config["study"]
    require_calendar_pipeline()
    from focused_audit import calendar_audit
    from focused_audit import run_structural_specificity_controls as controls

    calendar_audit.patch_paper_modules()  # null feature stores carry the calendar features too
    XGBRegressor = require_xgboost()
    horizons = sorted({h for h, _ in study_settings(config, a.settings or study["settings"], a.horizons)})
    draws = int(a.draws if a.draws is not None else study["null_draws"])
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    metadata = pd.read_parquet(OUT / "preprocessed" / "metadata.parquet")
    real_graph = controls.load_real_graph()
    meta = provenance(config, MODULES, ("xgboost", "pandas"))
    for horizon, records in null_sources(MODEL, horizons, config, new_config).items():
        for draw in range(draws):
            record = records[draw % len(records)]
            lag_window = int(record["lag_window"])
            params = {key: record[key] for key in config.xgb_search} | {"n_estimators": int(record["best_iteration"]) + 1}
            frame, _ = load_data(horizon, lag_window)
            scored = frame[frame["split"].isin(["val", "test"])]
            for kind in study["null_kinds"]:
                if null_done(MODEL, kind, horizon, draw, record) and not a.force:
                    continue
                null_frame, null_manifest = controls.build_control_frame(config, kind, horizon, lag_window, 20261125 + draw,
                                                                         real_graph, panel, metadata)
                columns = columns_for(null_manifest, MODEL)
                train = null_frame[null_frame["split"].eq("train")]
                model = XGBRegressor(objective="reg:absoluteerror", tree_method="hist", random_state=draw, n_jobs=-1,
                                     eval_metric="mae", **params)
                model.fit(matrix(train, columns), train["target"], verbose=False)
                rows = scored[["node_id", "forecast_origin", "target_date"]].merge(
                    null_frame, on=["node_id", "forecast_origin", "target_date"], how="left", validate="one_to_one")
                write_null(rows, np.maximum(model.predict(matrix(rows, columns)), 0.0), MODEL, kind, horizon, draw,
                           {**meta, "source": source_of(record), "parameters": params,
                            "null_seed": 20261125 + draw, "features": columns})
            print(f"{MODEL} nulls H={horizon} draw={draw} done", flush=True)


if __name__ == "__main__":
    main()
