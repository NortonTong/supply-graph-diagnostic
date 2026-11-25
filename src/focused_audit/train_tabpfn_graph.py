"""TabPFN with and without graph-derived inputs, on the paper's exact XGBoost feature stores.

TabPFN-v2 (the backbone of TabPFN-TS) replaces XGBoost as the learner while everything
else stays matched: identical product-origin rows, chronological split, and columns from
the paper's feature groups (``modeling.columns_for``):

* ``tabpfn_tabular``: own history, calendar, metadata (the paper's tabular reference);
* ``tabpfn_static_graph``: + static graph descriptors;
* ``tabpfn_neighbor_graph``: + neighbor-graph sales features.

TabPFN is pretrained and learns in context from the training rows; it has no
hyperparameters to tune here, so all three variants share one fixed configuration. The
point forecast is the predictive median (MAE-optimal). Seeds 0-2 set TabPFN's random state.
Run through ``focused_audit.calendar_audit`` it uses the calendar-augmented groups.

Level 1: within-origin permutation of the static-graph and neighbor-graph columns (each
column shuffled across products at the same origin) for the fitted neighbor model.
Level 3: neighbor-graph refits on the paper's own null feature stores (random,
degree-preserving, permuted) from ``run_structural_specificity_controls``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import OUT, Config, config_path, ensure_requested, feature_path, file_sha256, write_json
from focused_audit.modeling import columns_for, load_data, matrix
from focused_audit.new_models import PREDICTION_COLUMNS, code_sha256, package_versions, write_predictions

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

VARIANTS = {"tabpfn_tabular": "xgb_tabular", "tabpfn_static_graph": "xgb_static_graph", "tabpfn_neighbor_graph": "xgb_neighbor_graph"}
NULL_FAMILIES = ("random", "degree_preserving", "permuted")


def regressor(new_config: dict, seed: int, n_estimators: int | None = None):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    default = TabPFNRegressor.create_default_for_version(ModelVersion(new_config["tabpfn_ts"]["model_version"]))
    return TabPFNRegressor(model_path=default.model_path, n_estimators=n_estimators or default.n_estimators, random_state=seed)


def training_rows(frame: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    """All training rows, or (smoke tests only) the most recent whole origins within ``max_rows``."""
    train = frame[frame["split"].eq("train")]
    if not max_rows:
        return train
    per_origin = train.groupby("forecast_origin").size().max()
    keep = sorted(train["forecast_origin"].unique())[-max(1, max_rows // per_origin):]
    return train[train["forecast_origin"].isin(keep)]


def fit(frame: pd.DataFrame, columns: list[str], new_config: dict, seed: int, max_rows: int | None = None,
        n_estimators: int | None = None):
    train = training_rows(frame, max_rows)
    model = regressor(new_config, seed, n_estimators)
    model.fit(matrix(train, columns).to_numpy(np.float32), train["target"].to_numpy(np.float32))
    return model


def predict(model, frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.maximum(np.asarray(model.predict(matrix(frame, columns).to_numpy(np.float32), output_type="median")), 0.0)


def within_origin_permutation(frame: pd.DataFrame, features: list[str], rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    for column in features:
        out[column] = out.groupby("forecast_origin", group_keys=False)[column].transform(
            lambda values: pd.Series(rng.permutation(values.to_numpy()), index=values.index))
    return out


def usage(model, scored: pd.DataFrame, manifest: dict, columns: list[str], seed: int) -> dict:
    out = {}
    rng = np.random.default_rng(seed)
    for split in ("val", "test"):
        part = scored[scored["split"].eq(split)]
        base = float(np.abs(predict(model, part, columns) - part["target"]).mean())
        for group in ("static_graph", "neighbor_graph"):
            permuted = within_origin_permutation(part, manifest["feature_groups"][group], rng)
            out[f"{split}_mae_increase_within_origin_permutation_{group}"] = float(
                np.abs(predict(model, permuted, columns) - part["target"]).mean() - base)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--lag-window", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--draws", type=int, help="Null draws per family (default: graph_models.null_draws)")
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--max-train-rows", type=int, help="Smoke tests only: fit on the most recent training origins")
    p.add_argument("--n-estimators", type=int, help="Smoke tests only: override TabPFN's ensemble size")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    ensure_requested(config, a.horizon, a.lag_window)
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    draws = a.draws if a.draws is not None else int(new_config["graph_models"]["null_draws"])
    frame, manifest = load_data(a.horizon, a.lag_window)
    scored = frame[frame["split"].isin(["val", "test"])].copy()
    shared = {"contract": "fixed pretrained configuration shared by all variants; in-context fit on training rows",
              "model_version": new_config["tabpfn_ts"]["model_version"], "point_forecast": "median",
              "feature_store_sha256": file_sha256(feature_path(a.horizon, a.lag_window)),
              "code_sha256": code_sha256("train_tabpfn_graph"), "versions": package_versions("tabpfn", "torch", "pandas"),
              "variant_of_feature_store": manifest.get("variant", "paper"),
              "max_train_rows": a.max_train_rows, "n_estimators_override": a.n_estimators}
    for name in a.variants:
        columns = columns_for(manifest, VARIANTS[name])
        for seed in seeds:
            model = fit(frame, columns, new_config, seed, a.max_train_rows, a.n_estimators)
            extra = {"level1_usage": usage(model, scored, manifest, columns, seed)} if name == "tabpfn_neighbor_graph" else {}
            path = write_predictions(scored, predict(model, scored, columns), name, a.horizon, a.lag_window, seed,
                                     {**shared, "features": columns, "matched_xgboost_variant": VARIANTS[name], **extra})
            print(path, flush=True)
    if draws and "tabpfn_neighbor_graph" in a.variants:
        from focused_audit import run_structural_specificity_controls as nulls

        panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
        metadata = pd.read_parquet(OUT / "preprocessed" / "metadata.parquet")
        real_graph = nulls.load_real_graph()
        for family in NULL_FAMILIES:
            for draw in range(draws):
                null_frame, null_manifest = nulls.build_control_frame(config, family, a.horizon, a.lag_window, 20261125 + draw,
                                                                      real_graph, panel, metadata)
                columns = columns_for(null_manifest, "xgb_neighbor_graph")
                model = fit(null_frame, columns, new_config, draw, a.max_train_rows, a.n_estimators)
                part = null_frame[null_frame["split"].isin(["val", "test"])]
                part = scored[["node_id", "forecast_origin", "target_date"]].merge(part, on=["node_id", "forecast_origin", "target_date"],
                                                                                    how="left", validate="one_to_one")
                out = part[["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]].copy()
                out["seed"], out["model"] = draw, f"tabpfn_neighbor_graph_null_{family}"
                out["y_true"], out["y_pred"] = part["target"].astype(float).to_numpy(), predict(model, part, columns)
                path = OUT / "graph_nulls" / "tabpfn_neighbor_graph" / family / f"h{a.horizon}_l{a.lag_window}_draw{draw}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                out[PREDICTION_COLUMNS].to_parquet(path, index=False)
                write_json(path.with_suffix(".manifest.json"), {**shared, "family": family, "draw": draw, "features": columns})
                print(path, flush=True)


if __name__ == "__main__":
    main()
