"""Chronos-2 with cross-learning restricted to the product graph's sub-groups.

Chronos-2's group attention lets series in the same group attend to each other. The
standard modes are ``independent`` (every product alone) and ``cross_learning`` (all 40
products in one group). This module adds:

* ``chronos2_subgroup``: products attend only to their SG-24 sub-group siblings, i.e. the
  graph decides which series share information. Pre-registered, not selected on test.
* ``random_groups`` nulls: the product-to-sub-group assignment shuffled with group sizes
  kept, one Chronos-2 run per draw (Level-3 control).

The no-graph twin is ``chronos2_independent``; ``chronos2_all_products`` (cross-learning
over every product) tests whether restricting attention to the graph beats unrestricted
pooling. Both are written from the forecasts cached by ``train_foundation_models``.

Implementation: Chronos-2 assigns group id k to the k-th task of a batch. All 40 tasks of
an origin are sent in one batch and those ids are remapped to the chosen grouping before
the forward pass. On the first origin the remap is checked against the cached
``independent`` (identity grouping) and ``cross_learning`` (one group) forecasts.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import OUT, Config, config_path, feature_path, file_sha256, write_json
from focused_audit.graph_structures import group_assignment, memberships_for, random_groups
from focused_audit.new_models import (PAST_ONLY_COVARIATES, PREDICTION_COLUMNS, chronos_inputs, code_sha256,
                                      foundation_cache_path, holiday_calendar_sha256, package_versions, panel_wide,
                                      write_predictions)
from focused_audit.train_foundation_models import attach, cached, run_chronos2, scored_rows, selected_settings

MODEL = "chronos2_subgroup"


def grouped_forecast(pipeline, tasks: list[dict], groups: np.ndarray, prediction_length: int, spec: dict) -> np.ndarray:
    """(N, prediction_length) median forecasts with attention limited to ``groups``."""
    mapping = torch.as_tensor(np.asarray(groups), dtype=torch.long)
    original = pipeline._predict_batch
    calls = []

    def remapped(*, group_ids, **kwargs):
        if int(group_ids.max()) >= len(mapping):
            raise RuntimeError("Unexpected group ids: tasks of one origin must share a single batch")
        calls.append(1)
        return original(group_ids=mapping[group_ids], **kwargs)

    pipeline._predict_batch = remapped
    try:
        quantiles, _ = pipeline.predict_quantiles(tasks, prediction_length=prediction_length, quantile_levels=[spec["quantile"]],
                                                  batch_size=int(spec["batch_size"]), cross_learning=False)
    finally:
        del pipeline._predict_batch
    if len(calls) != 1:
        raise RuntimeError(f"Expected one Chronos-2 batch per origin, got {len(calls)}")
    return np.stack([q[0, :, 0].float().numpy() for q in quantiles])


def run_grouped(wide, nodes, origins, max_horizon, new_config, groups: np.ndarray) -> pd.DataFrame:
    from chronos import Chronos2Pipeline

    spec = new_config["chronos2"]
    torch.manual_seed(0)
    pipeline = Chronos2Pipeline.from_pretrained(spec["model_id"], device_map=spec["device"])
    records = []
    for origin in origins:
        values = grouped_forecast(pipeline, chronos_inputs(wide, nodes, origin, max_horizon, new_config), groups, max_horizon + 1, spec)
        for node, row in zip(nodes, values):
            records += [(node, origin, origin + pd.Timedelta(days=step), step, float(v)) for step, v in enumerate(row)]
    return pd.DataFrame(records, columns=["node_id", "forecast_origin", "target_date", "step", "y_pred"])


def check_remap(wide, nodes, origin, max_horizon, new_config, cache: dict[str, pd.DataFrame]) -> dict:
    """The remap must reproduce Chronos-2's own independent and cross-learning modes."""
    from chronos import Chronos2Pipeline

    spec = new_config["chronos2"]
    pipeline = Chronos2Pipeline.from_pretrained(spec["model_id"], device_map=spec["device"])
    tasks = chronos_inputs(wide, nodes, origin, max_horizon, new_config)
    out = {}
    for mode, groups in (("independent", np.arange(len(nodes))), ("cross_learning", np.zeros(len(nodes), dtype=int))):
        mine = grouped_forecast(pipeline, tasks, groups, max_horizon + 1, spec)
        ref = cache[mode]
        ref = ref[pd.to_datetime(ref["forecast_origin"]) == origin].pivot(index="node_id", columns="step", values="y_pred").loc[nodes].to_numpy()
        difference = float(np.abs(mine - ref).max())
        if difference > float(new_config["chronos2_groups"]["check_atol"]):
            raise AssertionError(f"Group remap does not reproduce Chronos-2 {mode} mode (max abs diff {difference})")
        out[mode] = difference
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--settings", help="Comma list of H:L pairs; defaults to the tabular-selected lag windows")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--draws", type=int, help="Random-group null draws (default from config)")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    draws = a.draws if a.draws is not None else int(new_config["chronos2_groups"]["null_draws"])
    settings = selected_settings(a.settings)
    rows = scored_rows(settings)
    origins = sorted({pd.Timestamp(x) for frame in rows.values() for x in frame["forecast_origin"]})
    max_horizon = max(h for h, _ in settings)
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    nodes = sorted(panel["node_id"].astype(str).unique())
    wide = panel_wide(panel, nodes)
    observed = group_assignment(memberships_for(nodes), nodes, "sub_group")
    spec = new_config["chronos2"]
    provenance = {"model": MODEL, "origins": len(origins), "max_horizon": max_horizon, "model_id": spec["model_id"],
                  "holiday_calendar_sha256": holiday_calendar_sha256(),
                  "code_sha256": code_sha256("new_models", "train_foundation_models", "train_chronos2_groups"),
                  "versions": package_versions("chronos-forecasting", "torch", "transformers")}
    base = {mode: cached("chronos2", mode, lambda m=mode: run_chronos2(wide, nodes, origins, max_horizon, new_config, m),
                         False, provenance) for mode in ("independent", "cross_learning")}
    remap_check = check_remap(wide, nodes, origins[0], max_horizon, new_config, base)
    started = time.time()
    grouped = cached("chronos2", "subgroup", lambda: run_grouped(wide, nodes, origins, max_horizon, new_config, observed),
                     a.force, {**provenance, "groups": "sub_group", "remap_check_max_abs_diff": remap_check})
    print(f"chronos2 subgroup forecasts ready ({time.time() - started:.0f}s); remap check {remap_check}", flush=True)
    common = {"contract": "zero_shot", "history_stops_at": "origin - 1 day", "fitted_on_training_rows": False,
              "past_only_covariates": list(PAST_ONLY_COVARIATES), "deterministic_seed_replicate": True,
              "model_id": spec["model_id"], "versions": provenance["versions"], "remap_check_max_abs_diff": remap_check}
    for (horizon, lag_window), frame in rows.items():
        meta = {**common, "feature_store_sha256": file_sha256(feature_path(horizon, lag_window))}
        for seed in seeds:
            write_predictions(frame, attach(frame, grouped), MODEL, horizon, lag_window, seed, {**meta, "groups": "sub_group"})
            write_predictions(frame, attach(frame, base["independent"]), "chronos2_independent", horizon, lag_window, seed,
                              {**meta, "groups": "each product alone (no-graph twin)"})
            write_predictions(frame, attach(frame, base["cross_learning"]), "chronos2_all_products", horizon, lag_window, seed,
                              {**meta, "groups": "all 40 products"})
    for draw in range(draws):
        rng = np.random.default_rng(20261125 + draw)
        groups = random_groups(observed, rng)
        forecasts = cached("chronos2", f"random_groups_draw{draw}",
                           lambda g=groups: run_grouped(wide, nodes, origins, max_horizon, new_config, g), a.force,
                           {**provenance, "groups": "random_groups", "draw": draw, "assignment": groups.tolist()})
        for (horizon, lag_window), frame in rows.items():
            out = frame[["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]].copy()
            out["seed"], out["model"] = draw, f"{MODEL}_null_random_groups"
            out["y_true"], out["y_pred"] = frame["target"].astype(float).to_numpy(), np.maximum(attach(frame, forecasts), 0.0)
            path = OUT / "graph_nulls" / MODEL / "random_groups" / f"h{horizon}_l{lag_window}_draw{draw}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            out[PREDICTION_COLUMNS].to_parquet(path, index=False)
            write_json(path.with_suffix(".manifest.json"), {**provenance, "draw": draw, "assignment": groups.tolist()})
        print(f"random_groups draw {draw} done", flush=True)
    print("cache:", foundation_cache_path("chronos2", "subgroup"))


if __name__ == "__main__":
    main()
