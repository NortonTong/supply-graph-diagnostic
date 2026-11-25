"""Chronos-2 with and without graph-derived inputs, matched like the paper's XGBoost variants.

* ``chronos2_tabular``: the ``chronos2`` inputs (own sales, past-only production,
  delivery, and factory issue, known-future calendar). No graph information.
* ``chronos2_neighbor_graph``: the same inputs plus the paper's neighbor-graph block as
  past-only covariates: for each relation (group, sub-group, plant, storage location), the
  mean daily sales of the product's neighbours under that relation, observed up to t-1.
  Products with no neighbour in a relation get a missing series, as in the paper.
  Chronos-2 reads the whole series, so it sees every lag the paper's 1/7/14/30 columns use.

Static graph descriptors (degree, PageRank, ...) are constant over time and carry no
information for a pretrained sequence model, so Chronos-2 has no static-graph variant.

Matching contract: the cross-learning mode is selected per horizon on validation MAE for
the tabular version (as in ``train_foundation_models``) and frozen for the graph version,
like the paper's fixed-capacity contract. Chronos-2 is zero-shot and deterministic, so
seeds 0-2 replicate one forecast.

Level 1: within-origin permutation, where each relation's neighbour series are shuffled
across products at the same origin, at inference. Level 3: neighbour covariates rebuilt
from random, degree-preserving, and permuted (relabelled) graphs
(``graph_structures.null_adjacency``), one Chronos-2 run per draw.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import OUT, RELATIONS, Config, config_path, feature_path, file_sha256, write_json
from focused_audit.graph_structures import memberships_for, null_adjacency, relation_adjacency
from focused_audit.new_models import (PREDICTION_COLUMNS, chronos_inputs, code_sha256, holiday_calendar_sha256,
                                      package_versions, panel_wide, write_predictions)
from focused_audit.train_foundation_models import attach, cached, scored_rows, selected_settings

MODEL, TWIN = "chronos2_neighbor_graph", "chronos2_tabular"
NULL_FAMILIES = ("random", "degree_preserving", "permuted")


def neighbor_series(sales: pd.DataFrame, adjacency: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    """Per relation: date x product mean sales of neighbours (NaN when a product has none)."""
    values = sales.to_numpy(float)
    out = {}
    for relation, matrix in adjacency.items():
        counts = matrix.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (values @ matrix.T) / counts[None, :]
        mean[:, counts == 0] = np.nan
        out[relation] = pd.DataFrame(mean, index=sales.index, columns=sales.columns)
    return out


def graph_tasks(wide, nodes, origin, max_horizon, new_config, neighbors: dict[str, pd.DataFrame] | None,
                permutation: dict[str, np.ndarray] | None = None) -> list[dict]:
    """Chronos-2 tasks; with ``neighbors`` each product also gets its neighbour-sales series up to t-1."""
    tasks = chronos_inputs(wide, nodes, origin, max_horizon, new_config)
    if neighbors is None:
        return tasks
    history = wide["sales_order"].index[wide["sales_order"].index < origin]
    for relation in RELATIONS:
        block = neighbors[relation].loc[history, nodes].to_numpy(np.float32)
        order = permutation[relation] if permutation is not None else np.arange(len(nodes))
        for k, task in enumerate(tasks):
            task["past_covariates"][f"neighbor_{relation}_sales_mean"] = block[:, order[k]]
    return tasks


def run(wide, nodes, origins, max_horizon, new_config, mode: str, neighbors=None, permute_seed: int | None = None) -> pd.DataFrame:
    import torch
    from chronos import Chronos2Pipeline

    spec = new_config["chronos2"]
    torch.manual_seed(0)
    pipeline = Chronos2Pipeline.from_pretrained(spec["model_id"], device_map=spec["device"])
    rng = np.random.default_rng(permute_seed) if permute_seed is not None else None
    records = []
    for origin in origins:
        permutation = {r: rng.permutation(len(nodes)) for r in RELATIONS} if rng is not None else None
        tasks = graph_tasks(wide, nodes, origin, max_horizon, new_config, neighbors, permutation)
        quantiles, _ = pipeline.predict_quantiles(tasks, prediction_length=max_horizon + 1, quantile_levels=[spec["quantile"]],
                                                  batch_size=int(spec["batch_size"]), cross_learning=mode == "cross_learning")
        for node, forecast in zip(nodes, quantiles):
            records += [(node, origin, origin + pd.Timedelta(days=s), s, float(v)) for s, v in enumerate(forecast[0, :, 0].float().numpy())]
    return pd.DataFrame(records, columns=["node_id", "forecast_origin", "target_date", "step", "y_pred"])


def mae(frame: pd.DataFrame, forecasts: pd.DataFrame, split: str) -> float:
    part = frame[frame["split"].eq(split)]
    return float(np.abs(np.maximum(attach(part, forecasts), 0.0) - part["target"].to_numpy(float)).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--settings", help="Comma list of H:L pairs; defaults to the tabular-selected lag windows")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--draws", type=int, help="Null draws per family (default: graph_models.null_draws)")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    draws = a.draws if a.draws is not None else int(new_config["graph_models"]["null_draws"])
    settings = selected_settings(a.settings)
    rows = scored_rows(settings)
    origins = sorted({pd.Timestamp(x) for frame in rows.values() for x in frame["forecast_origin"]})
    max_horizon = max(h for h, _ in settings)
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    nodes = sorted(panel["node_id"].astype(str).unique())
    wide = panel_wide(panel, nodes)
    observed = relation_adjacency(memberships_for(nodes), nodes, RELATIONS)
    neighbors = neighbor_series(wide["sales_order"], observed)
    provenance = {"origins": len(origins), "max_horizon": max_horizon, "model_id": new_config["chronos2"]["model_id"],
                  "holiday_calendar_sha256": holiday_calendar_sha256(),
                  "code_sha256": code_sha256("new_models", "train_foundation_models", "train_chronos2_graph"),
                  "versions": package_versions("chronos-forecasting", "torch", "transformers")}

    def forecasts(variant: str, mode: str, graph=None, permute_seed=None) -> pd.DataFrame:
        return cached("chronos2", f"{variant}_{mode}", lambda: run(wide, nodes, origins, max_horizon, new_config, mode, graph, permute_seed),
                      a.force, {**provenance, "variant": variant, "mode": mode})

    tabular = {m: cached("chronos2", m, lambda m=m: run(wide, nodes, origins, max_horizon, new_config, m), False, provenance)
               for m in ("independent", "cross_learning")}
    selection = {}
    for (horizon, lag_window), frame in rows.items():
        scores = {m: mae(frame, f, "val") for m, f in tabular.items()}
        mode = min(scores, key=scores.get)
        selection[str(horizon)] = {"lag_window": lag_window, "mode": mode, "validation_mae": scores}
        graph = forecasts("neighbor_graph", mode, neighbors)
        permuted = forecasts("neighbor_graph_within_origin_permutation", mode, neighbors, permute_seed=20261125)
        usage = {f"{split}_mae_increase_within_origin_permutation": mae(frame, permuted, split) - mae(frame, graph, split)
                 for split in ("val", "test")}
        meta = {"contract": "zero_shot; mode selected on tabular validation MAE and frozen for the graph version",
                "mode": mode, "mode_selection": scores, "feature_store_sha256": file_sha256(feature_path(horizon, lag_window)),
                "deterministic_seed_replicate": True, "versions": provenance["versions"]}
        for seed in seeds:
            write_predictions(frame, attach(frame, tabular[mode]), TWIN, horizon, lag_window, seed,
                              {**meta, "graph_inputs": []})
            write_predictions(frame, attach(frame, graph), MODEL, horizon, lag_window, seed,
                              {**meta, "graph_inputs": [f"neighbor_{r}_sales_mean" for r in RELATIONS], "level1_usage": usage})
        for family in NULL_FAMILIES:
            for draw in range(draws):
                # One null graph per draw, shared by every horizon (forecasts are cached per draw and mode).
                rng = np.random.default_rng(20261125 + draw)
                null = forecasts(f"null_{family}_draw{draw}", mode, neighbor_series(wide["sales_order"], null_adjacency(observed, family, rng)))
                out = frame[["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]].copy()
                out["seed"], out["model"] = draw, f"{MODEL}_null_{family}"
                out["y_true"], out["y_pred"] = frame["target"].astype(float).to_numpy(), np.maximum(attach(frame, null), 0.0)
                path = OUT / "graph_nulls" / MODEL / family / f"h{horizon}_l{lag_window}_draw{draw}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                out[PREDICTION_COLUMNS].to_parquet(path, index=False)
                write_json(path.with_suffix(".manifest.json"), {**provenance, "family": family, "draw": draw, "mode": mode})
    write_json(OUT / "tuning" / "chronos2_graph_selected_mode.json", selection)
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
