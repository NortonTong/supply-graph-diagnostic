"""Train the added GNNs, their no-graph twins, and null-graph controls on the paper's rows.

For one model and one (H, L) setting this trains, on identical snapshots and with the
same pre-registered configuration:

* ``real``: the observed metadata graph -> predictions saved as ``<model>``;
* ``none``: the no-graph twin (singleton sub-groups or an empty graph) -> ``<model>_nograph``;
* null families (``random_groups`` for the hierarchical GNN; ``random``,
  ``degree_preserving``, ``permuted`` for the relational GNN), one fit per draw ->
  ``data/focused_audit/graph_nulls/<model>/<family>/h{H}_l{L}_draw{k}.parquet``.

Real and twin fits use seeds 0-2. Each null draw is one fit whose seed is the draw index.
Level-1 usage diagnostics are recorded for real fits: learned relation gates or the
reconciliation weight, and the validation/test MAE change when the graph is removed at
inference without retraining.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import OUT, Config, config_path, ensure_requested, feature_path, file_sha256, write_json
from focused_audit.graph_models import (HierSubgroupGNN, RelationalSTGNN, Snapshots, build_snapshots, fit, predict,
                                        scored_predictions, tensors)
from focused_audit.graph_structures import (empty_adjacency, group_assignment, memberships_for, null_adjacency,
                                            random_groups, relation_adjacency, singleton_groups)
from focused_audit.new_models import PREDICTION_COLUMNS, code_sha256, holiday_calendar_sha256, package_versions, write_predictions
from focused_audit.train_calendar_ensemble import calendar_feature_frame

MODELS = ("hier_subgroup_gnn", "relational_stgnn")
NULLS = {"hier_subgroup_gnn": ("random_groups",), "relational_stgnn": ("random", "degree_preserving", "permuted")}


def null_path(model: str, family: str, horizon: int, lag_window: int, draw: int) -> Path:
    return OUT / "graph_nulls" / model / family / f"h{horizon}_l{lag_window}_draw{draw}.parquet"


def membership(assignment: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.eye(assignment.max() + 1, dtype=np.float32)[assignment])


def structures(model: str, snaps: Snapshots, spec: dict) -> dict:
    memberships = memberships_for(snaps.nodes)
    if model == "hier_subgroup_gnn":
        observed = group_assignment(memberships, snaps.nodes, spec["hierarchy_relation"])
        return {"observed": observed, "none": singleton_groups(len(snaps.nodes))}
    observed = relation_adjacency(memberships, snaps.nodes, spec["relations"])
    return {"observed": observed, "none": empty_adjacency(observed)}


def as_torch(model: str, structure):
    if model == "hier_subgroup_gnn":
        return membership(structure)
    return {r: torch.tensor(a) for r, a in structure.items()}


def describe(model: str, structure) -> dict:
    if model == "hier_subgroup_gnn":
        sizes = np.bincount(structure)
        return {"groups": int((sizes > 0).sum()), "group_sizes": sorted(int(s) for s in sizes[sizes > 0])}
    return {"edges": {r: int(np.triu(a, 1).sum()) for r, a in structure.items()}}


def build_model(model: str, snaps: Snapshots, spec: dict, seed: int) -> torch.nn.Module:
    """Seed before construction so initial weights, not only training, are reproducible."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if model == "hier_subgroup_gnn":
        return HierSubgroupGNN(snaps.x.shape[-1], spec["hidden_channels"], spec["dropout"])
    return RelationalSTGNN(snaps.x.shape[-1], snaps.seq.shape[2], spec["hidden_channels"], spec["dropout"], spec["relations"])


def usage(model_name: str, net: torch.nn.Module, snaps: Snapshots, real, empty) -> dict:
    out = {}
    if model_name == "hier_subgroup_gnn":
        out["reconciliation_weight"] = float(torch.sigmoid(net.reconcile_logit))
    else:
        out["relation_gates"] = {r: float(g) for r, g in zip(net.relations, torch.sigmoid(net.gate_logits))}
    for split in ("val", "test"):
        batch = tensors(snaps, split)
        with_graph = np.abs(predict(net, batch, real) - batch["y"].numpy()).mean()
        without = np.abs(predict(net, batch, empty) - batch["y"].numpy()).mean()
        out[f"{split}_mae_increase_when_graph_removed"] = float(without - with_graph)
    return out


def run(config: Config, model: str, horizon: int, lag_window: int, graphs: list[str], seeds: list[int],
        draws: list[int], new_config: dict) -> list[str]:
    spec = new_config["graph_models"]
    frame, columns = calendar_feature_frame(horizon, lag_window, new_config)
    snaps = build_snapshots(frame, columns, lag_window, new_config)
    found = structures(model, snaps, spec)
    shared = {"contract": "fixed pre-registered configuration; early stopping on validation MAE",
              "configuration": spec, "inputs": snaps.columns, "base_forecast": "weekday_baseline",
              "snapshot_origins": len(snaps.origins), "products": len(snaps.nodes),
              "feature_store_sha256": file_sha256(feature_path(horizon, lag_window)),
              "holiday_calendar_sha256": holiday_calendar_sha256(),
              "code_sha256": code_sha256("graph_models", "graph_structures", "train_graph_models", "calendar_features"),
              "versions": package_versions("torch", "pandas", "numpy")}
    written = []
    for graph in graphs:
        if graph in ("real", "none"):
            name = model if graph == "real" else f"{model}_nograph"
            structure = found["observed"] if graph == "real" else found["none"]
            for seed in seeds:
                started = time.time()
                net, info = fit(build_model(model, snaps, spec, seed), snaps, as_torch(model, structure), spec, seed)
                rows, forecast = scored_predictions(net, snaps, as_torch(model, structure))
                extra = usage(model, net, snaps, as_torch(model, structure), as_torch(model, found["none"])) if graph == "real" else {}
                path = write_predictions(rows, forecast, name, horizon, lag_window, seed, {
                    **shared, "graph": graph, "graph_summary": describe(model, structure), "fit": info,
                    "level1_usage": extra, "seconds": round(time.time() - started, 1)})
                written.append(str(path))
            continue
        if graph not in NULLS[model]:
            raise ValueError(f"{graph} is not a null family for {model}")
        for draw in draws:
            rng = np.random.default_rng(20261125 + 1000 * horizon + 10 * lag_window + draw)
            if graph == "random_groups":
                structure = random_groups(found["observed"], rng)
            else:
                structure = null_adjacency(found["observed"], graph, rng, spec["rewire_swaps_per_edge"], spec["rewire_tries_per_edge"])
            net, info = fit(build_model(model, snaps, spec, draw), snaps, as_torch(model, structure), spec, draw)
            rows, forecast = scored_predictions(net, snaps, as_torch(model, structure))
            out = rows[["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]].copy()
            out["seed"], out["model"] = draw, f"{model}_null_{graph}"
            out["y_true"], out["y_pred"] = rows["target"].astype(float).to_numpy(), np.maximum(forecast, 0.0)
            path = null_path(model, graph, horizon, lag_window, draw)
            path.parent.mkdir(parents=True, exist_ok=True)
            out[PREDICTION_COLUMNS].to_parquet(path, index=False)
            write_json(path.with_suffix(".manifest.json"), {**shared, "graph": graph, "draw": draw,
                                                            "graph_summary": describe(model, structure), "fit": info})
            written.append(str(path))
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--lag-window", type=int, required=True)
    p.add_argument("--graphs", nargs="+", default=["real", "none"])
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--draws", type=int, help="Null draws per family (default from config)")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    ensure_requested(config, a.horizon, a.lag_window)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    draws = list(range(a.draws if a.draws is not None else new_config["graph_models"]["null_draws"]))
    for path in run(config, a.model, a.horizon, a.lag_window, a.graphs, a.seeds or list(config.seeds), draws, new_config):
        print(path, flush=True)


if __name__ == "__main__":
    main()
