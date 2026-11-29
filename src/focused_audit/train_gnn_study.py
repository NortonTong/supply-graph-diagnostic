"""GNN family of the calendar study: GraphSAGE, GAT, and R-GCN, each with a no-graph twin.

Same contract as the paper's GNN sensitivity analysis (``train_pyg_gnn``), on the calendar
pipeline's feature stores:

* Inputs are the tabular reference columns, ``columns_for(manifest, "xgb_tabular")`` (own
  history incl. weekday history, calendar incl. target-date calendar, metadata), z-scored
  on training rows with missing values set to 0 (the paper's ``build_snapshots``).
* One 40-node snapshot per origin; two graph layers, ReLU, dropout, and a scalar head, as
  the paper's GraphSAGE/GAT; R-GCN (cited by the paper) uses the four relations as typed
  edges with a root weight.
* Equal budget: each model, horizon, lag, and seed gets the paper's first 24 configurations
  (``gnn_grid``: of 72 for GAT, of 36 with the GraphSAGE grid otherwise); validation MAE selects the
  configuration and, across lags, the lag. Adam, at most 300 epochs, patience 40, best
  validation checkpoint restored.
* One fix, applied identically to graph models and twins: the network predicts sales
  relative to the product's recent level, ``forecast = s * output`` with
  ``s = own_sales_order_roll{L}_mean + 1`` (an existing input, known at t-1), trained with
  MAE in sales units. The paper's GAT/DCRNN otherwise collapse to near-zero forecasts.

The no-graph twin of each architecture is the same network on an empty graph (no
messages; GraphSAGE and R-GCN keep their root weight, GAT its self-loop), tuned with the
same 24-configuration budget. Level 1: MAE change when the graph (or one relation) is
removed at inference. Level 3 (``--stage nulls``): the selected configuration retrained on
random, degree-preserving, and relabelled graphs, one fit per draw.
"""
from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import RELATIONS, Config, config_path
from focused_audit.graph_structures import memberships_for, null_adjacency, relation_adjacency
from focused_audit.modeling import columns_for, load_data
from focused_audit.run_fair_tuning_sensitivity import gnn_grid
from focused_audit.study_common import (GNN_ARCHS, null_done, null_sources, provenance, require_calendar_pipeline, run_done,
                                        source_of, study_settings, write_null, write_run)
from focused_audit.train_pyg_gnn import build_snapshots

MODULES = ("train_gnn_study", "study_common", "graph_structures")


def torch_device(name: str):
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def graph_tensors(adjacency: dict[str, np.ndarray] | None, n: int, device) -> dict:
    """Union edges (GraphSAGE, GAT) and typed edges (R-GCN); ``None`` gives the empty graph."""
    import torch

    union, typed, types = set(), [], []
    if adjacency is not None:
        for k, relation in enumerate(RELATIONS):
            src, dst = np.nonzero(adjacency[relation])
            for i, j in zip(src.tolist(), dst.tolist()):
                union.add((i, j))
                typed.append((i, j))
                types.append(k)
    as_index = lambda pairs: (torch.tensor(sorted(pairs) if isinstance(pairs, set) else pairs, dtype=torch.long, device=device).t().contiguous()  # noqa: E731
                              if pairs else torch.zeros((2, 0), dtype=torch.long, device=device))
    return {"edge_index": as_index(union), "typed_index": as_index(typed),
            "edge_type": torch.tensor(types, dtype=torch.long, device=device)}


def drop_relation(graph: dict, relation: int) -> dict:
    keep = graph["edge_type"] != relation
    return {**graph, "typed_index": graph["typed_index"][:, keep], "edge_type": graph["edge_type"][keep]}


def build_model(arch: str, in_channels: int, params: dict, device):
    from torch import nn
    from torch_geometric.nn import GATConv, RGCNConv, SAGEConv

    hidden, dropout = int(params["hidden_channels"]), float(params["dropout"])

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if arch == "graphsage":
                self.conv1, self.conv2 = SAGEConv(in_channels, hidden), SAGEConv(hidden, hidden)
            elif arch == "gat":
                heads = int(params["heads"])
                self.conv1 = GATConv(in_channels, hidden, heads=heads, dropout=dropout)
                self.conv2 = GATConv(hidden * heads, hidden, heads=1, concat=False, dropout=dropout)
            else:
                self.conv1 = RGCNConv(in_channels, hidden, num_relations=len(RELATIONS))
                self.conv2 = RGCNConv(hidden, hidden, num_relations=len(RELATIONS))
            self.out = nn.Linear(hidden, 1)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, graph):
            args = (graph["typed_index"], graph["edge_type"]) if arch == "rgcn" else (graph["edge_index"],)
            h = self.dropout(self.conv1(x, *args).relu())
            h = self.dropout(self.conv2(h, *args).relu())
            return self.out(h).squeeze(-1)

    return Net().to(device)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def scaled_batches(frame: pd.DataFrame, columns: list[str], lag_window: int, nodes: list[str], device) -> dict:
    """The paper's snapshots plus each row's scale s = recent sales level + 1."""
    import torch

    snapshots, _, _ = build_snapshots(frame, columns, nodes, device)
    scale_column = f"own_sales_order_roll{lag_window}_mean"
    out = {}
    for split, batches in snapshots.items():
        out[split] = [(x, y, torch.tensor(meta[scale_column].fillna(0.0).to_numpy(np.float32) + 1.0, device=device), meta)
                      for x, y, meta in batches]
    return out


def predict(model, batches: list, graph) -> tuple[np.ndarray, pd.DataFrame]:
    import torch

    model.eval()
    values, metas = [], []
    with torch.no_grad():
        for x, _, s, meta in batches:
            values.append((s * model(x, graph)).clamp_min(0).cpu().numpy())
            metas.append(meta)
    return np.concatenate(values), pd.concat(metas, ignore_index=True)


def mae(model, batches: list, graph) -> float:
    pred, meta = predict(model, batches, graph)
    return float(np.abs(pred - meta["target"].to_numpy(float)).mean())


def train(arch: str, params: dict, batches: dict, graph, seed: int, epochs: int, patience: int, device) -> tuple:
    """Adam per snapshot, MAE in sales units (divided by a constant), best validation checkpoint."""
    import torch

    set_seed(seed)
    model = build_model(arch, batches["train"][0][0].shape[1], params, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params["learning_rate"]), weight_decay=float(params["weight_decay"]))
    unit = max(float(np.mean([y.abs().mean().item() for _, y, _, _ in batches["train"]])), 1.0)
    best, best_state, best_epoch, stale = np.inf, None, -1, 0
    for epoch in range(epochs):
        model.train()
        for x, y, s, _ in batches["train"]:
            optimizer.zero_grad()
            loss = (s * model(x, graph) - y).abs().mean() / unit
            loss.backward()
            optimizer.step()
        score = mae(model, batches["val"], graph)
        if not np.isfinite(score):
            raise ValueError("Non-finite validation MAE")
        if score < best - 1e-6:
            best, best_state, best_epoch, stale = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"validation_mae": best, "best_epoch": best_epoch, "epochs_run": epoch + 1}


def usage(arch: str, model, batches: dict, graph, empty) -> dict:
    out = {}
    for split in ("val", "test"):
        base = mae(model, batches[split], graph)
        out[f"{split}_mae_increase_when_graph_removed"] = mae(model, batches[split], empty) - base
        if arch == "rgcn":
            for k, relation in enumerate(RELATIONS):
                out[f"{split}_mae_increase_without_{relation}"] = mae(model, batches[split], drop_relation(graph, k)) - base
    return out


def tune(args, config, arch: str, with_graph: bool, horizon: int, lag_window: int, seed: int, observed, nodes, device) -> None:
    model_name = arch if with_graph else f"{arch}_nograph"
    if run_done(model_name, horizon, lag_window, seed) and not args.force:
        return
    frame, manifest = load_data(horizon, lag_window)
    columns = columns_for(manifest, "xgb_tabular")
    batches = scaled_batches(frame, columns, lag_window, nodes, device)
    graph = graph_tensors(observed if with_graph else None, len(nodes), device)
    trials, best = [], None
    for trial, params in enumerate(gnn_grid(config, "gat" if arch == "gat" else "graphsage", args.budget)):
        model, info = train(arch, params, batches, graph, seed, args.epochs, args.patience, device)
        record = {"trial": trial, **params, **info}
        trials.append(record)
        if best is None or record["validation_mae"] < best[0]["validation_mae"]:
            best = (record, model)
    record, model = best
    pred_val, meta_val = predict(model, batches["val"], graph)
    pred_test, meta_test = predict(model, batches["test"], graph)
    rows = pd.concat([meta_val, meta_test], ignore_index=True)
    extra = {"level1_usage": usage(arch, model, batches, graph, graph_tensors(None, len(nodes), device))} if with_graph else {}
    write_run(rows, np.concatenate([pred_val, pred_test]), model_name, horizon, lag_window, seed, record,
              {**provenance(config, MODULES, ("torch", "torch-geometric", "pandas")), "architecture": arch,
               "graph": "observed metadata graph" if with_graph else "empty graph (no-graph twin)",
               "inputs": columns, "output_scale": f"own_sales_order_roll{lag_window}_mean + 1",
               "fair_tuning_budget": args.budget, "epochs": args.epochs, "patience": args.patience, "trials": trials, **extra})
    print(f"{model_name} H={horizon} L={lag_window} seed={seed} val MAE {record['validation_mae']:.1f}", flush=True)


def nulls(args, config, new_config, arch: str, horizons: list[int], observed, nodes, device, draws: int, kinds) -> None:
    """Level 3: retrain the validation-selected configuration on null graphs (one fit per draw)."""
    for horizon, records in null_sources(arch, horizons, config, new_config).items():
        for draw in range(draws):
            record = records[draw % len(records)]
            lag_window = int(record["lag_window"])
            frame, manifest = load_data(horizon, lag_window)
            batches = scaled_batches(frame, columns_for(manifest, "xgb_tabular"), lag_window, nodes, device)
            params = {k: record[k] for k in ("hidden_channels", "learning_rate", "weight_decay", "dropout", "heads") if k in record}
            for kind in kinds:
                if null_done(arch, kind, horizon, draw, record) and not args.force:
                    continue
                null = null_adjacency(observed, kind, np.random.default_rng(20261125 + draw))
                model, _ = train(arch, params, batches, graph_tensors(null, len(nodes), device), draw, args.epochs, args.patience, device)
                graph = graph_tensors(null, len(nodes), device)
                pred_val, meta_val = predict(model, batches["val"], graph)
                pred_test, meta_test = predict(model, batches["test"], graph)
                write_null(pd.concat([meta_val, meta_test], ignore_index=True), np.concatenate([pred_val, pred_test]), arch, kind,
                           horizon, draw, {"source": source_of(record), "configuration": params})
            print(f"{arch} nulls H={horizon} draw={draw} done", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--stage", choices=["tune", "nulls"], default="tune")
    p.add_argument("--archs", nargs="+", choices=GNN_ARCHS, default=list(GNN_ARCHS))
    p.add_argument("--graphs", nargs="+", choices=["real", "none"], default=["real", "none"])
    p.add_argument("--settings", choices=["full", "selected", "first"])
    p.add_argument("--horizons", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--budget", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--draws", type=int)
    p.add_argument("--device")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    require_calendar_pipeline()
    spec, study = new_config["gnn"], new_config["study"]
    a.budget = int(a.budget or config.fair_tuning_budget)
    a.epochs, a.patience = int(a.epochs or spec["epochs"]), int(a.patience or spec["patience"])
    device = torch_device(a.device or spec["device"])
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    settings = study_settings(config, a.settings or study["settings"], a.horizons)
    frame, _ = load_data(*settings[0])
    nodes = sorted(frame["node_id"].astype(str).unique())
    observed = relation_adjacency(memberships_for(nodes), nodes)
    if a.stage == "tune":
        for horizon, lag_window in settings:
            for seed in seeds:
                for arch in a.archs:
                    for graph in a.graphs:
                        tune(a, config, arch, graph == "real", horizon, lag_window, seed, observed, nodes, device)
    else:
        horizons = sorted({h for h, _ in settings})
        for arch in a.archs:
            nulls(a, config, new_config, arch, horizons, observed, nodes, device,
                  int(a.draws if a.draws is not None else study["null_draws"]), study["null_kinds"])


if __name__ == "__main__":
    main()
