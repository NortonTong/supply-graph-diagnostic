from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from focused_audit.common import (
    Config,
    OUT,
    config_fingerprint,
    config_path,
    ensure_requested,
    feature_path,
    file_sha256,
    prediction_frame,
    refuse_overwrite,
    revision_root,
    write_json,
)
from focused_audit.modeling import columns_for, load_data


def require_pyg():
    try:
        import torch
        from torch import nn
        from torch_geometric.nn import GATConv, SAGEConv
    except ImportError as exc:
        raise RuntimeError(
            "Install PyTorch Geometric before running GraphSAGE/GAT experiments. "
            "The package expects `pip install torch torch_geometric` in the active environment."
        ) from exc
    return torch, nn, SAGEConv, GATConv


def set_seed(seed: int) -> None:
    torch, _, _, _ = require_pyg()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_from(value: str):
    torch, _, _, _ = require_pyg()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def load_edge_index(edge_path: Path, node_order: list[str], device):
    torch, _, _, _ = require_pyg()
    edges = pd.read_parquet(edge_path)
    node_pos = {node: idx for idx, node in enumerate(node_order)}
    pairs: list[tuple[int, int]] = []
    for row in edges.itertuples(index=False):
        left = node_pos[str(row.source)]
        right = node_pos[str(row.target)]
        pairs.append((left, right))
        pairs.append((right, left))
    if not pairs:
        raise ValueError(f"No edges available in {edge_path}")
    return torch.tensor(pairs, dtype=torch.long, device=device).t().contiguous()


def build_snapshots(
    frame: pd.DataFrame,
    feature_columns: list[str],
    node_order: list[str],
    device,
) -> tuple[dict[str, list[tuple]], pd.Series, pd.Series]:
    torch, _, _, _ = require_pyg()
    train_rows = frame[frame["split"] == "train"]
    mean = train_rows[feature_columns].mean()
    std = train_rows[feature_columns].std().replace(0, 1.0)

    def collect(split: str) -> list[tuple]:
        rows = []
        for _, part in frame[frame["split"] == split].groupby("forecast_origin", sort=True):
            ordered = part.set_index("node_id").reindex(node_order)
            if ordered["target"].isna().any():
                continue
            x = ((ordered[feature_columns] - mean) / std).fillna(0.0).to_numpy(np.float32)
            y = ordered["target"].to_numpy(np.float32)
            rows.append(
                (
                    torch.tensor(x, dtype=torch.float32, device=device),
                    torch.tensor(y, dtype=torch.float32, device=device),
                    ordered.reset_index(),
                )
            )
        return rows

    return {"train": collect("train"), "val": collect("val"), "test": collect("test")}, mean, std


def build_model(
    model_name: str,
    in_channels: int,
    hidden_channels: int,
    dropout: float,
    heads: int,
    device,
):
    torch, nn, SAGEConv, GATConv = require_pyg()

    class GraphSAGERegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = SAGEConv(in_channels, hidden_channels)
            self.conv2 = SAGEConv(hidden_channels, hidden_channels)
            self.out = nn.Linear(hidden_channels, 1)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, edge_index):
            hidden = self.conv1(x, edge_index).relu()
            hidden = self.dropout(hidden)
            hidden = self.conv2(hidden, edge_index).relu()
            hidden = self.dropout(hidden)
            return self.out(hidden).squeeze(-1)

    class GATRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
            self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=dropout)
            self.out = nn.Linear(hidden_channels, 1)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, edge_index):
            hidden = self.conv1(x, edge_index).relu()
            hidden = self.dropout(hidden)
            hidden = self.conv2(hidden, edge_index).relu()
            hidden = self.dropout(hidden)
            return self.out(hidden).squeeze(-1)

    if model_name == "graphsage":
        return GraphSAGERegressor().to(device)
    if model_name == "gat":
        return GATRegressor().to(device)
    raise ValueError(f"Unsupported PyG model: {model_name}")


def score_batches(model, edge_index, batches: list[tuple], clip_predictions: bool = True) -> float:
    torch, nn, _, _ = require_pyg()
    loss_fn = nn.L1Loss()
    model.eval()
    with torch.no_grad():
        scores = []
        for x, y, _ in batches:
            pred = model(x, edge_index)
            scores.append(loss_fn(pred.clamp_min(0) if clip_predictions else pred, y).item())
        return float(np.mean(scores))


def train_loop(
    model,
    edge_index,
    train_batches: list[tuple],
    val_batches: list[tuple],
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    validation_clip: bool = True,
) -> dict[str, Any]:
    torch, nn, _, _ = require_pyg()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.L1Loss()
    best: tuple[float, dict[str, Any], int] | None = None
    stale = 0
    history = []
    for epoch in range(epochs):
        model.train()
        for x, y, _ in train_batches:
            optimizer.zero_grad()
            loss = loss_fn(model(x, edge_index), y)
            loss.backward()
            optimizer.step()
        val_mae = score_batches(model, edge_index, val_batches, clip_predictions=validation_clip)
        if not np.isfinite(val_mae):
            raise ValueError("Non-finite validation MAE")
        history.append({"epoch": epoch, "validation_mae": val_mae})
        if best is None or val_mae < best[0] - 1e-6:
            best = (val_mae, {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}, epoch)
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best is None:
        raise RuntimeError("No PyG training batches were available")
    model.load_state_dict(best[1])
    return {"validation_mae": float(best[0]), "best_epoch": int(best[2]),
            "epochs_run": len(history), "hit_epoch_limit": len(history) == epochs,
            "history": history}


def evaluate_split(model, edge_index, batches: list[tuple], model_name: str, seed: int) -> pd.DataFrame:
    torch, _, _, _ = require_pyg()
    rows = []
    model.eval()
    with torch.no_grad():
        for x, _, meta in batches:
            pred = model(x, edge_index).detach().cpu().numpy()
            rows.append(prediction_frame(meta, pred, model_name, seed))
    return pd.concat(rows, ignore_index=True)


def metrics_for(predictions: pd.DataFrame, model_name: str, horizon: int, lag_window: int, seed: int) -> pd.DataFrame:
    rows = []
    for split, part in predictions.groupby("split", sort=True):
        error = part["y_pred"] - part["y_true"]
        abs_error = error.abs()
        rows.append(
            {
                "model": model_name,
                "horizon": horizon,
                "lag_window": lag_window,
                "seed": seed,
                "split": split,
                "mae": mean_absolute_error(part["y_true"], part["y_pred"]),
                "rmse": root_mean_squared_error(part["y_true"], part["y_pred"]),
                "bias": float(error.mean()),
                "median_ae": float(abs_error.median()),
                "p90_ae": float(abs_error.quantile(0.9)),
                "observations": int(len(part)),
            }
        )
    return pd.DataFrame(rows)


def run_training(
    config: Config,
    horizon: int,
    lag_window: int,
    seed: int,
    model_name: str,
    out_dir: Path,
    edge_path: Path | None = None,
    hidden_channels: int = 64,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    dropout: float = 0.1,
    heads: int = 2,
    epochs: int = 300,
    patience: int = 40,
    device: str = "auto",
    force: bool = False,
    write_outputs: bool = True,
    evaluate_test: bool = True,
    validation_clip: bool = True,
) -> dict[str, Any]:
    ensure_requested(config, horizon, lag_window)
    set_seed(seed)
    device_obj = device_from(device)
    frame, manifest = load_data(horizon, lag_window)
    feature_columns = columns_for(manifest, "xgb_tabular")
    node_order = sorted(frame["node_id"].astype(str).unique())
    edge_path = edge_path or OUT / "graph" / "projected_edges.parquet"
    edge_index = load_edge_index(edge_path, node_order, device_obj)
    snapshots, mean, std = build_snapshots(frame, feature_columns, node_order, device_obj)
    model = build_model(model_name, len(feature_columns), hidden_channels, dropout, heads, device_obj)
    best = train_loop(
        model,
        edge_index,
        snapshots["train"],
        snapshots["val"],
        learning_rate,
        weight_decay,
        epochs,
        patience,
        validation_clip=validation_clip,
    )
    if not evaluate_test:
        if write_outputs:
            raise ValueError("Validation-only trials must use write_outputs=False")
        return {"model": model_name, "horizon": horizon, "lag_window": lag_window,
                "seed": seed, **best}
    predictions = pd.concat(
        [
            evaluate_split(model, edge_index, snapshots["val"], model_name, seed),
            evaluate_split(model, edge_index, snapshots["test"], model_name, seed),
        ],
        ignore_index=True,
    )
    metrics = metrics_for(predictions, model_name, horizon, lag_window, seed)
    result = {
        "model": model_name,
        "horizon": horizon,
        "lag_window": lag_window,
        "seed": seed,
        "validation_mae": best["validation_mae"],
        "test_mae": float(metrics.loc[metrics["split"].eq("test"), "mae"].iloc[0]),
        "test_rmse": float(metrics.loc[metrics["split"].eq("test"), "rmse"].iloc[0]),
        "best_epoch": best["best_epoch"],
        "epochs_run": best["epochs_run"],
        "hit_epoch_limit": best["hit_epoch_limit"],
        "validation_clip": validation_clip,
        "parameters": {
            "hidden_channels": hidden_channels,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "heads": heads,
            "epochs": epochs,
            "patience": patience,
            "device": str(device_obj),
        },
    }
    if not write_outputs:
        return result

    pred_path = out_dir / "predictions" / model_name / f"h{horizon}_l{lag_window}_seed{seed}.parquet"
    run_dir = out_dir / "models" / model_name / f"h{horizon}_l{lag_window}_seed{seed}"
    refuse_overwrite(pred_path, force)
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(pred_path, index=False)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    torch, _, _, _ = require_pyg()
    torch.save(model.state_dict(), run_dir / "model.pt")
    pd.DataFrame(best["history"]).to_csv(run_dir / "learning_curve.csv", index=False)
    write_json(
        run_dir / "run_manifest.json",
        {
            **result,
            "feature_columns": feature_columns,
            "train_feature_mean": mean.to_dict(),
            "train_feature_std": std.to_dict(),
            "config_sha256": config_fingerprint(config),
            "feature_store_sha256": file_sha256(feature_path(horizon, lag_window)),
            "edge_path": str(edge_path),
            "edge_sha256": file_sha256(edge_path),
            "prediction_path": str(pred_path),
        },
    )
    result["prediction_path"] = str(pred_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train additive PyTorch Geometric GraphSAGE/GAT SG-24 baselines.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--lag-window", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", choices=["graphsage", "gat"], required=True)
    parser.add_argument("--edge-path", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    out_dir = args.out_dir or revision_root(config) / "pyg_gnn"
    result = run_training(
        config=config,
        horizon=args.horizon,
        lag_window=args.lag_window,
        seed=args.seed,
        model_name=args.model,
        out_dir=out_dir,
        edge_path=args.edge_path,
        hidden_channels=args.hidden_channels,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        heads=args.heads,
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
        force=args.force,
    )
    print(result["prediction_path"])


if __name__ == "__main__":
    main()
