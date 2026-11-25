"""Graph neural networks for the added graph study (PyTorch, dense 40-node snapshots).

Both models share one design so that the graph is the only difference between a model
and its no-graph twin:

* Inputs per product and origin are exactly the ``xgb_calendar`` row: own operation
  lags and rolling summaries, metadata, origin calendar, target-date calendar and
  holidays, and weekday-aligned history. Operation-valued inputs are divided by the
  product's recent 28-day sales level (known at t-1) and log-transformed; every column is
  then standardized on training rows. Missing values become zero, as in the paper.
* The output is a scaled correction to the holiday-aware weekday baseline ``b``:
  ``forecast = b + s * delta``, with ``s`` the recent sales level plus one. The loss is
  MAE in sales units (divided by a constant), so the target estimand is the paper's MAE.
* One snapshot holds the 40 products of one origin, so messages only mix products at the
  same origin (the paper's GNN contract). Training is full-batch Adam with early stopping
  on validation MAE and the best validation checkpoint restored.

``HierSubgroupGNN`` pools products into sub-group nodes, forecasts each sub-group total,
passes the sub-group state back to its products, and reconciles product forecasts toward
the sub-group total with a learned weight. An occurrence head is trained jointly and sets
a product's forecast to zero when it predicts no order with probability >= 0.5 (the MAE-
optimal rule). The twin replaces sub-groups with singletons.

``RelationalSTGNN`` encodes each product's 4 x L operation history with a temporal
convolution, then applies one attention message-passing layer per relation (sub-group,
group, plant, storage location) with its own weights and a learned gate. The twin uses
an empty graph, so no messages arrive.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from focused_audit.calendar_features import weekday_baseline
from focused_audit.common import OPERATIONS


@dataclass
class Snapshots:
    origins: list[pd.Timestamp]
    nodes: list[str]
    split: np.ndarray            # (O,) split label per origin
    x: torch.Tensor              # (O, N, F) standardized inputs
    seq: torch.Tensor            # (O, N, 4, L) standardized operation history, oldest first
    y: torch.Tensor              # (O, N) target sales
    base: torch.Tensor           # (O, N) weekday baseline
    scale: torch.Tensor          # (O, N) recent sales level + 1
    rows: pd.DataFrame           # feature-store rows in (origin, node) order
    columns: list[str]


def _value_column(column: str) -> bool:
    return column.startswith("own_") and not column.endswith("_std") or column in {
        "wd_sales_last", "wd_sales_mean2", "wd_sales_mean4", "wd_sales_median4"}


def build_snapshots(frame: pd.DataFrame, columns: list[str], lag_window: int, new_config: dict) -> Snapshots:
    """Turn calendar-feature rows into dense per-origin tensors with leakage-safe scaling."""
    frame = frame.sort_values(["forecast_origin", "node_id"], kind="mergesort").reset_index(drop=True)
    nodes = sorted(frame["node_id"].astype(str).unique())
    counts = frame.groupby("forecast_origin")["node_id"].nunique()
    frame = frame[frame["forecast_origin"].isin(counts[counts == len(nodes)].index)].reset_index(drop=True)
    origins = sorted(pd.Timestamp(x) for x in frame["forecast_origin"].unique())
    o, n = len(origins), len(nodes)
    scale = frame["recent_sales_mean"].fillna(0.0).to_numpy(float) + 1.0
    values = frame[columns].astype(float).copy()
    for column in columns:
        if _value_column(column):
            values[column] = np.log1p(np.maximum(values[column].to_numpy(float), 0.0) / scale)
        elif column.endswith("_std") and column.startswith("own_"):
            values[column] = values[column].to_numpy(float) / scale
    values["log_level"] = np.log(scale)
    train = frame["split"].eq("train").to_numpy()
    mean, std = values[train].mean(), values[train].std().replace(0.0, 1.0).fillna(1.0)
    standardized = ((values - mean) / std).fillna(0.0)
    feature_columns = list(standardized.columns)
    x = standardized.to_numpy(np.float32).reshape(o, n, len(feature_columns))
    lag_columns = [f"own_{op}_lag{lag}" for op in OPERATIONS for lag in range(lag_window, 0, -1)]
    seq = standardized[lag_columns].to_numpy(np.float32).reshape(o, n, len(OPERATIONS), lag_window)
    split = frame.groupby("forecast_origin", sort=True)["split"].first().to_numpy()
    return Snapshots(
        origins=origins, nodes=nodes, split=split, x=torch.from_numpy(x), seq=torch.from_numpy(seq),
        y=torch.tensor(frame["target"].to_numpy(np.float32).reshape(o, n)),
        base=torch.tensor(weekday_baseline(frame, new_config).astype(np.float32).reshape(o, n)),
        scale=torch.tensor(scale.astype(np.float32).reshape(o, n)), rows=frame, columns=feature_columns)


class MLP(nn.Sequential):
    def __init__(self, inputs: int, hidden: int, dropout: float) -> None:
        super().__init__(nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU())


class HierSubgroupGNN(nn.Module):
    def __init__(self, features: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.encoder = MLP(features, hidden, dropout)
        self.group_update = MLP(hidden, hidden, dropout)
        self.to_product = nn.Linear(hidden, hidden)
        self.product_head = nn.Linear(hidden, 1)
        self.group_head = nn.Linear(hidden, 1)
        self.occurrence_head = nn.Linear(hidden, 1)
        self.reconcile_logit = nn.Parameter(torch.zeros(()))
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch: dict, membership: torch.Tensor) -> dict:
        """membership: (N, G) one-hot product-to-group matrix."""
        h = self.encoder(batch["x"])                                         # (O, N, d)
        sizes = membership.sum(0).clamp(min=1.0)                             # (G,)
        z = self.group_update(torch.einsum("ong,ond->ogd", membership.expand(h.shape[0], -1, -1), h) / sizes[None, :, None])
        back = torch.einsum("ng,ogd->ond", membership, z)                     # group state of each product
        h = h + torch.relu(self.to_product(self.dropout(back)))
        base, scale = batch["base"], batch["scale"]
        product = base + scale * self.product_head(h).squeeze(-1)            # (O, N)
        group_base = base @ membership                                        # (O, G)
        group_scale = scale @ membership
        group = group_base + group_scale * self.group_head(z).squeeze(-1)    # (O, G)
        incoherence = group - product @ membership                            # (O, G)
        share = scale / (group_scale @ membership.T)                          # (O, N)
        weight = torch.sigmoid(self.reconcile_logit)
        reconciled = product + weight * share * (incoherence @ membership.T)
        return {"forecast": reconciled, "group": group, "occurrence_logit": self.occurrence_head(h).squeeze(-1)}


class RelationAttention(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.source = nn.Linear(hidden, 1, bias=False)
        self.target = nn.Linear(hidden, 1, bias=False)

    def forward(self, h: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        v = self.value(h)                                                     # (O, N, d)
        scores = nn.functional.leaky_relu(self.target(v) + self.source(v).transpose(1, 2), 0.2)  # (O, N, N)
        mask = (adjacency[None] > 0).to(scores.dtype)
        # Finite masking keeps gradients defined for products with no neighbours in a relation.
        attention = torch.softmax(scores.masked_fill(mask == 0, -1e9), dim=-1) * mask
        return attention @ v


class RelationalSTGNN(nn.Module):
    def __init__(self, features: int, operations: int, hidden: int, dropout: float, relations: list[str]) -> None:
        super().__init__()
        self.relations = list(relations)
        self.static = MLP(features, hidden, dropout)
        self.temporal = nn.Sequential(nn.Conv1d(operations, hidden, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
        self.temporal_pool = nn.Linear(2 * hidden, hidden)
        self.mix = nn.Linear(2 * hidden, hidden)
        self.attention = nn.ModuleDict({r: RelationAttention(hidden) for r in self.relations})
        self.gate_logits = nn.Parameter(torch.zeros(len(self.relations)))
        self.update = MLP(hidden, hidden, dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, batch: dict, adjacency: dict[str, torch.Tensor]) -> dict:
        o, n = batch["x"].shape[:2]
        seq = batch["seq"].reshape(o * n, *batch["seq"].shape[2:])
        temporal = self.temporal(seq)                                         # (O*N, d, L)
        temporal = torch.relu(self.temporal_pool(torch.cat([temporal.mean(-1), temporal[..., -1]], dim=-1)))
        h = torch.relu(self.mix(torch.cat([self.static(batch["x"]), temporal.reshape(o, n, -1)], dim=-1)))
        gates = torch.sigmoid(self.gate_logits)
        messages = sum(gates[k] * self.attention[r](h, adjacency[r]) for k, r in enumerate(self.relations))
        h = self.update(h + messages)
        return {"forecast": batch["base"] + batch["scale"] * self.head(h).squeeze(-1)}


def tensors(snaps: Snapshots, split: str) -> dict:
    mask = torch.tensor(snaps.split == split)
    return {"x": snaps.x[mask], "seq": snaps.seq[mask], "y": snaps.y[mask], "base": snaps.base[mask], "scale": snaps.scale[mask]}


def predict(model: nn.Module, batch: dict, structure) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = model(batch, structure)
        forecast = out["forecast"].clamp(min=0.0)
        if "occurrence_logit" in out:
            forecast = torch.where(torch.sigmoid(out["occurrence_logit"]) < 0.5, torch.zeros_like(forecast), forecast)
    return forecast.numpy()


def loss_fn(out: dict, batch: dict, membership: torch.Tensor | None, unit: float, spec: dict) -> torch.Tensor:
    loss = (out["forecast"] - batch["y"]).abs().mean() / unit
    if "group" in out:
        sizes = membership.sum(0)
        group_loss = (out["group"] - batch["y"] @ membership).abs().mean() / (unit * float(sizes.mean()))
        occurrence = nn.functional.binary_cross_entropy_with_logits(out["occurrence_logit"], (batch["y"] > 0).float())
        loss = loss + spec["group_loss_weight"] * group_loss + spec["occurrence_loss_weight"] * occurrence
    return loss


def fit(model: nn.Module, snaps: Snapshots, structure, spec: dict, seed: int) -> tuple[nn.Module, dict]:
    """Full-batch Adam, early stopping on validation MAE, best checkpoint restored."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    train, val = tensors(snaps, "train"), tensors(snaps, "val")
    membership = structure if isinstance(structure, torch.Tensor) else None
    unit = float(train["scale"].mean())
    optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"])
    best, best_state, best_epoch, waited = np.inf, None, -1, 0
    for epoch in range(int(spec["epochs"])):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(train, structure), train, membership, unit, spec)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        score = float(np.abs(predict(model, val, structure) - val["y"].numpy()).mean())
        if score < best - 1e-6:
            best, best_state, best_epoch, waited = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= int(spec["patience"]):
                break
    model.load_state_dict(best_state)
    return model, {"best_validation_mae": best, "best_epoch": best_epoch, "epochs_run": epoch + 1}


def scored_predictions(model: nn.Module, snaps: Snapshots, structure) -> tuple[pd.DataFrame, np.ndarray]:
    """Predictions for validation and test rows, aligned to the feature-store rows."""
    keep = np.isin(snaps.split, ["val", "test"])
    batch = {k: v[torch.tensor(keep)] for k, v in {"x": snaps.x, "seq": snaps.seq, "base": snaps.base, "scale": snaps.scale}.items()}
    forecast = predict(model, batch, structure).reshape(-1)
    rows = snaps.rows[snaps.rows["forecast_origin"].isin([o for o, k in zip(snaps.origins, keep) if k])]
    return rows, forecast
