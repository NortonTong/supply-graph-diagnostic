from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning

from focused_audit.common import OPERATIONS, OUT, RAW, RELATIONS, Config, frame_fingerprint, write_json

warnings.filterwarnings("ignore", category=PerformanceWarning)

TEMPORAL_FILES = {
    "sales_order": "Sales Order.csv",
    "production": "Production.csv",
    "delivery": "Delivery To distributor.csv",
    "factory_issue": "Factory Issue.csv",
}


def load_metadata() -> tuple[pd.DataFrame, dict[str, dict[str, tuple[str, ...]]]]:
    index = pd.read_csv(RAW / "Nodes" / "NodesIndex.csv").rename(columns={"Node": "node_id", "NodeIndex": "node_index"})
    index = index.dropna(subset=["node_id"]).drop_duplicates("node_id", keep="first")
    group = pd.read_csv(RAW / "Nodes" / "Node Types (Product Group and Subgroup).csv").rename(
        columns={"Node": "node_id", "Group": "group", "Sub-Group": "sub_group"})
    location = pd.read_csv(RAW / "Nodes" / "Nodes Type (Plant & Storage).csv").rename(
        columns={"Node": "node_id", "Plant": "plant", "Storage Location": "storage_location"})
    metadata = index[["node_id", "node_index"]].copy()
    memberships: dict[str, dict[str, tuple[str, ...]]] = {}
    for node in metadata["node_id"].astype(str):
        memberships[node] = {}
        for relation, table in (("group", group), ("sub_group", group), ("plant", location), ("storage_location", location)):
            values = table.loc[table["node_id"].astype(str) == node, relation].dropna().astype(str).unique()
            memberships[node][relation] = tuple(sorted(values))
    for relation in RELATIONS:
        universe = sorted({value for item in memberships.values() for value in item[relation]})
        for value in universe:
            safe = "".join(c if c.isalnum() else "_" for c in value)
            metadata[f"meta_{relation}__{safe}"] = metadata["node_id"].astype(str).map(
                lambda node, r=relation, v=value: int(v in memberships[node][r]))
    metadata["node_id"] = metadata["node_id"].astype(str)
    return metadata, memberships


def read_temporal(operation: str) -> pd.DataFrame:
    path = RAW / "Temporal Data" / "Unit" / TEMPORAL_FILES[operation]
    frame = pd.read_csv(path)
    if "Date" not in frame:
        raise ValueError(f"Date column missing from {path}")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    value_columns = [c for c in frame if c != "Date"]
    numeric = frame[value_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad = int(numeric.isna().sum().sum())
        raise ValueError(f"{path} contains {bad} missing/non-numeric cells")
    frame[value_columns] = numeric
    return frame.melt(id_vars="Date", var_name="node_id", value_name=operation).rename(columns={"Date": "date"})


def validate_raw() -> dict:
    metadata, memberships = load_metadata()
    temporal = {name: read_temporal(name) for name in OPERATIONS}
    reference = temporal["sales_order"]
    reference_keys = set(zip(reference["date"], reference["node_id"]))
    for name, frame in temporal.items():
        if frame.duplicated(["date", "node_id"]).any():
            raise ValueError(f"Duplicate product-date keys in {name}")
        if set(zip(frame["date"], frame["node_id"])) != reference_keys:
            raise ValueError(f"Temporal key mismatch in {name}")
    temporal_nodes = set(reference["node_id"].astype(str))
    metadata_nodes = set(metadata["node_id"])
    excluded = sorted(temporal_nodes - metadata_nodes)
    if excluded != ["POP001L12P.1"]:
        raise ValueError(f"Unexpected temporal-only products: {excluded}")
    usable = sorted(temporal_nodes & metadata_nodes)
    dates = sorted(reference["date"].unique())
    if len(usable) != 40 or len(dates) != 221:
        raise ValueError(f"Expected 40 usable products and 221 dates, found {len(usable)} and {len(dates)}")
    return {
        "temporal_products": len(temporal_nodes), "metadata_products": len(metadata_nodes),
        "clean_products": len(usable), "excluded_temporal_only": excluded,
        "days": len(dates), "date_min": str(pd.Timestamp(dates[0]).date()),
        "date_max": str(pd.Timestamp(dates[-1]).date()),
        "unique_relations": {r: len({x for m in memberships.values() for x in m[r]}) for r in RELATIONS},
    }


def make_panel() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    metadata, memberships = load_metadata()
    panel = read_temporal("sales_order")
    for operation in OPERATIONS[1:]:
        panel = panel.merge(read_temporal(operation), on=["date", "node_id"], how="inner", validate="one_to_one")
    usable = set(metadata["node_id"])
    panel = panel[panel["node_id"].isin(usable)].sort_values(["node_id", "date"]).reset_index(drop=True)
    if panel.duplicated(["node_id", "date"]).any() or panel[list(OPERATIONS)].isna().any().any():
        raise ValueError("Panel key or missing-value invariant failed")
    return panel, metadata, memberships


def make_graph(metadata: pd.DataFrame, memberships: dict) -> tuple[nx.Graph, pd.DataFrame]:
    graph = nx.Graph()
    graph.add_nodes_from(metadata["node_id"].astype(str))
    rows = []
    for left, right in itertools.combinations(sorted(graph.nodes), 2):
        relations = tuple(r for r in RELATIONS if set(memberships[left][r]) & set(memberships[right][r]))
        if relations:
            graph.add_edge(left, right, relations=relations, weight=len(relations))
            rows.append({"source": left, "target": right, "relations": "|".join(relations), "weight": len(relations)})
    return graph, pd.DataFrame(rows)


def topology_features(graph: nx.Graph) -> pd.DataFrame:
    out = pd.DataFrame({"node_id": sorted(graph.nodes)})
    out["graph_degree"] = out["node_id"].map(dict(graph.degree()))
    out["graph_weighted_degree"] = out["node_id"].map(dict(graph.degree(weight="weight")))
    for relation in RELATIONS:
        out[f"graph_degree_{relation}"] = out["node_id"].map(
            lambda node: sum(relation in graph.edges[node, neighbor]["relations"] for neighbor in graph.neighbors(node)))
    out["graph_pagerank"] = out["node_id"].map(nx.pagerank(graph, weight="weight"))
    out["graph_betweenness"] = out["node_id"].map(nx.betweenness_centrality(graph, weight="weight"))
    out["graph_clustering"] = out["node_id"].map(nx.clustering(graph, weight="weight"))
    return out


def split_boundaries(panel: pd.DataFrame, config: Config) -> tuple[pd.Timestamp, pd.Timestamp]:
    dates = np.array(sorted(panel["date"].unique()))
    train_end = pd.Timestamp(dates[int(np.floor(len(dates) * config.train_ratio)) - 1])
    val_end = pd.Timestamp(dates[int(np.floor(len(dates) * (config.train_ratio + config.validation_ratio))) - 1])
    return train_end, val_end


def make_features(panel: pd.DataFrame, metadata: pd.DataFrame, graph: nx.Graph, config: Config,
                  horizon: int, lag_window: int) -> tuple[pd.DataFrame, dict]:
    frame = panel.sort_values(["node_id", "date"]).copy()
    grouped = frame.groupby("node_id", sort=False)
    own_lags, own_roll = [], []
    for operation in OPERATIONS:
        for lag in range(1, lag_window + 1):
            name = f"own_{operation}_lag{lag}"
            frame[name] = grouped[operation].shift(lag)
            own_lags.append(name)
        shifted = grouped[operation].shift(1)
        for statistic in ("mean", "std", "min", "max"):
            name = f"own_{operation}_roll{lag_window}_{statistic}"
            frame[name] = shifted.groupby(frame["node_id"]).transform(
                lambda values, s=statistic: getattr(values.rolling(lag_window, min_periods=lag_window), s)())
            own_roll.append(name)
    sales = frame.pivot(index="date", columns="node_id", values="sales_order")
    neighbor_columns = []
    for relation in RELATIONS:
        for lag in (x for x in config.neighbor_lags if x <= lag_window):
            shifted = sales.shift(lag)
            values = {}
            for node in graph.nodes:
                neighbors = [n for n in graph.neighbors(node) if relation in graph.edges[node, n]["relations"]]
                values[node] = shifted[neighbors].mean(axis=1) if neighbors else pd.Series(np.nan, index=shifted.index)
            name = f"neighbor_{relation}_sales_mean_lag{lag}"
            long = pd.DataFrame(values).rename_axis("date").reset_index().melt("date", var_name="node_id", value_name=name)
            frame = frame.merge(long, on=["date", "node_id"], how="left", validate="one_to_one")
            neighbor_columns.append(name)
    frame["target"] = grouped["sales_order"].shift(-horizon)
    frame["target_date"] = grouped["date"].shift(-horizon)
    frame["forecast_origin"] = frame["date"]
    frame["horizon"], frame["lag_window"] = horizon, lag_window
    frame["day_of_week"], frame["month"] = frame["date"].dt.dayofweek, frame["date"].dt.month
    meta_columns = [c for c in metadata if c.startswith("meta_")]
    frame = frame.merge(metadata[["node_id"] + meta_columns], on="node_id", how="left", validate="many_to_one")
    topology = topology_features(graph)
    graph_columns = [c for c in topology if c != "node_id"]
    frame = frame.merge(topology, on="node_id", how="left", validate="many_to_one")
    required = own_lags + own_roll + ["target"]
    frame = frame.dropna(subset=required).copy()
    train_end, val_end = split_boundaries(panel, config)
    frame["split"] = np.select(
        [frame["target_date"] <= train_end, frame["target_date"] <= val_end], ["train", "val"], default="test")
    frame = frame.drop(columns=["date"] + list(OPERATIONS)).sort_values(["target_date", "node_id"]).reset_index(drop=True)
    groups = {
        "own_history": own_lags + own_roll,
        "calendar": ["day_of_week", "month"],
        "metadata": meta_columns,
        "static_graph": graph_columns,
        "neighbor_graph": neighbor_columns,
    }
    manifest = {
        "horizon": horizon, "lag_window": lag_window,
        "split_boundaries": {"train_end": str(train_end.date()), "validation_end": str(val_end.date())},
        "feature_groups": groups, "rows": len(frame),
        "row_fingerprint": frame_fingerprint(frame, ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]),
    }
    return frame, manifest
