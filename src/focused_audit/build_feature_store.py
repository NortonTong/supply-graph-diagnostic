from __future__ import annotations
import argparse, json
from pathlib import Path
import networkx as nx
import pandas as pd
from focused_audit.common import Config, config_path, ensure_requested, feature_path, manifest_path, refuse_overwrite, write_json
from focused_audit.preprocessing import make_features

def load_graph() -> nx.Graph:
    edges = pd.read_parquet(feature_path(0, 0).parents[1] / "graph" / "projected_edges.parquet")
    graph = nx.Graph()
    metadata = pd.read_parquet(feature_path(0, 0).parents[1] / "preprocessed" / "metadata.parquet")
    graph.add_nodes_from(metadata.node_id.astype(str))
    for row in edges.itertuples(index=False): graph.add_edge(row.source, row.target, relations=tuple(row.relations.split("|")), weight=int(row.weight))
    return graph

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=config_path()); parser.add_argument("--horizon", type=int, required=True); parser.add_argument("--lag-window", type=int, required=True); parser.add_argument("--force", action="store_true")
    args = parser.parse_args(); config = Config.load(args.config); ensure_requested(config, args.horizon, args.lag_window)
    path = feature_path(args.horizon, args.lag_window); refuse_overwrite(path, args.force)
    root = path.parents[1]; panel = pd.read_parquet(root / "preprocessed" / "panel.parquet"); metadata = pd.read_parquet(root / "preprocessed" / "metadata.parquet")
    frame, manifest = make_features(panel, metadata, load_graph(), config, args.horizon, args.lag_window)
    path.parent.mkdir(parents=True, exist_ok=True); frame.to_parquet(path, index=False); write_json(manifest_path(args.horizon, args.lag_window), manifest); print(path)
if __name__ == "__main__": main()
