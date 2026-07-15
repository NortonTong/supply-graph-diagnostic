from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from focused_audit.common import OUT, config_path, refuse_overwrite, write_json
from focused_audit.preprocessing import make_graph

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=config_path()); parser.add_argument("--force", action="store_true")
    args = parser.parse_args(); args.config.read_text(encoding="utf-8")
    edge_path = OUT / "graph" / "projected_edges.parquet"; refuse_overwrite(edge_path, args.force)
    metadata = pd.read_parquet(OUT / "preprocessed" / "metadata.parquet")
    memberships = json.loads((OUT / "preprocessed" / "memberships.json").read_text(encoding="utf-8"))
    graph, edges = make_graph(metadata, memberships); edge_path.parent.mkdir(parents=True, exist_ok=True); edges.to_parquet(edge_path, index=False)
    write_json(OUT / "graph" / "projected_graph.json", {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(), "relations": ["group", "sub_group", "plant", "storage_location"], "weighted_edges": int(edges.weight.sum())})
    print(edge_path)
if __name__ == "__main__": main()
