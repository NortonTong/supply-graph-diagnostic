from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from focused_audit.common import Config, OUT, config_path, refuse_overwrite, revision_root, write_json


def density_label(density: float) -> str:
    return f"density_{int(round(density * 100)):03d}"


def sparsify_edges(edges: pd.DataFrame, density: float, node_count: int) -> tuple[pd.DataFrame, dict]:
    if density <= 0 or density > 1:
        raise ValueError("Density must be in (0, 1]")
    possible_edges = node_count * (node_count - 1) // 2
    target_edges = min(len(edges), max(1, int(round(possible_edges * density))))
    ordered = edges.copy()
    ordered["relation_count"] = ordered["relations"].astype(str).str.count(r"\|") + 1
    ordered = ordered.sort_values(
        ["weight", "relation_count", "source", "target"],
        ascending=[False, False, True, True],
        kind="mergesort",
    )
    selected = ordered.head(target_edges).drop(columns=["relation_count"]).sort_values(["source", "target"]).reset_index(drop=True)
    summary = {
        "requested_density": float(density),
        "nodes": int(node_count),
        "possible_edges": int(possible_edges),
        "original_edges": int(len(edges)),
        "target_edges": int(target_edges),
        "selected_edges": int(len(selected)),
        "actual_density": float(len(selected) / possible_edges),
        "weighted_edges": int(selected["weight"].sum()) if not selected.empty else 0,
        "selection_rule": "sort by edge weight, relation count, source, target; retain prefix",
    }
    return selected, summary


def build_one(config: Config, density: float, out_dir: Path, force: bool) -> tuple[Path, Path]:
    metadata = pd.read_parquet(OUT / "preprocessed" / "metadata.parquet")
    edges = pd.read_parquet(OUT / "graph" / "projected_edges.parquet")
    selected, summary = sparsify_edges(edges, density, int(metadata["node_id"].nunique()))
    label = density_label(density)
    edge_path = out_dir / "graphs" / f"projected_{label}.parquet"
    summary_path = out_dir / "graphs" / f"projected_{label}.json"
    refuse_overwrite(edge_path, force)
    refuse_overwrite(summary_path, force)
    edge_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(edge_path, index=False)
    write_json(summary_path, summary)
    return edge_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic SG-24 projected-graph sparsification slices.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--density", type=float, action="append", dest="densities")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    out_dir = args.out_dir or revision_root(config) / "sparsification"
    densities = args.densities or list(config.sparsification_densities)
    paths = [build_one(config, float(density), out_dir, args.force) for density in densities]
    for edge_path, _ in paths:
        print(edge_path)


if __name__ == "__main__":
    main()
