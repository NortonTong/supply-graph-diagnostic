from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import pandas as pd

from focused_audit.common import Config, RELATIONS, config_path, refuse_overwrite, revision_root, write_json
from focused_audit.preprocessing import make_graph, make_panel


def relation_summary(graph: nx.Graph) -> pd.DataFrame:
    rows = []
    for relation in RELATIONS:
        degrees = {
            node: sum(relation in graph.edges[node, neighbor]["relations"] for neighbor in graph.neighbors(node))
            for node in graph.nodes
        }
        rows.append(
            {
                "relation": relation,
                "edge_count": int(sum(degrees.values()) // 2),
                "mean_degree": float(pd.Series(degrees).mean()),
                "max_degree": int(max(degrees.values())),
                "isolated_nodes": int(sum(value == 0 for value in degrees.values())),
            }
        )
    return pd.DataFrame(rows)


def overlap_summary(edges: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame(columns=["relation_count", "edge_count"])
    out = edges.groupby("weight", as_index=False).agg(edge_count=("weight", "size"))
    return out.rename(columns={"weight": "relation_count"}).sort_values("relation_count")


def availability_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "feature_family": "metadata",
                "source": "static product metadata",
                "forecast_time_available": "yes",
                "leakage_control": "metadata is joined by product id and does not depend on future demand",
            },
            {
                "feature_family": "static_graph",
                "source": "metadata-derived projected graph",
                "forecast_time_available": "yes",
                "leakage_control": "topology uses only static relation memberships",
            },
            {
                "feature_family": "own_history",
                "source": "lagged product operation histories",
                "forecast_time_available": "yes, t-1 and earlier",
                "leakage_control": "all lags and rolling windows are shifted before the forecast origin",
            },
            {
                "feature_family": "neighbor_graph",
                "source": "lagged neighbor demand over metadata-derived graph",
                "forecast_time_available": "yes, t-1 and earlier",
                "leakage_control": "neighbor aggregates use shifted sales histories only",
            },
            {
                "feature_family": "target",
                "source": "future sales order at target date",
                "forecast_time_available": "no",
                "leakage_control": "excluded from features and used only as supervised label",
            },
        ]
    )


def write_report(path: Path, summary: dict, relation: pd.DataFrame, overlap: pd.DataFrame) -> None:
    relation_lines = "\n".join(
        f"- {row.relation}: {int(row.edge_count)} edges, mean degree {row.mean_degree:.2f}"
        for row in relation.itertuples(index=False)
    )
    overlap_lines = "\n".join(
        f"- {int(row.relation_count)} relation(s): {int(row.edge_count)} product-pair edges"
        for row in overlap.itertuples(index=False)
    )
    lines = [
        "# SG-24 graph-construction report",
        "",
        "The projected graph is an undirected product-product graph built from static metadata memberships.",
        "Each product pair receives one edge when it shares at least one relation value across group, sub_group, plant, or storage_location.",
        "Overlapping relations are combined as one edge with integer weight equal to the number of shared relation types.",
        "",
        "## Overall graph",
        "",
        f"- Nodes: {summary['nodes']}",
        f"- Unique projected edges: {summary['edges']}",
        f"- Possible undirected edges: {summary['possible_edges']}",
        f"- Density: {summary['density']:.6f}",
        f"- Average degree: {summary['average_degree']:.6f}",
        f"- Relation-weighted edge count: {summary['weighted_edges']}",
        "",
        "## Relation-specific edge counts",
        "",
        relation_lines,
        "",
        "## Overlapping relation weights",
        "",
        overlap_lines,
        "",
        "## Forecast-time availability",
        "",
        "The CSV availability table emitted with this report documents which feature families are static, lagged, or target-only.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reviewer-facing SG-24 graph-construction documentation.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    out_dir = args.out_dir or revision_root(config) / "graph_construction"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel, metadata, memberships = make_panel()
    _ = panel
    graph, edges = make_graph(metadata, memberships)
    possible_edges = graph.number_of_nodes() * (graph.number_of_nodes() - 1) // 2
    summary = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "possible_edges": possible_edges,
        "density": float(graph.number_of_edges() / possible_edges),
        "average_degree": float(sum(dict(graph.degree()).values()) / graph.number_of_nodes()),
        "relations": list(RELATIONS),
        "weighted_edges": int(edges["weight"].sum()) if not edges.empty else 0,
        "edge_weight_rule": "one undirected edge per product pair; weight is number of shared relation types",
    }
    relation = relation_summary(graph)
    overlap = overlap_summary(edges)
    availability = availability_table()

    outputs = [
        out_dir / "projected_edges_with_relations.csv",
        out_dir / "relation_edge_summary.csv",
        out_dir / "overlap_edge_summary.csv",
        out_dir / "temporal_availability_table.csv",
        out_dir / "graph_construction_summary.json",
        out_dir / "graph_construction_report.md",
    ]
    for path in outputs:
        refuse_overwrite(path, args.force)
    edges.to_csv(outputs[0], index=False)
    relation.to_csv(outputs[1], index=False)
    overlap.to_csv(outputs[2], index=False)
    availability.to_csv(outputs[3], index=False)
    write_json(outputs[4], summary)
    write_report(outputs[5], summary, relation, overlap)
    print(out_dir / "graph_construction_report.md")


if __name__ == "__main__":
    main()
