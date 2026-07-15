from __future__ import annotations

import argparse

from _experiment_runner import ensure_selected_feature_stores, run_final_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final-paper SG-24 dataset and projected-graph summary tables.")
    parser.add_argument("--force", action="store_true", help="Rebuild intermediate panel, graph, and selected feature stores.")
    args = parser.parse_args()

    ensure_selected_feature_stores(force=args.force)
    run_final_analysis("dataset_graph_summary")


if __name__ == "__main__":
    main()
