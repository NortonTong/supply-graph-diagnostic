from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ensure_main_benchmark, run_module, selected_settings

NULLS = {"hier_subgroup_gnn": ("random_groups",), "relational_stgnn": ("random", "degree_preserving", "permuted")}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the added graph models, their no-graph twins and null-graph controls, then audit the graph effect."
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--draws", type=int, help="Null draws per family (default: new_models_config.json)")
    parser.add_argument("--skip-chronos", action="store_true", help="Skip the sub-group-grouped Chronos-2 study.")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    args = parser.parse_args()

    common = ("--config", str(CONFIG))
    draws = ("--draws", str(args.draws)) if args.draws is not None else ()
    seeds = [str(seed) for seed in args.seeds]
    ensure_main_benchmark(force=False)
    settings = selected_settings()
    for model, families in NULLS.items():
        for horizon, lag_window in settings:
            run_module("train_graph_models", *common, "--model", model, "--horizon", str(horizon), "--lag-window", str(lag_window),
                       "--graphs", "real", "none", *families, "--seeds", *seeds, *draws)
    if not args.skip_chronos:
        run_module("train_chronos2_groups", *common, "--settings", ",".join(f"{h}:{l}" for h, l in settings), "--seeds", *seeds, *draws)
    run_module("evaluate_graph_models", *common, "--bootstrap-reps", str(args.bootstrap_reps), "--force")


if __name__ == "__main__":
    main()
