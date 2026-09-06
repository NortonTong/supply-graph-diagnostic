from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, force_args, run_module


FINAL_MODELS = (
    "persistence",
    "xgb_tabular",
    "xgb_static_graph",
    "xgb_neighbor_graph",
    "graphsage",
    "gat",
)


def build_smoke_prerequisites(force: bool) -> None:
    common = ("--config", str(CONFIG))
    run_module("validate_raw_data", *common)
    run_module("build_panel", *common, *force_args(force))
    run_module("build_projected_graph", *common, *force_args(force))
    run_module(
        "build_feature_store",
        *common,
        "--horizon",
        "7",
        "--lag-window",
        "7",
        *force_args(force),
    )
    run_module("validate_feature_store", *common, "--horizon", "7", "--lag-window", "7")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the final SG-24 revision experiments.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-core", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    common = ("--config", str(CONFIG))
    if args.smoke:
        build_smoke_prerequisites(args.force)
        run_module("build_graph_construction_report", *common, *force_args(args.force))
        run_module(
            "run_fair_tuning_sensitivity",
            *common,
            "--settings",
            "first",
            "--models",
            *FINAL_MODELS,
            "--budget",
            "1",
            "--seeds",
            "0",
            "--epochs",
            "5",
            "--patience",
            "2",
            "--device",
            args.device,
            *force_args(args.force),
        )
        run_module(
            "run_sparsification_experiment",
            *common,
            "--settings",
            "first",
            "--density",
            "0.5",
            "--models",
            "xgb_neighbor_graph",
            "--seeds",
            "0",
            *force_args(args.force),
        )
        return

    if not args.skip_core:
        run_module("run_focused_audit", *common, "--controls", "--xai", *force_args(args.force))

    run_module("build_graph_construction_report", *common, *force_args(args.force))
    run_module(
        "run_fair_tuning_sensitivity",
        *common,
        "--settings",
        "full",
        "--models",
        *FINAL_MODELS,
        "--budget",
        "24",
        "--all-seeds",
        "--epochs",
        "300",
        "--patience",
        "40",
        "--device",
        args.device,
        "--strict-neural",
        *force_args(args.force),
    )
    run_module(
        "run_sparsification_experiment",
        *common,
        "--settings",
        "selected",
        "--models",
        "xgb_neighbor_graph",
        "--seeds",
        "0",
        "1",
        "2",
        *force_args(args.force),
    )
    run_module(
        "build_reproducibility_manifest",
        *common,
        "--command",
        "python experiments/run_revision_sensitivity_experiments.py --force",
        *force_args(args.force),
    )


if __name__ == "__main__":
    main()
