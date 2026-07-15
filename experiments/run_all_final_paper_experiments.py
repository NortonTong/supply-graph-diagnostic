from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ROOT, force_args, run_final_analysis, run_module, selected_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run every experiment reported in the final SG-24 paper.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-block", type=int, default=7)
    parser.add_argument("--shap-sample", type=int, default=2000)
    parser.add_argument("--null-draws", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--validation-size", type=int, default=28)
    parser.add_argument("--test-size", type=int, default=28)
    args = parser.parse_args()

    common = ("--config", str(CONFIG))
    run_module("run_focused_audit", *common, "--controls", "--xai", *force_args(args.force))

    for horizon, lag_window in selected_settings():
        for seed in args.seeds:
            run_module(
                "run_time_series_cv",
                *common,
                "--horizon",
                str(horizon),
                "--lag-window",
                str(lag_window),
                "--seed",
                str(seed),
                "--folds",
                str(args.folds),
                "--validation-size",
                str(args.validation_size),
                "--test-size",
                str(args.test_size),
                *force_args(args.force),
            )
    run_module("evaluate_time_series_cv", *common, *force_args(args.force))

    run_module(
        "run_structural_specificity_controls",
        *common,
        "--null-draws",
        str(args.null_draws),
        "--kinds",
        "random",
        "degree_preserving",
        "permuted",
        "--seeds",
        *(str(seed) for seed in args.seeds),
        "--out-dir",
        str(ROOT / "results" / "final_paper" / "structural_specificity"),
        *force_args(args.force),
    )

    run_module(
        "build_disaggregated_error_tables",
        *common,
        "--out-dir",
        str(ROOT / "results" / "final_paper" / "disaggregated_error"),
        *force_args(args.force),
    )

    run_final_analysis(
        "dataset_graph_summary",
        "incremental_utility",
        "split_sensitivity",
        "feature_utilization",
        "figures",
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_block=args.bootstrap_block,
        shap_sample=args.shap_sample,
        seeds=args.seeds,
    )


if __name__ == "__main__":
    main()
