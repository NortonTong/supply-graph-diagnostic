from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ensure_main_benchmark, force_args, run_final_analysis, run_module, selected_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run expanding-window split-sensitivity experiments for selected horizon/lag settings."
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--validation-size", type=int, default=28)
    parser.add_argument("--test-size", type=int, default=28)
    args = parser.parse_args()

    ensure_main_benchmark(force=False)
    common = ("--config", str(CONFIG))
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
    run_final_analysis("split_sensitivity", seeds=args.seeds)


if __name__ == "__main__":
    main()
