from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ensure_main_benchmark, force_args, run_module, selected_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the two added models on the paper's matched rows, split, and seeds."
    )
    parser.add_argument("--force", action="store_true", help="Recompute cached foundation-model forecasts and overwrite reports.")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--skip-foundation", action="store_true", help="Only run calendar_ensemble (no PyTorch models).")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--equal-budget", action="store_true",
                        help="Also run equal-budget tuning of xgb_calendar against xgb_tabular (the paper's Table-5 contract).")
    args = parser.parse_args()

    common = ("--config", str(CONFIG))
    ensure_main_benchmark(force=False)
    settings = selected_settings()
    for horizon, lag_window in settings:
        for seed in args.seeds:
            run_module("train_calendar_ensemble", *common, "--horizon", str(horizon), "--lag-window", str(lag_window), "--seed", str(seed))
    if not args.skip_foundation:
        settings_value = ",".join(f"{h}:{l}" for h, l in settings)
        seeds = [str(seed) for seed in args.seeds]
        for model in ("chronos2", "tabpfn_ts"):
            run_module("train_foundation_models", *common, "--model", model, "--settings", settings_value, "--seeds", *seeds,
                       *force_args(args.force))
        for horizon, lag_window in settings:
            for seed in args.seeds:
                run_module("combine_forecasts", *common, "--ensemble", "fm_calendar_ensemble", "--horizon", str(horizon),
                           "--lag-window", str(lag_window), "--seed", str(seed))
    run_module("evaluate_new_models", *common, "--bootstrap-reps", str(args.bootstrap_reps), "--force")
    if args.equal_budget:
        run_module("run_fair_tuning_calendar", *common, "--settings", "full", "--seeds", *(str(s) for s in args.seeds),
                   "--bootstrap-replicates", str(args.bootstrap_reps), "--resume")


if __name__ == "__main__":
    main()
