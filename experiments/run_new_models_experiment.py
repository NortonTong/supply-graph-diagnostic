from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ensure_main_benchmark, force_args, run_module, selected_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the zero-shot foundation models (Chronos-2, TabPFN-TS) on the paper's matched rows, split, and seeds."
    )
    parser.add_argument("--force", action="store_true", help="Recompute cached foundation-model forecasts and overwrite reports.")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--skip-foundation", action="store_true", help="Skip the foundation models (evaluate existing predictions only).")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    args = parser.parse_args()

    common = ("--config", str(CONFIG))
    ensure_main_benchmark(force=False)
    settings = selected_settings()
    if not args.skip_foundation:
        settings_value = ",".join(f"{h}:{l}" for h, l in settings)
        seeds = [str(seed) for seed in args.seeds]
        for model in ("chronos2", "tabpfn_ts"):
            run_module("train_foundation_models", *common, "--model", model, "--settings", settings_value, "--seeds", *seeds,
                       *force_args(args.force))
    run_module("evaluate_new_models", *common, "--bootstrap-reps", str(args.bootstrap_reps), "--force")


if __name__ == "__main__":
    main()
