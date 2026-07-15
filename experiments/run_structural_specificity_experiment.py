from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ROOT, ensure_main_benchmark, force_args, run_final_analysis, run_module


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Level-3 structural specificity with multi-draw null graph controls."
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--null-draws", type=int, default=30)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    ensure_main_benchmark(force=False)
    command = [
        "--config",
        str(CONFIG),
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
    ]
    if args.save_predictions:
        command.append("--save-predictions")
    run_module("run_structural_specificity_controls", *command)
    run_final_analysis("figures", seeds=args.seeds)


if __name__ == "__main__":
    main()
