from __future__ import annotations

import argparse

from _experiment_runner import ensure_main_benchmark, run_final_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Level-2 incremental utility with date-block paired bootstrap."
    )
    parser.add_argument("--force", action="store_true", help="Rerun the selected-split benchmark before analysis.")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-block", type=int, default=7)
    args = parser.parse_args()

    ensure_main_benchmark(force=args.force)
    run_final_analysis(
        "incremental_utility",
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_block=args.bootstrap_block,
    )


if __name__ == "__main__":
    main()
