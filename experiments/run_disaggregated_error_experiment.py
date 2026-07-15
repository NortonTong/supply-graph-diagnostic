from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, ROOT, ensure_main_benchmark, force_args, run_module


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build product-level, scaled-error, regime, and threshold paper tables."
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ensure_main_benchmark(force=False)
    run_module(
        "build_disaggregated_error_tables",
        "--config",
        str(CONFIG),
        "--out-dir",
        str(ROOT / "results" / "final_paper" / "disaggregated_error"),
        *force_args(args.force),
    )


if __name__ == "__main__":
    main()
