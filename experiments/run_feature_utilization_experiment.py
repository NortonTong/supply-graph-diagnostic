from __future__ import annotations

import argparse

from _experiment_runner import ensure_main_benchmark, run_final_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Level-1 feature utilization using seed-aggregated TreeSHAP and within-date perturbation."
    )
    parser.add_argument("--force", action="store_true", help="Rerun the selected-split benchmark before analysis.")
    parser.add_argument("--shap-sample", type=int, default=2000)
    args = parser.parse_args()

    ensure_main_benchmark(force=args.force)
    run_final_analysis("feature_utilization", "figures", shap_sample=args.shap_sample)


if __name__ == "__main__":
    main()
