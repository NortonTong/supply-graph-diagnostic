from __future__ import annotations

import argparse

from _experiment_runner import CONFIG, force_args, run_module


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the selected-split forecasting benchmark used by the final paper."
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--controls", action="store_true", help="Also run one random/rewired/permuted control per seed.")
    parser.add_argument("--xai", action="store_true", help="Also run the original seed-0 SHAP and ablation diagnostics.")
    args = parser.parse_args()

    command = ["--config", str(CONFIG), *force_args(args.force)]
    if args.controls:
        command.append("--controls")
    if args.xai:
        command.append("--xai")
    run_module("run_focused_audit", *command)


if __name__ == "__main__":
    main()
