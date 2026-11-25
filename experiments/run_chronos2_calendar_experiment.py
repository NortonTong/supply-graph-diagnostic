"""Chronos-2 v2 against xgb_calendar, end to end, on Windows or macOS.

1. Builds the calendar pipeline core if it is missing (calendar feature stores, tabular
   tuning, lag selection, and xgb_calendar = the calendar pipeline's tabular XGBoost).
2. Runs Chronos-2 v2 (zero-shot and LoRA fine-tuned; groupings independent / all / group /
   subgroup; random-group nulls) on the same rows, split, lag windows, and seeds.
3. Evaluates every variant against xgb_calendar with the paper's paired date-block
   bootstrap, the pre-registered primary comparison, graph effects, and Level 3.

Usage after cloning (see NEW_MODELS.md for environment setup):
    python experiments/run_chronos2_calendar_experiment.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ROOT, run_module

VARIANT_ROOT = ROOT / "data" / "focused_audit_calendar"


def core_ready(out: Path, seeds: list[int]) -> bool:
    path = out / "tuning" / "selected_lag_windows.json"
    if not path.exists():
        return False
    selected = json.loads(path.read_text(encoding="utf-8"))
    return all((out / "predictions" / "xgb_tabular" / f"h{h}_l{item['lag_window']}_seed{s}.parquet").exists()
               for h, item in selected.items() for s in seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=VARIANT_ROOT, help="Calendar pipeline artifact folder")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "calendar_audit" / "chronos2")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--modes", nargs="+", choices=["zs", "ft"], default=["zs", "ft"])
    parser.add_argument("--draws", type=int, help="Random-group null draws (default from new_models_config.json)")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    os.environ["FOCUSED_AUDIT_OUT"] = str(out)
    os.environ["PYTHONUTF8"] = "1"
    seeds = [str(s) for s in args.seeds]
    common = ("--config", str(CONFIG))

    if not core_ready(out, args.seeds):
        command = [sys.executable, str(ROOT / "experiments" / "run_calendar_audit_experiment.py"), "--core-only",
                   "--out", str(out), "--seeds", *seeds]
        print(" ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    draws = ("--draws", str(args.draws)) if args.draws is not None else ()
    run_module("train_chronos2_calendar", *common, "--seeds", *seeds, "--modes", *args.modes, *draws,
               *(("--force",) if args.force else ()))
    run_module("evaluate_chronos2_calendar", *common, "--out-dir", str(args.results_dir.resolve()),
               "--bootstrap-reps", str(args.bootstrap_reps), "--force")


if __name__ == "__main__":
    main()
