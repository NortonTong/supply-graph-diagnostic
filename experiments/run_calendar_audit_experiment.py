"""Calendar pipeline: the paper's full framework with calendar features fixed in every XGBoost variant.

Every step is one of the paper's own modules, run unchanged through
``focused_audit.calendar_audit``, which adds two feature groups to every feature store:

* target-date calendar (target weekday, month, public holiday, Eid holiday, days from
  Eid) in the ``calendar`` group;
* weekday-aligned history (last, mean-of-2, mean-of-4, median-of-4 same-weekday sales,
  ratio to the recent level) in the ``own_history`` group.

So the tabular, static-graph, neighbor-graph, control, and null XGBoost models all carry
the calendar features. In this pipeline the tabular XGBoost is ``xgb_calendar``.

Steps (as in the paper): feature stores for every horizon and lag, tabular tuning (48-point
grid), validation lag selection, fixed-capacity tabular/static/neighbor fits for seeds 0-2,
Level 1 (SHAP, ablation, within-date perturbation), Level 2 (paired bootstrap, date-block
intervals, equal-budget tuning), Level 3 (random, rewired, permuted nulls), expanding-window
folds, graph-density sensitivity, and the disaggregated error profile.

Outputs: artifacts in ``data/focused_audit_calendar/`` (or --out) and reports in
``results/calendar_audit/``. The paper's own artifacts and code are untouched. Works the
same on Windows and macOS: run with the project's Python, ``python experiments/...``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ROOT, run_module

VARIANT_ROOT = ROOT / "data" / "focused_audit_calendar"
RESULTS = ROOT / "results" / "calendar_audit"


def variant(module: str, *arguments: str) -> None:
    run_module("calendar_audit", module, *arguments)


def selected(out: Path) -> list[tuple[int, int]]:
    payload = json.loads((out / "tuning" / "selected_lag_windows.json").read_text(encoding="utf-8"))
    return sorted((int(h), int(item["lag_window"])) for h, item in payload.items())


def core(config: dict, config_file: Path, out: Path, seeds: list[str], force: tuple[str, ...], controls: bool) -> list[tuple[int, int]]:
    """Feature stores, tuning, lag selection, fixed-capacity fits, Level 1, paired bootstrap."""
    common = ("--config", str(config_file))
    variant("validate_raw_data", *common)
    variant("build_panel", *common, *force)
    variant("build_projected_graph", *common, *force)
    for h in config["horizons"]:
        for l in config["lag_windows"]:
            setting = ("--horizon", str(h), "--lag-window", str(l))
            variant("build_feature_store", *common, *setting, *force)
            variant("validate_feature_store", *common, *setting)
            variant("tune_xgb_tabular", *common, *setting, "--seed", str(config["tuning_seed"]), *force)
    variant("select_lag_windows", *common, "--seed", str(config["tuning_seed"]), *force)
    settings = selected(out)
    for h, l in settings:
        setting = ("--horizon", str(h), "--lag-window", str(l))
        for seed in seeds:
            for module in ("train_persistence", "train_xgb_tabular", "train_xgb_static_graph", "train_xgb_neighbor_graph"):
                variant(module, *common, *setting, "--seed", seed, *force)
            if controls:
                for kind, module in (("random", "build_random_graph_control"),
                                     ("degree_preserving", "build_degree_preserving_control"),
                                     ("permuted", "build_permuted_neighbor_control")):
                    variant(module, *common, *setting, "--seed", seed, *force)
                    variant("train_xgb_graph_control", *common, *setting, "--seed", seed, "--control", kind, *force)
        variant("explain_graph_features", *common, *setting, "--seed", "0", *force)
        variant("ablate_graph_features", *common, *setting, "--seed", "0", *force)
    for seed in seeds:
        for candidate in ("xgb_static_graph", "xgb_neighbor_graph"):
            variant("paired_bootstrap", *common, "--candidate", candidate, "--seed", seed, *force)
    variant("evaluate_predictions", *common, *force)
    variant("build_paper_outputs", *common, *force)
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, default=VARIANT_ROOT, help="Calendar pipeline artifact folder")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--core-only", action="store_true",
                        help="Only feature stores, tuning, lag selection, fixed-capacity fits, and Level 1")
    parser.add_argument("--skip-core", action="store_true", help="Core already built (run_study.py --stage data)")
    parser.add_argument("--controls", action="store_true", help="Also one random/rewired/permuted control per seed")
    parser.add_argument("--null-draws", type=int, help="Level-3 null bundles per family (default: study.null_draws; paper: 30)")
    parser.add_argument("--folds", type=int, default=3, help="Expanding-window folds (0 to skip)")
    parser.add_argument("--skip-equal-budget", action="store_true")
    parser.add_argument("--skip-density", action="store_true")
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--shap-sample", type=int, default=2000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    os.environ["FOCUSED_AUDIT_OUT"] = str(out)
    os.environ["PYTHONUTF8"] = "1"
    config = json.loads(args.config.read_text(encoding="utf-8"))
    common = ("--config", str(args.config))
    if args.null_draws is None:
        args.null_draws = int(json.loads((ROOT / "new_models_config.json").read_text(encoding="utf-8"))["study"]["null_draws"])
    force = ("--force",) if args.force else ()
    seeds = [str(s) for s in args.seeds]
    results = args.results_dir.resolve()

    settings = selected(out) if args.skip_core else core(config, args.config, out, seeds, force, args.controls)
    if args.core_only:
        print(f"Calendar pipeline core written to {out}")
        return
    settings_value = ",".join(f"{h}:{l}" for h, l in settings)
    tasks = ["dataset_graph_summary", "incremental_utility", "feature_utilization"]
    if args.folds > 0:
        for h, l in settings:
            for seed in seeds:
                variant("run_time_series_cv", *common, "--horizon", str(h), "--lag-window", str(l), "--seed", seed,
                        "--folds", str(args.folds), "--validation-size", "28", "--test-size", "28", *force)
        variant("evaluate_time_series_cv", *common, *force)
        tasks.append("split_sensitivity")
    if args.null_draws > 0:
        variant("run_structural_specificity_controls", *common, "--null-draws", str(args.null_draws), "--seeds", *seeds,
                "--out-dir", str(results / "structural_specificity"), *force)
    if not args.skip_equal_budget:
        variant("run_fair_tuning_sensitivity", *common, "--settings", "full", "--models", "persistence", "xgb_tabular",
                "xgb_static_graph", "xgb_neighbor_graph", "--seeds", *seeds, "--out-dir", str(out / "fair_tuning"),
                "--bootstrap-replicates", str(args.bootstrap_reps), *force)
    if not args.skip_density:
        variant("run_sparsification_experiment", *common, "--settings", "selected", "--models", "xgb_neighbor_graph",
                "--seeds", *seeds, "--out-dir", str(results / "sparsification"), *force)
    variant("build_disaggregated_error_tables", *common, "--out-dir", str(results / "disaggregated_error"), "--force")
    variant("final_paper_analysis", "--audit-root", str(out), "--results-dir", str(results), "--prefix", "calendar_audit",
            "--settings", settings_value, "--seeds", ",".join(seeds), "--tasks", *tasks,
            "--bootstrap-reps", str(args.bootstrap_reps), "--shap-sample", str(args.shap_sample))
    print(f"Calendar pipeline written to {out} and {results}")


if __name__ == "__main__":
    main()
