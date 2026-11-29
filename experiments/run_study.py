"""Run the calendar study stage by stage, on Windows or macOS, and report as results arrive.

Stages (run one, several, or ``all``; completed runs are skipped unless --force):

  data      calendar pipeline core: calendar feature stores for every horizon and lag, tabular
            tuning, lag selection, fixed-capacity XGBoost fits (run_calendar_audit_experiment.py)
  framework the paper's framework on the calendar pipeline at fixed capacity, as in the paper:
            Level 1 (SHAP, perturbation), Level 3 nulls, folds, density, error profile
            (results/calendar_audit)
  xgb       XGBoost family under equal budget (the paper's run_fair_tuning_sensitivity) + nulls
  gnn       GraphSAGE, GAT, R-GCN and their no-graph twins under equal budget + nulls
  chronos2  Chronos-2 zero-shot and LoRA fine-tuned; groupings and neighbour covariates + nulls
  evaluate  H1/H2 (pre-registered), Levels 1-3, strata, sensitivity, error profile
  report    results/study/STUDY_REPORT.md, LaTeX tables, forest plot

Examples:
  python experiments/run_study.py --stage data xgb evaluate report
  python experiments/run_study.py --stage gnn --gnn-archs graphsage --horizons 7
  python experiments/run_study.py --stage evaluate report --families xgboost gnn
  python experiments/run_study.py --smoke          # every stage on a tiny slice, in a temp folder
  python experiments/run_study.py --smoke --out <folder> --stage data framework   # smoke stage by stage
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _experiment_runner import CONFIG, DEFAULT_SEEDS, ROOT, run_module

STAGES = ["data", "framework", "xgb", "gnn", "chronos2", "evaluate", "report"]
NEW_CONFIG = ROOT / "new_models_config.json"
VARIANT_ROOT = ROOT / "data" / "focused_audit_calendar"
H, L = 7, 7  # smoke slice


def variant(module: str, *arguments: str) -> None:
    run_module("calendar_audit", module, *arguments)


def calendar_runner(*arguments: str) -> None:
    command = [sys.executable, str(ROOT / "experiments" / "run_calendar_audit_experiment.py"), *arguments]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def core_ready(out: Path, seeds: list[int]) -> bool:
    path = out / "tuning" / "selected_lag_windows.json"
    if not path.exists():
        return False
    selected = json.loads(path.read_text(encoding="utf-8"))
    return all((out / "predictions" / "xgb_tabular" / f"h{h}_l{item['lag_window']}_seed{s}.parquet").exists()
               for h, item in selected.items() for s in seeds)


def write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def smoke_configs(out: Path) -> tuple[Path, Path]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.update(seeds=[0], bootstrap_replicates=200, fair_tuning_budget=1)
    config["xgb_search"] = {key: values[:1] for key, values in config["xgb_search"].items()}
    new_config = json.loads(NEW_CONFIG.read_text(encoding="utf-8"))
    new_config["study"].update(null_draws=1, settings="first")
    new_config["gnn"].update(epochs=3, patience=2)
    new_config["chronos2"]["finetune"]["num_steps"] = 2
    return write(out / "smoke_config.json", config), write(out / "smoke_new_models_config.json", new_config)


def smoke_data(out: Path, config_file: Path) -> None:
    """Calendar pipeline core on H=7, L=7 with two validation and two test origins and a frozen tuning."""
    common, setting = ("--config", str(config_file)), ("--horizon", str(H), "--lag-window", str(L))
    for module in ("validate_raw_data", "build_panel", "build_projected_graph"):
        variant(module, *common)
    variant("build_feature_store", *common, *setting)
    variant("validate_feature_store", *common, *setting)
    path = out / "features" / f"features_h{H}_l{L}.parquet"
    frame = pd.read_parquet(path)
    keep = [frame["split"].eq("train")]
    for split in ("val", "test"):
        origins = sorted(frame.loc[frame["split"].eq(split), "forecast_origin"].unique())[:2]
        keep.append(frame["split"].eq(split) & frame["forecast_origin"].isin(origins))
    frame[np.logical_or.reduce(keep)].reset_index(drop=True).to_parquet(path, index=False)
    search = json.loads(config_file.read_text(encoding="utf-8"))["xgb_search"]
    best = {key: values[0] for key, values in search.items()} | {"best_iteration": 49, "validation_mae": None}
    write(out / "tuning" / f"xgb_tabular_h{H}_l{L}_seed0.json", {"horizon": H, "lag_window": L, "seed": 0, "best": best, "smoke": True})
    write(out / "tuning" / "selected_lag_windows.json", {str(H): {"lag_window": L, "seed": 0, "selection_model": "xgb_tabular"}})
    for module in ("train_persistence", "train_xgb_tabular", "train_xgb_static_graph", "train_xgb_neighbor_graph"):
        variant(module, *common, *setting, "--seed", "0")
    variant("explain_graph_features", *common, *setting, "--seed", "0")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", nargs="+", choices=STAGES + ["all"], default=["all"])
    parser.add_argument("--out", type=Path, help="Calendar pipeline folder (default data/focused_audit_calendar)")
    parser.add_argument("--results-dir", type=Path, help="Report folder (default results/study)")
    parser.add_argument("--families", nargs="+", choices=["xgboost", "gnn", "chronos2"],
                        help="Families to evaluate (default: all with runs)")
    parser.add_argument("--settings", choices=["full", "selected", "first"], help="Default: study.settings (full)")
    parser.add_argument("--horizons", nargs="+", type=int,
                        help="Limit the gnn and chronos2 stages and all null draws (data, framework, and xgb fits run every horizon)")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
                        help="A subset is for splitting work: a model is compared only once every seed is done")
    parser.add_argument("--gnn-archs", nargs="+", choices=["graphsage", "gat", "rgcn"])
    parser.add_argument("--gnn-device", help="cpu (default, from gnn.device), cuda, mps, or auto")
    parser.add_argument("--chronos-modes", nargs="+", choices=["zs", "ft"])
    parser.add_argument("--chronos-groupings", nargs="+", choices=["independent", "all", "group", "subgroup", "neighbor"])
    parser.add_argument("--skip-nulls", action="store_true", help="Skip Level-3 null fits in model stages")
    parser.add_argument("--bootstrap-reps", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Every stage on a tiny slice in a temporary folder (not results)")
    parser.add_argument("--keep", action="store_true", help="Keep the smoke folder")
    args = parser.parse_args()
    stages = STAGES if "all" in args.stage else [s for s in STAGES if s in args.stage]
    started = time.time()
    out = (args.out or (Path(tempfile.mkdtemp(prefix="sg24-study-smoke-")) if args.smoke else VARIANT_ROOT)).resolve()
    if args.smoke and out == VARIANT_ROOT.resolve():
        raise SystemExit("--smoke never writes to the study folder; pass another --out")
    results = (args.results_dir or (out / "results" / "study" if args.smoke else ROOT / "results" / "study")).resolve()
    os.environ["FOCUSED_AUDIT_OUT"] = str(out)
    os.environ["PYTHONUTF8"] = "1"
    if args.smoke:
        out.mkdir(parents=True, exist_ok=True)
    config_file, new_config_file = smoke_configs(out) if args.smoke else (CONFIG, NEW_CONFIG)
    seeds = ["0"] if args.smoke else [str(s) for s in args.seeds]
    settings = "first" if args.smoke else (args.settings or json.loads(NEW_CONFIG.read_text(encoding="utf-8"))["study"]["settings"])
    common, extra = ("--config", str(config_file)), ("--new-models-config", str(new_config_file))
    scope = ("--settings", settings, "--seeds", *seeds, *(("--horizons", *map(str, args.horizons)) if args.horizons else ()))
    force = ("--force",) if args.force else ()
    reps = str(args.bootstrap_reps or (200 if args.smoke else 10000))
    draws = json.loads(new_config_file.read_text(encoding="utf-8"))["study"]["null_draws"]

    if "data" in stages:
        if args.smoke:
            smoke_data(out, config_file)
        elif args.force or not core_ready(out, args.seeds):
            calendar_runner("--core-only", "--config", str(config_file), "--out", str(out), "--seeds", *seeds, *force)
    if "framework" in stages:
        calendar_runner("--skip-core", "--skip-equal-budget", "--config", str(config_file), "--out", str(out),
                        "--results-dir", str(results.parent / "calendar_audit"), "--seeds", *seeds, "--bootstrap-reps", reps,
                        "--null-draws", str(draws), *(("--folds", "0", "--skip-density", "--shap-sample", "100") if args.smoke else ()),
                        *force)
    if "xgb" in stages:
        variant("run_fair_tuning_sensitivity", *common, "--settings", settings, "--models", "persistence", "xgb_tabular",
                "xgb_static_graph", "xgb_neighbor_graph", "--seeds", *seeds, "--out-dir", str(out / "study"),
                "--bootstrap-replicates", reps, *(("--force",) if args.force else ("--resume",)))
        if not args.skip_nulls:
            run_module("train_xgb_study", *common, *extra, "--stage", "nulls", *scope, *force)
    if "gnn" in stages:
        archs = (("--archs", *args.gnn_archs) if args.gnn_archs else ()) + (("--device", args.gnn_device) if args.gnn_device else ())
        run_module("train_gnn_study", *common, *extra, "--stage", "tune", *scope, *archs, *force)
        if not args.skip_nulls:
            run_module("train_gnn_study", *common, *extra, "--stage", "nulls", *scope, *archs, *force)
    if "chronos2" in stages:
        picks = (("--modes", *args.chronos_modes) if args.chronos_modes else ()) + \
                (("--groupings", *args.chronos_groupings) if args.chronos_groupings else ())
        run_module("train_chronos2_study", *common, *extra, "--stage", "fit", *scope, *picks, *force)
        if not args.skip_nulls:
            run_module("train_chronos2_study", *common, *extra, "--stage", "nulls", *scope, *picks, *force)
    if "evaluate" in stages:
        run_module("evaluate_study", *common, *extra, "--out-dir", str(results), "--bootstrap-reps", reps,
                   *(("--families", *args.families) if args.families else ()))
    if "report" in stages:
        run_module("build_study_report", "--out-dir", str(results))
    if args.smoke and "report" in stages:
        report = results / "STUDY_REPORT.md"
        assert report.exists(), "smoke: report missing"
        h1, h2 = pd.read_csv(results / "h1_accuracy.csv"), pd.read_csv(results / "h2_graph_utility.csv")
        assert len(h1) == 2 and len(h2) == 3, f"smoke: expected 2 H1 and 3 H2 comparisons, got {len(h1)} and {len(h2)}"
        assert set(h1["confirmed"]) | set(h2["confirmed"]) == {"provisional"}, "smoke: one horizon must never be reported as confirmed"
        assert "PROVISIONAL" in report.read_text(encoding="utf-8"), "smoke: report must be marked provisional"
        nulls = sorted({p.parent.parent.name for p in (out / "study" / "graph_nulls").rglob("*.parquet")})
        expected = {m for m in ("xgb_neighbor_graph", "graphsage", "gat", "rgcn", *(f"chronos2_{k}_{g}" for k in ("zs", "ft")
                                                                                    for g in ("group", "subgroup", "neighbor")))}
        assert set(nulls) == expected, f"smoke: Level-3 nulls missing for {sorted(expected - set(nulls))}"
        print(f"\nSTUDY SMOKE TEST PASSED in {time.time() - started:.0f}s (tiny slice; not results)")
        print("H1 comparisons:", ", ".join(f"{r.family}: {r.model}" for r in h1.itertuples()))
        print("H2 comparisons:", ", ".join(f"{r.family}: {r.model} vs {r.baseline_model}" for r in h2.itertuples()))
        print("Models with Level-3 nulls:", ", ".join(nulls))
        if args.keep or args.out:
            print(f"Artifacts kept in {out}")
        else:
            shutil.rmtree(out, ignore_errors=True)
    elif args.smoke:
        print(f"Smoke stages {', '.join(stages)} done in {time.time() - started:.0f}s; artifacts in {out}")


if __name__ == "__main__":
    main()
