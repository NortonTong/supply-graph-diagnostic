"""Smoke test every added model end to end on a tiny slice, in a throwaway output folder.

Runs the real command-line entry points for the paper's tabular reference and every added
model (calendar ensemble, Chronos-2, TabPFN-TS, the foundation-model ensemble,
sub-group-grouped Chronos-2, Chronos-2 and TabPFN with and without graph inputs, both GNNs with their twins and one null draw per family),
then builds both evaluation reports. The slice is H=7, L=7, seed 0, all training rows,
two validation and two test origins, five GNN epochs, and 200 bootstrap replicates.

It checks that every model writes predictions in the paper's prediction-file contract on
exactly the tabular rows, with finite non-negative values. The printed errors come from
four origins and are not results. Generated files go to a temporary folder (or --out)
through FOCUSED_AUDIT_OUT, so the real artifacts in data/focused_audit are not touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _experiment_runner import CONFIG, run_module  # noqa: E402

H, L = 7, 7
CORE_MODELS = ["persistence", "xgb_tabular", "xgb_calendar", "weekday_baseline", "calendar_ensemble",
               "hier_subgroup_gnn", "hier_subgroup_gnn_nograph", "relational_stgnn", "relational_stgnn_nograph"]
FOUNDATION_MODELS = ["chronos2", "tabpfn_ts", "fm_calendar_ensemble", "chronos2_subgroup", "chronos2_independent",
                     "chronos2_all_products", "chronos2_tabular", "chronos2_neighbor_graph", "tabpfn_tabular",
                     "tabpfn_static_graph", "tabpfn_neighbor_graph"]
NULLS = {"hier_subgroup_gnn": ["random_groups"], "relational_stgnn": ["random", "degree_preserving", "permuted"],
         "chronos2_subgroup": ["random_groups"], "chronos2_neighbor_graph": ["random", "degree_preserving", "permuted"],
         "tabpfn_neighbor_graph": ["random", "degree_preserving", "permuted"]}


def write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def prepare(out: Path) -> tuple[Path, Path]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.update(seeds=[0], bootstrap_replicates=200)
    new_config = json.loads((ROOT / "new_models_config.json").read_text(encoding="utf-8"))
    new_config["graph_models"].update(epochs=5, patience=3, null_draws=1)
    new_config["chronos2_groups"]["null_draws"] = 1
    return write(out / "smoke_config.json", config), write(out / "smoke_new_models_config.json", new_config)


def truncate_feature_store(out: Path) -> None:
    """Keep every training row but only two validation and two test origins."""
    path = out / "features" / f"features_h{H}_l{L}.parquet"
    frame = pd.read_parquet(path)
    keep = [frame["split"].eq("train")]
    for split in ("val", "test"):
        origins = sorted(frame.loc[frame["split"].eq(split), "forecast_origin"].unique())[:2]
        keep.append(frame["split"].eq(split) & frame["forecast_origin"].isin(origins))
    frame[np.logical_or.reduce(keep)].reset_index(drop=True).to_parquet(path, index=False)


def frozen_tuning(out: Path, config_path: Path) -> None:
    """A fixed small tabular configuration instead of the 48-trial grid (smoke only)."""
    search = json.loads(config_path.read_text(encoding="utf-8"))["xgb_search"]
    best = {key: values[0] for key, values in search.items()}
    best.update(best_iteration=49, validation_mae=None)
    write(out / "tuning" / f"xgb_tabular_h{H}_l{L}_seed0.json", {"horizon": H, "lag_window": L, "seed": 0, "best": best, "smoke": True})
    write(out / "tuning" / "selected_lag_windows.json", {str(H): {"lag_window": L, "seed": 0, "selection_model": "xgb_tabular",
                                                                  "validation_mae": None}})


def check(out: Path, models: list[str]) -> pd.DataFrame:
    reference = pd.read_parquet(out / "predictions" / "xgb_tabular" / f"h{H}_l{L}_seed0.parquet")
    keys = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
    expected = reference[keys].sort_values(keys).reset_index(drop=True)
    rows = []
    for model in models:
        frame = pd.read_parquet(out / "predictions" / model / f"h{H}_l{L}_seed0.parquet")
        assert frame[keys].sort_values(keys).reset_index(drop=True).equals(expected), f"{model}: rows differ from xgb_tabular"
        assert np.isfinite(frame["y_pred"]).all() and (frame["y_pred"] >= 0).all(), f"{model}: invalid predictions"
        test = frame[frame["split"].eq("test")]
        rows.append({"model": model, "rows": len(frame), "smoke_test_mae": float((test["y_true"] - test["y_pred"]).abs().mean())})
    for model, families in NULLS.items():
        if model not in models:
            continue
        for family in families:
            draws = list((out / "graph_nulls" / model / family).glob(f"h{H}_l{L}_draw*.parquet"))
            assert draws, f"{model}: missing {family} null draw"
            rows.append({"model": f"{model} null:{family}", "rows": len(pd.read_parquet(draws[0])), "smoke_test_mae": np.nan})
    return pd.DataFrame(rows)


def check_equal_budget(out: Path) -> pd.DataFrame:
    """Equal-budget xgb_calendar and xgb_tabular: same rows as the fixed-capacity reference, paired report built."""
    keys = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
    expected = pd.read_parquet(out / "predictions" / "xgb_tabular" / f"h{H}_l{L}_seed0.parquet")[keys]
    expected = expected.sort_values(keys).reset_index(drop=True)
    fair = out / "fair_tuning"
    rows = []
    for model in ("xgb_tabular", "xgb_calendar"):
        frame = pd.read_parquet(fair / "predictions" / model / f"h{H}_l{L}_seed0.parquet")
        assert frame[keys].sort_values(keys).reset_index(drop=True).equals(expected), f"equal-budget {model}: rows differ"
        assert np.isfinite(frame["y_pred"]).all() and (frame["y_pred"] >= 0).all(), f"equal-budget {model}: invalid predictions"
        test = frame[frame["split"].eq("test")]
        rows.append({"model": f"{model} (equal budget)", "rows": len(frame),
                     "smoke_test_mae": float((test["y_true"] - test["y_pred"]).abs().mean())})
    paired = pd.read_csv(fair / "calendar_fair_tuning_paired_best_by_horizon.csv")
    assert list(paired["model"]) == ["xgb_calendar"] and list(paired["baseline_model"]) == ["xgb_tabular"], "paired report"
    trials = pd.read_csv(fair / "calendar_fair_tuning_trials.csv")
    assert set(trials.groupby("model")["trial"].nunique()) == {2}, "each model must receive the same trial budget"
    return pd.DataFrame(rows)


def run_calendar_variant(out: Path, common: tuple, setting: tuple, config: Path) -> pd.DataFrame:
    """Calendar-augmented audit: the paper's XGBoost treatments, Level-1 SHAP, and one Level-3 null draw."""
    root = out / "calendar_variant"
    previous = os.environ["FOCUSED_AUDIT_OUT"]
    os.environ["FOCUSED_AUDIT_OUT"] = str(root)

    def variant(module: str, *arguments: str) -> None:
        run_module("calendar_audit", module, *arguments)

    try:
        for module in ("validate_raw_data", "build_panel", "build_projected_graph"):
            variant(module, *common)
        variant("build_feature_store", *common, *setting)
        variant("validate_feature_store", *common, *setting)
        truncate_feature_store(root)
        frozen_tuning(root, config)
        for module in ("train_xgb_tabular", "train_xgb_static_graph", "train_xgb_neighbor_graph"):
            variant(module, *common, *setting, "--seed", "0")
        variant("explain_graph_features", *common, *setting, "--seed", "0")
        variant("run_structural_specificity_controls", *common, "--null-draws", "1", "--seeds", "0",
                "--out-dir", str(root / "results" / "structural_specificity"))
        variant("final_paper_analysis", "--audit-root", str(root), "--results-dir", str(root / "results" / "calendar_audit"),
                "--prefix", "calendar_audit", "--settings", f"{H}:{L}", "--seeds", "0", "--tasks", "incremental_utility",
                "feature_utilization", "--bootstrap-reps", "200", "--shap-sample", "100")
    finally:
        os.environ["FOCUSED_AUDIT_OUT"] = previous
    from focused_audit.calendar_features import CALENDAR_COLUMNS, WEEKDAY_COLUMNS

    groups = json.loads((root / "features" / f"features_h{H}_l{L}.manifest.json").read_text(encoding="utf-8"))["feature_groups"]
    assert set(CALENDAR_COLUMNS) <= set(groups["calendar"]), "target calendar not in the calendar group"
    assert set(WEEKDAY_COLUMNS) <= set(groups["own_history"]), "weekday history not in the own_history group"
    shap = pd.read_csv(root / "analysis" / f"shap_groups_h{H}_l{L}_seed0.csv")
    assert {"calendar", "own_history", "neighbor_graph"} <= set(shap["feature_group"]), "SHAP groups missing"
    assert list((root / "results" / "calendar_audit").glob("calendar_audit_*.csv")), "final analysis outputs missing"
    assert list((root / "results" / "structural_specificity").rglob("*.csv")), "null-control outputs missing"
    rows = []
    for model in ("xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"):
        frame = pd.read_parquet(root / "predictions" / model / f"h{H}_l{L}_seed0.parquet")
        test = frame[frame["split"].eq("test")]
        rows.append({"model": f"{model} (calendar variant)", "rows": len(frame),
                     "smoke_test_mae": float((test["y_true"] - test["y_pred"]).abs().mean())})
    shares = shap.set_index("feature_group")["mean_abs_shap"]
    print("Calendar variant SHAP shares (smoke):", (100 * shares / shares.sum()).round(1).to_dict())
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Output folder (default: a new temporary folder)")
    parser.add_argument("--keep", action="store_true", help="Keep the output folder")
    parser.add_argument("--skip-foundation", action="store_true", help="Skip Chronos-2 and TabPFN-TS (no model downloads)")
    args = parser.parse_args()
    out = args.out or Path(tempfile.mkdtemp(prefix="sg24-smoke-"))
    os.environ["FOCUSED_AUDIT_OUT"] = str(out)
    started = time.time()
    config, new_config = prepare(out)
    common, extra = ("--config", str(config)), ("--new-models-config", str(new_config))
    setting = ("--horizon", str(H), "--lag-window", str(L))
    run_module("validate_raw_data", *common)
    run_module("build_panel", *common)
    run_module("build_projected_graph", *common)
    run_module("build_feature_store", *common, *setting)
    truncate_feature_store(out)
    frozen_tuning(out, config)
    run_module("train_persistence", *common, *setting, "--seed", "0")
    run_module("train_xgb_tabular", *common, *setting, "--seed", "0")
    run_module("train_calendar_ensemble", *common, *extra, *setting, "--seed", "0")
    models = list(CORE_MODELS)
    if not args.skip_foundation:
        for model in ("chronos2", "tabpfn_ts"):
            run_module("train_foundation_models", *common, *extra, "--model", model, "--settings", f"{H}:{L}", "--seeds", "0")
        run_module("combine_forecasts", *common, *extra, "--ensemble", "fm_calendar_ensemble", *setting, "--seed", "0")
        run_module("train_chronos2_groups", *common, *extra, "--settings", f"{H}:{L}", "--seeds", "0", "--draws", "1")
        run_module("train_chronos2_graph", *common, *extra, "--settings", f"{H}:{L}", "--seeds", "0", "--draws", "1")
        run_module("train_tabpfn_graph", *common, *extra, *setting, "--seeds", "0", "--draws", "1",
                   "--max-train-rows", "400", "--n-estimators", "1")
        models += FOUNDATION_MODELS
    run_module("train_graph_models", *common, *extra, "--model", "hier_subgroup_gnn", *setting, "--graphs", "real", "none",
               "random_groups", "--seeds", "0", "--draws", "1")
    run_module("train_graph_models", *common, *extra, "--model", "relational_stgnn", *setting, "--graphs", "real", "none",
               "random", "degree_preserving", "permuted", "--seeds", "0", "--draws", "1")
    run_module("run_fair_tuning_calendar", *common, *extra, "--settings", "first", "--budget", "2", "--seeds", "0",
               "--out-dir", str(out / "fair_tuning"), "--bootstrap-replicates", "200")
    run_module("evaluate_new_models", *common, "--out-dir", str(out / "results" / "new_models"), "--bootstrap-reps", "200", "--force")
    run_module("evaluate_graph_models", *common, "--out-dir", str(out / "results" / "graph_models"), "--bootstrap-reps", "200", "--force")
    summary = pd.concat([check(out, models), check_equal_budget(out), run_calendar_variant(out, common, setting, config)],
                        ignore_index=True)
    for report in ("new_models/new_models_report.md", "graph_models/graph_models_report.md"):
        assert (out / "results" / report).exists(), f"missing {report}"
    print("\nSMOKE TEST PASSED in %.0fs (errors below use 4 origins and are not results)" % (time.time() - started))
    print(summary.to_string(index=False))
    if args.keep or args.out:
        print(f"Artifacts kept in {out}")
    else:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
