"""Equal-budget tuning for ``xgb_calendar`` under the paper's fair-tuning contract (Table 5).

The fixed-capacity ``xgb_calendar`` reuses the tabular-selected configuration. This
module instead gives it the same search the paper gives every XGBoost variant:

* the first ``fair_tuning_budget`` (24) points of the configured 48-point grid, in the
  same order, each with 3,000 trees and early stopping after 75 rounds on validation MAE;
* for every horizon, lag window, and seed, so validation MAE selects both configuration
  and lag independently per model and seed before any test evaluation;
* selection, summaries, and paired best-by-horizon inference against equal-budget
  ``xgb_tabular`` through the paper's own functions in ``run_fair_tuning_sensitivity``
  and ``paired_inference``, with rows matched across lag windows.

``xgb_tabular`` runs are reused from the paper's fair-tuning folder when they exist with
the same budget, and otherwise trained with the paper's own ``train_xgb_best``. As in the
paper, equal trials give comparable selection opportunity, not equal computation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from focused_audit.calendar_features import CALENDAR_COLUMNS, WEEKDAY_COLUMNS, load_new_models_config
from focused_audit.common import (Config, config_fingerprint, config_path, feature_path, file_sha256, prediction_frame,
                                  refuse_overwrite, revision_root, write_json)
from focused_audit.modeling import matrix, parameter_grid, require_xgboost
from focused_audit.new_models import code_sha256, holiday_calendar_sha256, package_versions
from focused_audit.paired_inference import markdown_table, paired_inference_best_by_horizon, paired_inference_by_setting
from focused_audit.run_fair_tuning_sensitivity import (best_by_horizon, best_configs, completed_run, limited,
                                                       load_completed_run, metric_rows_for, requested_settings,
                                                       run_paths, summarize, train_xgb_best)
from focused_audit.train_calendar_ensemble import calendar_feature_frame

MODEL = "xgb_calendar"
BASELINE = "xgb_tabular"


def search_space(config: Config, budget: int) -> list[dict]:
    """The paper's equal-budget trials: the first ``budget`` grid points in grid order."""
    return limited(parameter_grid(config), budget)


def fit_best(config: Config, frame: pd.DataFrame, columns: list[str], model: str, horizon: int, lag_window: int, seed: int,
             budget: int, out_dir: Path, force: bool, provenance: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Same trial loop, estimator settings, selection, and outputs as the paper's ``train_xgb_best``."""
    XGBRegressor = require_xgboost()
    train, val = frame[frame["split"] == "train"], frame[frame["split"] == "val"]
    trials, best = [], None
    for trial_id, params in enumerate(search_space(config, budget)):
        estimator = XGBRegressor(n_estimators=3000, objective="reg:absoluteerror", tree_method="hist", random_state=seed,
                                 n_jobs=-1, eval_metric="mae", early_stopping_rounds=75, **params)
        estimator.fit(matrix(train, columns), train["target"], eval_set=[(matrix(val, columns), val["target"])], verbose=False)
        val_mae = float(mean_absolute_error(val["target"], np.maximum(estimator.predict(matrix(val, columns)), 0.0)))
        record = {"trial": trial_id, "model": model, "horizon": horizon, "lag_window": lag_window, "seed": seed,
                  "validation_mae": val_mae, "best_iteration": int(estimator.best_iteration), **params}
        trials.append(record)
        if best is None or val_mae < best[0]:
            best = (val_mae, record, estimator)
    if best is None:
        raise RuntimeError(f"No XGBoost trials were evaluated for {model}")
    _, best_record, estimator = best
    predictions = [prediction_frame(part, np.maximum(estimator.predict(matrix(part, columns)), 0.0), model, seed)
                   for part in (frame[frame["split"] == split].copy() for split in ("val", "test"))]
    pred_frame = pd.concat(predictions, ignore_index=True)
    metrics = metric_rows_for(pred_frame, model, horizon, lag_window, seed)
    pred_path, metrics_path, manifest_path = run_paths(out_dir, model, horizon, lag_window, seed)
    refuse_overwrite(pred_path, force)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pred_frame.to_parquet(pred_path, index=False)
    estimator.save_model(metrics_path.parent / "model.json")
    metrics.to_csv(metrics_path, index=False)
    write_json(manifest_path, {"model": model, "horizon": horizon, "lag_window": lag_window, "seed": seed,
                               "fair_tuning_budget": budget, "best": best_record, "features": columns,
                               "config_sha256": config_fingerprint(config), "prediction_path": pred_path.name, **provenance})
    return pred_frame, metrics, trials


def train_calendar_best(config: Config, horizon: int, lag_window: int, seed: int, budget: int, out_dir: Path, force: bool,
                        new_config: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    frame, columns = calendar_feature_frame(horizon, lag_window, new_config)
    return fit_best(config, frame, columns, MODEL, horizon, lag_window, seed, budget, out_dir, force, {
        "feature_store_sha256": file_sha256(feature_path(horizon, lag_window)),
        "holiday_calendar_sha256": holiday_calendar_sha256(),
        "added_feature_groups": {"target_calendar": CALENDAR_COLUMNS, "weekday_history": WEEKDAY_COLUMNS},
        "code_sha256": code_sha256("calendar_features", "train_calendar_ensemble", "run_fair_tuning_calendar"),
        "versions": package_versions("xgboost", "pandas", "numpy")})


def load_run(out_dir: Path, model: str, horizon: int, lag_window: int, seed: int, budget: int) -> tuple[pd.DataFrame, list[dict]]:
    _, metrics_path, manifest_path = run_paths(out_dir, model, horizon, lag_window, seed)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("fair_tuning_budget", -1)) != budget:
        raise ValueError(f"{manifest_path} used budget {manifest.get('fair_tuning_budget')}, not {budget}; "
                         "use --force to retrain or a separate --out-dir")
    if model == BASELINE:
        return load_completed_run(out_dir, model, horizon, lag_window, seed)
    return pd.read_csv(metrics_path), [{**manifest["best"], "recovered_from_manifest": True}]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--settings", choices=["full", "selected", "first"], default="full",
                   help="full = every horizon x lag window, so lag is selected on validation as in the paper's Table 5")
    p.add_argument("--budget", type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--out-dir", type=Path, help="Defaults to the paper's fair-tuning folder so tabular runs are shared")
    p.add_argument("--bootstrap-replicates", type=int)
    p.add_argument("--resume", action="store_true", help="Reuse completed xgb_calendar runs")
    p.add_argument("--force", action="store_true", help="Retrain existing runs and overwrite reports")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    budget = int(a.budget or config.fair_tuning_budget)
    if budget < 1:
        raise ValueError("--budget must be positive")
    settings = requested_settings(config, a.settings)
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    out_dir = a.out_dir or revision_root(config) / "fair_tuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows, trial_rows, sources = [], [], []
    for horizon, lag_window in settings:
        for seed in seeds:
            if completed_run(out_dir, BASELINE, horizon, lag_window, seed) and not a.force:
                metrics, trials = load_run(out_dir, BASELINE, horizon, lag_window, seed, budget)
                sources.append({"model": BASELINE, "horizon": horizon, "lag_window": lag_window, "seed": seed, "source": "reused"})
            else:
                _, metrics, trials = train_xgb_best(config, BASELINE, horizon, lag_window, seed, budget, out_dir, a.force)
                sources.append({"model": BASELINE, "horizon": horizon, "lag_window": lag_window, "seed": seed, "source": "trained"})
            metric_rows.append(metrics)
            trial_rows += trials
            if a.resume and completed_run(out_dir, MODEL, horizon, lag_window, seed):
                metrics, trials = load_run(out_dir, MODEL, horizon, lag_window, seed, budget)
            else:
                _, metrics, trials = train_calendar_best(config, horizon, lag_window, seed, budget, out_dir, a.force, new_config)
            metric_rows.append(metrics)
            trial_rows += trials
            print(f"H={horizon} L={lag_window} seed={seed} done", flush=True)

    seed_metrics, trials = pd.concat(metric_rows, ignore_index=True), pd.DataFrame(trial_rows)
    best = best_configs(trials)
    chosen, best_summary = best_by_horizon(seed_metrics, best)
    reps = int(a.bootstrap_replicates or config.bootstrap_replicates)
    paired_best = paired_inference_best_by_horizon(out_dir, config, chosen, [MODEL], baseline_model=BASELINE, split="test", reps=reps)
    paired_setting = paired_inference_by_setting(out_dir, config, [MODEL], baseline_model=BASELINE, split="test", reps=reps)
    if not paired_setting.empty:
        paired_setting = paired_setting[paired_setting.apply(lambda r: (int(r.horizon), int(r.lag_window)) in set(settings), axis=1)]
    outputs = {"seed_metrics": seed_metrics, "trials": trials, "best_configs": best, "summary": summarize(seed_metrics),
               "best_by_horizon": chosen, "best_by_horizon_summary": best_summary, "paired_best_by_horizon": paired_best,
               "paired_by_setting": paired_setting, "baseline_sources": pd.DataFrame(sources)}
    paths = {name: out_dir / f"calendar_fair_tuning_{name}.csv" for name in outputs}
    paths["report"] = out_dir / "calendar_fair_tuning_report.md"
    for path in paths.values():
        refuse_overwrite(path, a.force or a.resume)
    for name, frame in outputs.items():
        frame.to_csv(paths[name], index=False)
    test = best_summary[best_summary["split"].eq("test")] if not best_summary.empty else best_summary
    paths["report"].write_text("\n".join([
        "# Equal-budget tuning: xgb_calendar against xgb_tabular", "",
        f"Each model and seed receives the paper's first {budget} grid points per horizon and lag window; validation MAE "
        "selects configuration and lag independently per model and seed before test evaluation. Negative `delta_mae` "
        "favors xgb_calendar; intervals use the paper's 7-date block bootstrap on rows matched across lag windows.", "",
        "## Selected configuration per horizon (test split)", "", markdown_table(test), "",
        "## Paired best-by-horizon comparison", "", markdown_table(paired_best), ""]), encoding="utf-8")
    write_json(out_dir / "calendar_fair_tuning_manifest.json", {
        "settings": [{"horizon": h, "lag_window": l} for h, l in settings], "seeds": seeds, "fair_tuning_budget": budget,
        "models": [BASELINE, MODEL], "search_space": search_space(config, budget), "bootstrap_replicates": reps,
        "outputs": {k: v.name for k, v in paths.items()}})
    print(paths["report"])
    print(markdown_table(paired_best))


if __name__ == "__main__":
    main()
