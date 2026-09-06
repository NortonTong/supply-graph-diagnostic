from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from focused_audit.common import (
    Config,
    OUT,
    config_fingerprint,
    config_path,
    file_sha256,
    prediction_frame,
    refuse_overwrite,
    revision_root,
    write_json,
)
from focused_audit.modeling import columns_for, load_data, matrix, parameter_grid, require_xgboost
from focused_audit.paired_inference import build_paired_outputs
from focused_audit.train_pyg_gnn import run_training as run_pyg_training


XGB_MODELS = {"xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"}
PYG_MODELS = {"graphsage", "gat"}
NEURAL_MODELS = PYG_MODELS
NO_TUNE_MODELS = {"persistence"}
ALL_MODELS = ["persistence", "xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph", "graphsage", "gat"]


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    for row in frame.itertuples(index=False):
        cells = []
        for value in row:
            cells.append(f"{value:.6g}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def requested_settings(config: Config, mode: str) -> list[tuple[int, int]]:
    if mode == "first":
        return [(int(config.horizons[0]), int(config.lag_windows[0]))]
    if mode == "full":
        return [(int(h), int(l)) for h in config.horizons for l in config.lag_windows]
    path = OUT / "tuning" / "selected_lag_windows.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing selected lag windows: {path}. Use --settings first or run the old pipeline.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return sorted((int(horizon), int(item["lag_window"])) for horizon, item in payload.items())


def limited(items: Iterable[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    out = []
    for idx, item in enumerate(items):
        if idx >= budget:
            break
        out.append(item)
    return out


def gnn_grid(config: Config, model: str, budget: int) -> list[dict[str, Any]]:
    keys = tuple(key for key in config.gnn_search if model == "gat" or key != "heads")
    items = (dict(zip(keys, values)) for values in itertools.product(*(config.gnn_search[key] for key in keys)))
    return limited(items, budget)


def neural_dependency_error(exc: RuntimeError) -> bool:
    return "Install PyTorch Geometric" in str(exc)


def metric_rows_for(predictions: pd.DataFrame, model: str, horizon: int, lag_window: int, seed: int) -> pd.DataFrame:
    rows = []
    for split, part in predictions.groupby("split", sort=True):
        error = part["y_pred"] - part["y_true"]
        abs_error = error.abs()
        rows.append(
            {
                "model": model,
                "horizon": horizon,
                "lag_window": lag_window,
                "seed": seed,
                "split": split,
                "mae": float(mean_absolute_error(part["y_true"], part["y_pred"])),
                "rmse": float(root_mean_squared_error(part["y_true"], part["y_pred"])),
                "bias": float(error.mean()),
                "median_ae": float(abs_error.median()),
                "p90_ae": float(abs_error.quantile(0.9)),
                "observations": int(len(part)),
            }
        )
    return pd.DataFrame(rows)


def run_paths(out_dir: Path, model: str, horizon: int, lag_window: int, seed: int) -> tuple[Path, Path, Path]:
    pred_path = out_dir / "predictions" / model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"
    run_dir = out_dir / "models" / model / f"h{horizon}_l{lag_window}_seed{seed}"
    return pred_path, run_dir / "metrics.csv", run_dir / "run_manifest.json"


def completed_run(out_dir: Path, model: str, horizon: int, lag_window: int, seed: int) -> bool:
    pred_path, metrics_path, manifest_path = run_paths(out_dir, model, horizon, lag_window, seed)
    return pred_path.exists() and metrics_path.exists() and manifest_path.exists()


def load_completed_run(out_dir: Path, model: str, horizon: int, lag_window: int, seed: int) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    _, metrics_path, manifest_path = run_paths(out_dir, model, horizon, lag_window, seed)
    metrics = pd.read_csv(metrics_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if model == "persistence":
        val = metrics[metrics["split"].eq("val")]
        trial = {
            "trial": -1,
            "model": model,
            "horizon": horizon,
            "lag_window": lag_window,
            "seed": seed,
            "validation_mae": float(val["mae"].iloc[0]) if not val.empty else np.nan,
            "tuning_policy": manifest.get("tuning_policy", "no_tunable_parameters"),
            "source_feature": manifest.get("source_feature", "own_sales_order_lag1"),
            "recovered_from_manifest": True,
        }
    elif model in XGB_MODELS:
        trial = {**manifest["best"], "recovered_from_manifest": True}
    elif model in NEURAL_MODELS:
        trial = {
            "trial": -1,
            "model": model,
            "horizon": horizon,
            "lag_window": lag_window,
            "seed": seed,
            "validation_mae": float(manifest["validation_mae"]),
            "test_mae": float(manifest.get("test_mae", np.nan)),
            "best_epoch": int(manifest.get("best_epoch", -1)),
            "recovered_from_manifest": True,
            **manifest.get("parameters", {}),
        }
    else:
        raise ValueError(f"Unsupported completed model: {model}")
    return metrics, [trial]


def train_persistence_baseline(
    horizon: int,
    lag_window: int,
    seed: int,
    out_dir: Path,
    force: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    model = "persistence"
    frame, _ = load_data(horizon, lag_window)
    predictions = []
    for split in ("val", "test"):
        part = frame[frame["split"] == split].copy()
        predictions.append(prediction_frame(part, part["own_sales_order_lag1"].to_numpy(), model, seed))
    pred_frame = pd.concat(predictions, ignore_index=True)
    metrics = metric_rows_for(pred_frame, model, horizon, lag_window, seed)
    pred_path = out_dir / "predictions" / model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"
    run_dir = out_dir / "models" / model / f"h{horizon}_l{lag_window}_seed{seed}"
    refuse_overwrite(pred_path, force)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_frame.to_parquet(pred_path, index=False)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    val_mae = float(metrics.loc[metrics["split"].eq("val"), "mae"].iloc[0])
    trial = {
        "trial": 0,
        "model": model,
        "horizon": horizon,
        "lag_window": lag_window,
        "seed": seed,
        "validation_mae": val_mae,
        "tuning_policy": "no_tunable_parameters",
        "source_feature": "own_sales_order_lag1",
    }
    write_json(
        run_dir / "run_manifest.json",
        {
            "model": model,
            "horizon": horizon,
            "lag_window": lag_window,
            "seed": seed,
            "tuning_policy": "no_tunable_parameters",
            "source_feature": "own_sales_order_lag1",
            "prediction_path": str(pred_path),
        },
    )
    return pred_frame, metrics, [trial]


def train_xgb_best(
    config: Config,
    model: str,
    horizon: int,
    lag_window: int,
    seed: int,
    budget: int,
    out_dir: Path,
    force: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    XGBRegressor = require_xgboost()
    frame, manifest = load_data(horizon, lag_window)
    columns = columns_for(manifest, model)
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    trials = []
    best = None
    for trial_id, params in enumerate(limited(parameter_grid(config), budget)):
        estimator = XGBRegressor(
            n_estimators=3000,
            objective="reg:absoluteerror",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            eval_metric="mae",
            early_stopping_rounds=75,
            **params,
        )
        estimator.fit(matrix(train, columns), train["target"], eval_set=[(matrix(val, columns), val["target"])], verbose=False)
        val_pred = np.maximum(estimator.predict(matrix(val, columns)), 0.0)
        val_mae = float(mean_absolute_error(val["target"], val_pred))
        record = {
            "trial": trial_id,
            "model": model,
            "horizon": horizon,
            "lag_window": lag_window,
            "seed": seed,
            "validation_mae": val_mae,
            "best_iteration": int(estimator.best_iteration),
            **params,
        }
        trials.append(record)
        if best is None or val_mae < best[0]:
            best = (val_mae, record, estimator)
    if best is None:
        raise RuntimeError(f"No XGBoost trials were evaluated for {model}")
    _, best_record, estimator = best
    predictions = []
    for split in ("val", "test"):
        part = frame[frame["split"] == split].copy()
        pred = np.maximum(estimator.predict(matrix(part, columns)), 0.0)
        predictions.append(prediction_frame(part, pred, model, seed))
    pred_frame = pd.concat(predictions, ignore_index=True)
    metrics = metric_rows_for(pred_frame, model, horizon, lag_window, seed)
    pred_path = out_dir / "predictions" / model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"
    run_dir = out_dir / "models" / model / f"h{horizon}_l{lag_window}_seed{seed}"
    refuse_overwrite(pred_path, force)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_frame.to_parquet(pred_path, index=False)
    estimator.save_model(run_dir / "model.json")
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    write_json(
        run_dir / "run_manifest.json",
        {
            "model": model,
            "horizon": horizon,
            "lag_window": lag_window,
            "seed": seed,
            "fair_tuning_budget": budget,
            "best": best_record,
            "features": columns,
            "config_sha256": config_fingerprint(config),
            "feature_store_sha256": file_sha256(OUT / "features" / f"features_h{horizon}_l{lag_window}.parquet"),
            "prediction_path": str(pred_path),
        },
    )
    return pred_frame, metrics, trials


def train_pyg_best(
    config: Config,
    model: str,
    horizon: int,
    lag_window: int,
    seed: int,
    budget: int,
    out_dir: Path,
    force: bool,
    epochs: int,
    patience: int,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    trials = []
    best = None
    for trial_id, params in enumerate(gnn_grid(config, model, budget)):
        result = run_pyg_training(
            config=config,
            horizon=horizon,
            lag_window=lag_window,
            seed=seed,
            model_name=model,
            out_dir=out_dir,
            hidden_channels=int(params.get("hidden_channels", 64)),
            learning_rate=float(params.get("learning_rate", 0.001)),
            weight_decay=float(params.get("weight_decay", 0.0001)),
            dropout=float(params.get("dropout", 0.1)),
            heads=int(params.get("heads", 2)),
            epochs=epochs,
            patience=patience,
            device=device,
            write_outputs=False,
        )
        record = {
            "trial": trial_id,
            "model": model,
            "horizon": horizon,
            "lag_window": lag_window,
            "seed": seed,
            "validation_mae": result["validation_mae"],
            "test_mae": result["test_mae"],
            "best_epoch": result["best_epoch"],
            **params,
        }
        trials.append(record)
        if best is None or result["validation_mae"] < best[0]:
            best = (result["validation_mae"], params)
    if best is None:
        raise RuntimeError(f"No PyG trials were evaluated for {model}")
    _, params = best
    run_pyg_training(
        config=config,
        horizon=horizon,
        lag_window=lag_window,
        seed=seed,
        model_name=model,
        out_dir=out_dir,
        hidden_channels=int(params.get("hidden_channels", 64)),
        learning_rate=float(params.get("learning_rate", 0.001)),
        weight_decay=float(params.get("weight_decay", 0.0001)),
        dropout=float(params.get("dropout", 0.1)),
        heads=int(params.get("heads", 2)),
        epochs=epochs,
        patience=patience,
        device=device,
        force=force,
    )
    pred_path = out_dir / "predictions" / model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"
    pred_frame = pd.read_parquet(pred_path)
    metrics = metric_rows_for(pred_frame, model, horizon, lag_window, seed)
    return pred_frame, metrics, trials


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    tabular = metrics[metrics["model"] == "xgb_tabular"][
        ["horizon", "lag_window", "seed", "split", "mae"]
    ].rename(columns={"mae": "fair_tabular_mae"})
    enriched = metrics.merge(tabular, on=["horizon", "lag_window", "seed", "split"], how="left")
    enriched["delta_vs_fair_tabular"] = enriched["mae"] - enriched["fair_tabular_mae"]
    enriched["relative_gain_vs_fair_tabular"] = -enriched["delta_vs_fair_tabular"] / enriched["fair_tabular_mae"]
    return (
        enriched.groupby(["model", "horizon", "lag_window", "split"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            mae_mean=("mae", "mean"),
            rmse_mean=("rmse", "mean"),
            bias_mean=("bias", "mean"),
            median_ae_mean=("median_ae", "mean"),
            p90_ae_mean=("p90_ae", "mean"),
            fair_tabular_mae_mean=("fair_tabular_mae", "mean"),
            delta_vs_fair_tabular_mean=("delta_vs_fair_tabular", "mean"),
            relative_gain_vs_fair_tabular_mean=("relative_gain_vs_fair_tabular", "mean"),
        )
        .sort_values(["horizon", "lag_window", "split", "model"])
    )


def best_configs(trials: pd.DataFrame) -> pd.DataFrame:
    if trials.empty:
        return pd.DataFrame()
    ordered = trials.sort_values(
        ["model", "horizon", "lag_window", "seed", "validation_mae", "trial"],
        kind="mergesort",
    )
    return ordered.groupby(["model", "horizon", "lag_window", "seed"], as_index=False).first()


def best_by_horizon(metrics: pd.DataFrame, best: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if metrics.empty or best.empty:
        return pd.DataFrame(), pd.DataFrame()
    chosen = (
        best.sort_values(["model", "horizon", "seed", "validation_mae", "lag_window"], kind="mergesort")
        .groupby(["model", "horizon", "seed"], as_index=False)
        .first()[["model", "horizon", "seed", "lag_window", "validation_mae", "trial"]]
        .rename(columns={"lag_window": "selected_lag_window", "validation_mae": "selected_validation_mae", "trial": "selected_trial"})
    )
    filtered = metrics.merge(
        chosen,
        left_on=["model", "horizon", "seed", "lag_window"],
        right_on=["model", "horizon", "seed", "selected_lag_window"],
        how="inner",
    )
    tabular = filtered[filtered["model"] == "xgb_tabular"][
        ["horizon", "seed", "split", "mae"]
    ].rename(columns={"mae": "fair_tabular_mae"})
    enriched = filtered.merge(tabular, on=["horizon", "seed", "split"], how="left")
    enriched["delta_vs_fair_tabular"] = enriched["mae"] - enriched["fair_tabular_mae"]
    enriched["relative_gain_vs_fair_tabular"] = -enriched["delta_vs_fair_tabular"] / enriched["fair_tabular_mae"]
    summary = (
        enriched.groupby(["model", "horizon", "split"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            selected_lag_windows=("selected_lag_window", lambda values: "|".join(str(int(v)) for v in sorted(set(values)))),
            mae_mean=("mae", "mean"),
            rmse_mean=("rmse", "mean"),
            bias_mean=("bias", "mean"),
            median_ae_mean=("median_ae", "mean"),
            p90_ae_mean=("p90_ae", "mean"),
            fair_tabular_mae_mean=("fair_tabular_mae", "mean"),
            delta_vs_fair_tabular_mean=("delta_vs_fair_tabular", "mean"),
            relative_gain_vs_fair_tabular_mean=("relative_gain_vs_fair_tabular", "mean"),
        )
        .sort_values(["horizon", "split", "model"])
    )
    return chosen, summary


def write_report(path: Path, summary: pd.DataFrame, best_horizon_summary: pd.DataFrame, budget: int) -> None:
    test = summary[summary["split"] == "test"].copy()
    best_test = best_horizon_summary[best_horizon_summary["split"] == "test"].copy()
    lines = [
        "# SG-24 fair-tuning sensitivity",
        "",
        f"Each requested model receives the same validation-search budget of {budget} trial(s) per setting/seed.",
        "Persistence is included as a no-tuning reference because it has no model hyperparameters.",
        "GraphSAGE and GAT select their best PyG configuration by validation MAE before test reporting.",
        "`delta_vs_fair_tabular = MAE(model) - MAE(fair-tuned tabular XGBoost)`.",
        "",
        "## Per-setting test summary",
        "",
        markdown_table(test),
        "",
        "## Best-by-horizon test summary",
        "",
        markdown_table(best_test),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run equal-budget tuning sensitivity for SG-24 model comparisons.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--settings", choices=["selected", "first", "full"], default="selected")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--skip-paired-inference", action="store_true")
    parser.add_argument("--strict-neural", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed per-run outputs and rebuild aggregate reports.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    budget = int(args.budget or config.fair_tuning_budget)
    if budget < 1:
        raise ValueError("--budget must be positive")
    settings = requested_settings(config, args.settings)
    if args.seeds is not None:
        seeds = args.seeds
    elif args.all_seeds:
        seeds = list(config.seeds)
    else:
        seeds = [int(config.tuning_seed)]
    out_dir = args.out_dir or revision_root(config) / "fair_tuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    trial_rows = []
    skipped_rows = []
    for horizon, lag_window in settings:
        for seed in seeds:
            for model in args.models:
                if args.resume and completed_run(out_dir, model, horizon, lag_window, seed):
                    metrics, trials = load_completed_run(out_dir, model, horizon, lag_window, seed)
                    metric_rows.append(metrics)
                    trial_rows.extend(trials)
                    continue
                try:
                    if model in XGB_MODELS:
                        _, metrics, trials = train_xgb_best(config, model, horizon, lag_window, seed, budget, out_dir, args.force)
                    elif model in PYG_MODELS:
                        _, metrics, trials = train_pyg_best(
                            config, model, horizon, lag_window, seed, budget, out_dir, args.force, args.epochs, args.patience, args.device
                        )
                    elif model in NO_TUNE_MODELS:
                        _, metrics, trials = train_persistence_baseline(horizon, lag_window, seed, out_dir, args.force)
                    else:
                        raise ValueError(f"Unsupported model: {model}")
                except RuntimeError as exc:
                    if model in NEURAL_MODELS and neural_dependency_error(exc) and not args.strict_neural:
                        skipped_rows.append(
                            {
                                "model": model,
                                "horizon": horizon,
                                "lag_window": lag_window,
                                "seed": seed,
                                "reason": str(exc),
                            }
                        )
                        continue
                    raise
                metric_rows.append(metrics)
                trial_rows.extend(trials)

    seed_metrics = pd.concat(metric_rows, ignore_index=True) if metric_rows else pd.DataFrame()
    trials = pd.DataFrame(trial_rows)
    summary = summarize(seed_metrics) if not seed_metrics.empty else pd.DataFrame()
    best = best_configs(trials)
    best_horizon, best_horizon_summary = best_by_horizon(seed_metrics, best)
    output_paths = {
        "seed_metrics": out_dir / "fair_tuning_seed_metrics.csv",
        "trials": out_dir / "fair_tuning_trials.csv",
        "best_configs": out_dir / "fair_tuning_best_configs.csv",
        "summary": out_dir / "fair_tuning_summary.csv",
        "best_by_horizon": out_dir / "fair_tuning_best_by_horizon.csv",
        "best_by_horizon_summary": out_dir / "fair_tuning_best_by_horizon_summary.csv",
        "skipped": out_dir / "fair_tuning_skipped_models.csv",
        "report": out_dir / "fair_tuning_report.md",
        "manifest": out_dir / "run_manifest.json",
    }
    for path in output_paths.values():
        refuse_overwrite(path, args.force or args.resume)
    seed_metrics.to_csv(output_paths["seed_metrics"], index=False)
    trials.to_csv(output_paths["trials"], index=False)
    best.to_csv(output_paths["best_configs"], index=False)
    summary.to_csv(output_paths["summary"], index=False)
    best_horizon.to_csv(output_paths["best_by_horizon"], index=False)
    best_horizon_summary.to_csv(output_paths["best_by_horizon_summary"], index=False)
    skipped = pd.DataFrame(skipped_rows)
    skipped.to_csv(output_paths["skipped"], index=False)
    write_report(output_paths["report"], summary, best_horizon_summary, budget)
    paired_outputs = {}
    if not args.skip_paired_inference:
        paired_outputs = {
            key: str(value)
            for key, value in build_paired_outputs(
                root=out_dir,
                config=config,
                models=args.models,
                reps=args.bootstrap_replicates,
                force=args.force or args.resume,
            ).items()
        }
    write_json(
        output_paths["manifest"],
        {
            "config_path": str(args.config),
            "settings": [{"horizon": h, "lag_window": l} for h, l in settings],
            "models": args.models,
            "seeds": seeds,
            "fair_tuning_budget": budget,
            "pyg_epochs": args.epochs,
            "pyg_patience": args.patience,
            "resume": args.resume,
            "skipped_models": skipped_rows,
            "outputs": {
                "seed_metrics": str(output_paths["seed_metrics"]),
                "trials": str(output_paths["trials"]),
                "best_configs": str(output_paths["best_configs"]),
                "summary": str(output_paths["summary"]),
                "best_by_horizon": str(output_paths["best_by_horizon"]),
                "best_by_horizon_summary": str(output_paths["best_by_horizon_summary"]),
                "skipped": str(output_paths["skipped"]),
                "report": str(output_paths["report"]),
                "paired_inference": paired_outputs,
            },
        },
    )
    print(output_paths["report"])


if __name__ == "__main__":
    main()
