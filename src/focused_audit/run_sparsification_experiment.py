from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from focused_audit.build_sparsified_graph import build_one, density_label
from focused_audit.common import (
    Config,
    OUT,
    config_fingerprint,
    config_path,
    feature_path,
    file_sha256,
    load_manifest,
    prediction_frame,
    prediction_path,
    refuse_overwrite,
    revision_root,
    write_json,
)
from focused_audit.modeling import columns_for, load_tuning, matrix, require_xgboost
from focused_audit.preprocessing import make_features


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


def graph_from_edges(edges: pd.DataFrame, metadata: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(metadata["node_id"].astype(str))
    for row in edges.itertuples(index=False):
        graph.add_edge(str(row.source), str(row.target), relations=tuple(str(row.relations).split("|")), weight=int(row.weight))
    return graph


def build_feature_store_for_density(
    config: Config,
    horizon: int,
    lag_window: int,
    density: float,
    edge_path: Path,
    out_dir: Path,
    force: bool,
) -> tuple[pd.DataFrame, dict, Path]:
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    metadata = pd.read_parquet(OUT / "preprocessed" / "metadata.parquet")
    edges = pd.read_parquet(edge_path)
    graph = graph_from_edges(edges, metadata)
    frame, manifest = make_features(panel, metadata, graph, config, horizon, lag_window)
    real_manifest = load_manifest(horizon, lag_window)
    if manifest["row_fingerprint"] != real_manifest["row_fingerprint"]:
        raise ValueError("Sparsified graph changed row identity; density sensitivity must keep matched rows.")
    label = density_label(density)
    path = out_dir / "features" / label / f"features_h{horizon}_l{lag_window}.parquet"
    manifest_path = path.with_suffix(".manifest.json")
    refuse_overwrite(path, force)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    manifest["sparsified_graph"] = {
        "density": density,
        "edge_path": str(edge_path),
        "edge_sha256": file_sha256(edge_path),
    }
    write_json(manifest_path, manifest)
    return frame, manifest, path


def legacy_tabular_mae(horizon: int, lag_window: int, seed: int, split: str) -> float:
    path = prediction_path("xgb_tabular", horizon, lag_window, seed)
    if not path.exists():
        return float("nan")
    pred = pd.read_parquet(path)
    pred = pred[pred["split"] == split]
    if pred.empty:
        return float("nan")
    return float(mean_absolute_error(pred["y_true"], pred["y_pred"]))


def train_density_model(
    config: Config,
    frame: pd.DataFrame,
    manifest: dict,
    model: str,
    density: float,
    horizon: int,
    lag_window: int,
    seed: int,
    out_dir: Path,
    force: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    XGBRegressor = require_xgboost()
    tuning = load_tuning(horizon, lag_window, config.tuning_seed)
    best = tuning["best"]
    params = {key: best[key] for key in config.xgb_search}
    params["n_estimators"] = int(best["best_iteration"]) + 1
    columns = columns_for(manifest, model)
    estimator = XGBRegressor(
        objective="reg:absoluteerror",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        eval_metric="mae",
        **params,
    )
    train = frame[frame["split"] == "train"]
    estimator.fit(matrix(train, columns), train["target"], verbose=False)
    label = density_label(density)
    run_model = f"{model}_{label}"
    predictions = []
    metric_rows = []
    for split in ("val", "test"):
        part = frame[frame["split"] == split].copy()
        pred = np.maximum(estimator.predict(matrix(part, columns)), 0.0)
        out = prediction_frame(part, pred, run_model, seed)
        predictions.append(out)
        error = out["y_pred"] - out["y_true"]
        abs_error = error.abs()
        tabular_mae = legacy_tabular_mae(horizon, lag_window, seed, split)
        mae = float(mean_absolute_error(out["y_true"], out["y_pred"]))
        metric_rows.append(
            {
                "density": density,
                "density_label": label,
                "model": model,
                "run_model": run_model,
                "horizon": horizon,
                "lag_window": lag_window,
                "seed": seed,
                "split": split,
                "mae": mae,
                "rmse": float(root_mean_squared_error(out["y_true"], out["y_pred"])),
                "bias": float(error.mean()),
                "median_ae": float(abs_error.median()),
                "p90_ae": float(abs_error.quantile(0.9)),
                "tabular_mae": tabular_mae,
                "delta_mae": mae - tabular_mae if not np.isnan(tabular_mae) else np.nan,
                "relative_improvement": -(mae - tabular_mae) / tabular_mae if tabular_mae and not np.isnan(tabular_mae) else np.nan,
                "observations": int(len(out)),
            }
        )
    pred_frame = pd.concat(predictions, ignore_index=True)
    pred_path = out_dir / "predictions" / run_model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"
    model_dir = out_dir / "models" / run_model / f"h{horizon}_l{lag_window}_seed{seed}"
    refuse_overwrite(pred_path, force)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    pred_frame.to_parquet(pred_path, index=False)
    estimator.save_model(model_dir / "model.json")
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(model_dir / "metrics.csv", index=False)
    write_json(
        model_dir / "run_manifest.json",
        {
            "model": model,
            "run_model": run_model,
            "density": density,
            "horizon": horizon,
            "lag_window": lag_window,
            "seed": seed,
            "features": columns,
            "parameters": params,
            "frozen_from": str(OUT / "tuning" / f"xgb_tabular_h{horizon}_l{lag_window}_seed{config.tuning_seed}.json"),
            "config_sha256": config_fingerprint(config),
            "prediction_path": str(pred_path),
        },
    )
    return pred_frame, metrics


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(["density", "density_label", "model", "horizon", "lag_window", "split"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            mae_mean=("mae", "mean"),
            rmse_mean=("rmse", "mean"),
            bias_mean=("bias", "mean"),
            median_ae_mean=("median_ae", "mean"),
            p90_ae_mean=("p90_ae", "mean"),
            tabular_mae_mean=("tabular_mae", "mean"),
            delta_mae_mean=("delta_mae", "mean"),
            relative_improvement_mean=("relative_improvement", "mean"),
        )
        .sort_values(["horizon", "lag_window", "model", "density", "split"])
    )


def write_report(path: Path, summary: pd.DataFrame) -> None:
    test = summary[summary["split"] == "test"].copy()
    lines = [
        "# SG-24 graph sparsification sensitivity",
        "",
        "`delta_mae = MAE(sparsified graph model) - MAE(legacy tabular XGBoost)`. Negative values favor the graph treatment.",
        "",
        markdown_table(test),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run additive SG-24 graph-density sensitivity experiments.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--settings", choices=["selected", "first", "full"], default="selected")
    parser.add_argument("--density", type=float, action="append", dest="densities")
    parser.add_argument("--models", nargs="+", choices=["xgb_static_graph", "xgb_neighbor_graph"], default=["xgb_neighbor_graph"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    out_dir = args.out_dir or revision_root(config) / "sparsification"
    densities = args.densities or list(config.sparsification_densities)
    seeds = args.seeds if args.seeds is not None else list(config.seeds)
    settings = requested_settings(config, args.settings)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for density in densities:
        edge_path, _ = build_one(config, float(density), out_dir, args.force)
        for horizon, lag_window in settings:
            frame, manifest, _ = build_feature_store_for_density(
                config, horizon, lag_window, float(density), edge_path, out_dir, args.force
            )
            for model in args.models:
                for seed in seeds:
                    _, metrics = train_density_model(
                        config, frame, manifest, model, float(density), horizon, lag_window, int(seed), out_dir, args.force
                    )
                    rows.append(metrics)
    seed_metrics = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    summary = summarize(seed_metrics) if not seed_metrics.empty else pd.DataFrame()
    output_paths = {
        "seed_metrics": out_dir / "sparsification_seed_metrics.csv",
        "summary": out_dir / "sparsification_summary.csv",
        "report": out_dir / "sparsification_report.md",
        "manifest": out_dir / "run_manifest.json",
    }
    for path in output_paths.values():
        refuse_overwrite(path, args.force)
    seed_metrics.to_csv(output_paths["seed_metrics"], index=False)
    summary.to_csv(output_paths["summary"], index=False)
    write_report(output_paths["report"], summary)
    write_json(
        output_paths["manifest"],
        {
            "config_path": str(args.config),
            "settings": [{"horizon": h, "lag_window": l} for h, l in settings],
            "densities": densities,
            "models": args.models,
            "seeds": seeds,
            "outputs": {
                "seed_metrics": str(output_paths["seed_metrics"]),
                "summary": str(output_paths["summary"]),
                "report": str(output_paths["report"]),
            },
        },
    )
    print(output_paths["report"])


if __name__ == "__main__":
    main()
