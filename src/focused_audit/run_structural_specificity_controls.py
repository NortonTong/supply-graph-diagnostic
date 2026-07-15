from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from focused_audit.common import Config, OUT, ROOT, config_fingerprint, config_path, feature_path, file_sha256, load_manifest, prediction_path, refuse_overwrite, write_json
from focused_audit.controls import degree_preserving_control, random_graph_control
from focused_audit.modeling import columns_for, load_tuning, matrix, require_xgboost
from focused_audit.preprocessing import make_features


KEYS = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
warnings.filterwarnings("ignore", category=PerformanceWarning)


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
            if isinstance(value, float):
                cells.append(f"{value:.6g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_selected_lags(config: Config, use_full_grid: bool) -> list[tuple[int, int]]:
    if use_full_grid:
        return [(int(h), int(l)) for h in config.horizons for l in config.lag_windows]
    path = OUT / "tuning" / "selected_lag_windows.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run focused_audit.run_focused_audit first, or pass --full-grid."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return sorted((int(horizon), int(item["lag_window"])) for horizon, item in payload.items())


def load_real_graph() -> nx.Graph:
    metadata = pd.read_parquet(OUT / "preprocessed" / "metadata.parquet")
    edges = pd.read_parquet(OUT / "graph" / "projected_edges.parquet")
    graph = nx.Graph()
    graph.add_nodes_from(metadata["node_id"].astype(str))
    for row in edges.itertuples(index=False):
        graph.add_edge(row.source, row.target, relations=tuple(str(row.relations).split("|")), weight=int(row.weight))
    return graph


def build_control_frame(
    config: Config,
    kind: str,
    horizon: int,
    lag_window: int,
    null_seed: int,
    real_graph: nx.Graph,
    panel: pd.DataFrame,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    if kind == "random":
        graph = random_graph_control(real_graph, null_seed)
        frame, manifest = make_features(panel, metadata, graph, config, horizon, lag_window)
    elif kind == "degree_preserving":
        graph = degree_preserving_control(real_graph, null_seed)
        frame, manifest = make_features(panel, metadata, graph, config, horizon, lag_window)
    elif kind == "permuted":
        frame = pd.read_parquet(feature_path(horizon, lag_window))
        manifest = load_manifest(horizon, lag_window)
        rng = np.random.default_rng(null_seed)
        for column in manifest["feature_groups"]["neighbor_graph"]:
            frame[column] = frame.groupby("forecast_origin", group_keys=False)[column].transform(
                lambda values: pd.Series(rng.permutation(values.to_numpy()), index=values.index)
            )
    else:
        raise ValueError(f"Unsupported null-control kind: {kind}")

    real_manifest = load_manifest(horizon, lag_window)
    if manifest["row_fingerprint"] != real_manifest["row_fingerprint"]:
        raise ValueError(
            f"Row fingerprint mismatch for {kind}, H={horizon}, L={lag_window}; null controls must keep matched rows."
        )
    return frame, manifest


def train_control_model(
    config: Config,
    frame: pd.DataFrame,
    manifest: dict,
    horizon: int,
    lag_window: int,
    model_seed: int,
) -> tuple[pd.DataFrame, dict]:
    XGBRegressor = require_xgboost()
    tuning = load_tuning(horizon, lag_window, config.tuning_seed)
    best = tuning["best"]
    params = {key: best[key] for key in config.xgb_search}
    params["n_estimators"] = int(best["best_iteration"]) + 1
    columns = columns_for(manifest, "xgb_neighbor_graph")
    model = XGBRegressor(
        objective="reg:absoluteerror",
        tree_method="hist",
        random_state=model_seed,
        n_jobs=-1,
        eval_metric="mae",
        **params,
    )
    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"].copy()
    model.fit(matrix(train, columns), train["target"], verbose=False)
    pred = np.maximum(model.predict(matrix(test, columns)), 0.0)
    out = test[KEYS + ["target"]].copy()
    out["seed"] = model_seed
    out["y_true"] = out.pop("target").astype(float)
    out["y_pred"] = pred
    metrics = {
        "mae": float(mean_absolute_error(out["y_true"], out["y_pred"])),
        "rmse": float(root_mean_squared_error(out["y_true"], out["y_pred"])),
        "observations": int(len(out)),
        "features": int(len(columns)),
        "parameters": params,
    }
    return out, metrics


def paired_delta(control_predictions: pd.DataFrame, horizon: int, lag_window: int, model_seed: int) -> dict:
    path = prediction_path("xgb_tabular", horizon, lag_window, model_seed)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing tabular predictions {path}. Run focused_audit.run_focused_audit before null-control completion."
        )
    tabular = pd.read_parquet(path)
    tabular = tabular[tabular["split"] == "test"][KEYS + ["seed", "y_true", "y_pred"]].rename(
        columns={"y_pred": "tabular_pred"}
    )
    paired = control_predictions.merge(tabular, on=KEYS + ["seed", "y_true"], validate="one_to_one")
    tabular_abs = (paired["y_true"] - paired["tabular_pred"]).abs()
    control_abs = (paired["y_true"] - paired["y_pred"]).abs()
    tabular_mae = float(tabular_abs.mean())
    control_mae = float(control_abs.mean())
    delta = control_mae - tabular_mae
    return {
        "tabular_mae": tabular_mae,
        "candidate_mae": control_mae,
        "delta_mae": float(delta),
        "relative_improvement": float(-delta / tabular_mae) if tabular_mae else np.nan,
        "paired_rows": int(len(paired)),
    }


def load_real_neighbor_summary() -> pd.DataFrame:
    path = OUT / "paper_outputs" / "main_results_summary.csv"
    if not path.exists():
        return pd.DataFrame(columns=["horizon", "lag_window", "real_neighbor_delta_mae", "real_neighbor_relative_improvement"])
    summary = pd.read_csv(path)
    real = summary[summary["model"] == "xgb_neighbor_graph"].copy()
    if real.empty:
        return pd.DataFrame(columns=["horizon", "lag_window", "real_neighbor_delta_mae", "real_neighbor_relative_improvement"])
    return real.rename(
        columns={
            "delta_mae_mean": "real_neighbor_delta_mae",
            "relative_improvement_mean": "real_neighbor_relative_improvement",
        }
    )[["horizon", "lag_window", "real_neighbor_delta_mae", "real_neighbor_relative_improvement"]]


def summarize_null_distribution(seed_metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    draw_summary = (
        seed_metrics.groupby(["kind", "horizon", "lag_window", "null_id"], as_index=False)
        .agg(
            seeds=("model_seed", "nunique"),
            candidate_mae=("candidate_mae", "mean"),
            tabular_mae=("tabular_mae", "mean"),
            delta_mae=("delta_mae", "mean"),
            relative_improvement=("relative_improvement", "mean"),
        )
        .sort_values(["horizon", "lag_window", "kind", "null_id"])
    )
    rows = []
    real = load_real_neighbor_summary()
    for keys, group in draw_summary.groupby(["kind", "horizon", "lag_window"]):
        kind, horizon, lag_window = keys
        delta = group["delta_mae"].to_numpy()
        rel = group["relative_improvement"].to_numpy()
        row = {
            "kind": kind,
            "horizon": int(horizon),
            "lag_window": int(lag_window),
            "null_draws": int(group["null_id"].nunique()),
            "delta_mae_mean": float(np.mean(delta)),
            "delta_mae_std": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
            "delta_mae_q025": float(np.quantile(delta, 0.025)),
            "delta_mae_median": float(np.quantile(delta, 0.5)),
            "delta_mae_q975": float(np.quantile(delta, 0.975)),
            "relative_improvement_mean": float(np.mean(rel)),
            "relative_improvement_q025": float(np.quantile(rel, 0.025)),
            "relative_improvement_median": float(np.quantile(rel, 0.5)),
            "relative_improvement_q975": float(np.quantile(rel, 0.975)),
            "null_beats_tabular_rate": float(np.mean(delta < 0)),
        }
        match = real[(real["horizon"] == horizon) & (real["lag_window"] == lag_window)]
        if not match.empty:
            real_delta = float(match.iloc[0]["real_neighbor_delta_mae"])
            row["real_neighbor_delta_mae"] = real_delta
            row["real_neighbor_relative_improvement"] = float(match.iloc[0]["real_neighbor_relative_improvement"])
            row["null_as_good_or_better_rate"] = float(np.mean(delta <= real_delta))
            row["real_better_than_null_q025"] = bool(real_delta < row["delta_mae_q025"])
            row["real_better_than_null_median"] = bool(real_delta < row["delta_mae_median"])
        rows.append(row)
    distribution = pd.DataFrame(rows).sort_values(["horizon", "lag_window", "kind"])
    return draw_summary, distribution


def write_report(path: Path, distribution: pd.DataFrame) -> None:
    columns = [
        "kind",
        "horizon",
        "lag_window",
        "null_draws",
        "delta_mae_mean",
        "delta_mae_q025",
        "delta_mae_median",
        "delta_mae_q975",
        "real_neighbor_delta_mae",
        "null_as_good_or_better_rate",
    ]
    available = [column for column in columns if column in distribution.columns]
    lines = [
        "# Structural-specificity null-control report",
        "",
        "`delta_mae = MAE(candidate) - MAE(tabular)`. Negative values favor the graph/control treatment.",
        "",
        "Use this table to compare the real neighbor graph against distributions of random, degree-preserving, and permuted null controls.",
        "",
        markdown_table(distribution[available]),
        "",
        "Paper rule of thumb: a real-graph gain is topology-specific only if it is both practically/statistically supported and unusually strong relative to the null distribution.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-draw null graph controls for the final-paper structural-specificity experiment."
        )
    )
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--null-draws", type=int, default=30)
    parser.add_argument("--kinds", nargs="+", choices=["random", "degree_preserving", "permuted"], default=["random", "degree_preserving", "permuted"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--base-null-seed", type=int, default=20260713)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "final_paper" / "structural_specificity")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.null_draws < 1:
        raise ValueError("--null-draws must be positive")
    seeds = list(args.seeds) if args.seeds is not None else list(config.seeds)
    settings = load_selected_lags(config, args.full_grid)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_metrics_path = out_dir / "null_seed_metrics.csv"
    draw_summary_path = out_dir / "null_draw_summary.csv"
    distribution_path = out_dir / "null_distribution_summary.csv"
    report_path = out_dir / "multi_null_controls_report.md"
    predictions_path = out_dir / "null_predictions.parquet"
    outputs = [seed_metrics_path, draw_summary_path, distribution_path, report_path]
    if args.save_predictions:
        outputs.append(predictions_path)
    for path in outputs:
        refuse_overwrite(path, args.force)

    real_graph = load_real_graph()
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    metadata = pd.read_parquet(OUT / "preprocessed" / "metadata.parquet")

    metric_rows = []
    prediction_rows = []
    for horizon, lag_window in settings:
        for kind in args.kinds:
            for null_id in range(args.null_draws):
                for model_seed in seeds:
                    null_seed = args.base_null_seed + 100_000 * null_id + 1_000 * int(model_seed) + int(horizon) * 10 + int(lag_window)
                    frame, manifest = build_control_frame(config, kind, horizon, lag_window, null_seed, real_graph, panel, metadata)
                    predictions, metrics = train_control_model(config, frame, manifest, horizon, lag_window, model_seed)
                    delta = paired_delta(predictions, horizon, lag_window, model_seed)
                    row = {
                        "kind": kind,
                        "horizon": horizon,
                        "lag_window": lag_window,
                        "null_id": null_id,
                        "model_seed": model_seed,
                        "null_seed": null_seed,
                        **metrics,
                        **delta,
                    }
                    metric_rows.append(row)
                    if args.save_predictions:
                        predictions = predictions.copy()
                        predictions["kind"] = kind
                        predictions["null_id"] = null_id
                        predictions["null_seed"] = null_seed
                        prediction_rows.append(predictions)

    seed_metrics = pd.DataFrame(metric_rows).sort_values(["horizon", "lag_window", "kind", "null_id", "model_seed"])
    draw_summary, distribution = summarize_null_distribution(seed_metrics)
    seed_metrics.to_csv(seed_metrics_path, index=False)
    draw_summary.to_csv(draw_summary_path, index=False)
    distribution.to_csv(distribution_path, index=False)
    write_report(report_path, distribution)
    if args.save_predictions and prediction_rows:
        pd.concat(prediction_rows, ignore_index=True).to_parquet(predictions_path, index=False)

    write_json(
        out_dir / "run_manifest.json",
        {
            "config_path": str(args.config),
            "config_sha256": config_fingerprint(config),
            "settings": [{"horizon": h, "lag_window": l} for h, l in settings],
            "kinds": args.kinds,
            "model_seeds": seeds,
            "null_draws": args.null_draws,
            "base_null_seed": args.base_null_seed,
            "projected_graph_sha256": file_sha256(OUT / "graph" / "projected_edges.parquet"),
            "outputs": {
                "seed_metrics": str(seed_metrics_path),
                "draw_summary": str(draw_summary_path),
                "distribution": str(distribution_path),
                "report": str(report_path),
                "predictions": str(predictions_path) if args.save_predictions else None,
            },
        },
    )
    print(report_path)


if __name__ == "__main__":
    main()
