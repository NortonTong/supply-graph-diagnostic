from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.common import OUT, ROOT, config_path, prediction_path, refuse_overwrite, write_json


MAIN_MODELS = ["xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"]


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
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


def selected_lags() -> list[tuple[int, int]]:
    path = OUT / "tuning" / "selected_lag_windows.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing selected lag file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return sorted((int(horizon), int(item["lag_window"])) for horizon, item in payload.items())


def load_predictions(models: list[str], settings: list[tuple[int, int]]) -> pd.DataFrame:
    rows = []
    for model in models:
        for horizon, lag_window in settings:
            for path in sorted((OUT / "predictions" / model).glob(f"h{horizon}_l{lag_window}_seed*.parquet")):
                rows.append(pd.read_parquet(path))
    if not rows:
        raise FileNotFoundError("No prediction files found for requested models/settings.")
    data = pd.concat(rows, ignore_index=True)
    settings_set = set(settings)
    mask = data[["horizon", "lag_window"]].apply(lambda row: (int(row.horizon), int(row.lag_window)) in settings_set, axis=1)
    return data[data["split"].eq("test") & mask].copy()


def add_error_columns(predictions: pd.DataFrame) -> pd.DataFrame:
    out = predictions.copy()
    out["absolute_error"] = (out["y_true"] - out["y_pred"]).abs()
    out["squared_error"] = (out["y_true"] - out["y_pred"]) ** 2
    out["bias"] = out["y_pred"] - out["y_true"]
    return out


def product_scales(settings: list[tuple[int, int]]) -> pd.DataFrame:
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    rows = []
    for horizon, lag_window in settings:
        manifest = json.loads((OUT / "features" / f"features_h{horizon}_l{lag_window}.manifest.json").read_text(encoding="utf-8"))
        train_end = pd.Timestamp(manifest["split_boundaries"]["train_end"])
        train = panel[panel["date"] <= train_end].sort_values(["node_id", "date"])
        for node_id, group in train.groupby("node_id"):
            diffs = group["sales_order"].diff().dropna()
            rows.append(
                {
                    "horizon": horizon,
                    "lag_window": lag_window,
                    "node_id": node_id,
                    "mase_scale": float(diffs.abs().mean()),
                    "rmsse_scale": float((diffs ** 2).mean()),
                }
            )
    scales = pd.DataFrame(rows)
    scales.loc[scales["mase_scale"] <= 0, "mase_scale"] = np.nan
    scales.loc[scales["rmsse_scale"] <= 0, "rmsse_scale"] = np.nan
    return scales


def demand_profiles(settings: list[tuple[int, int]]) -> pd.DataFrame:
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    rows = []
    for horizon, lag_window in settings:
        manifest = json.loads((OUT / "features" / f"features_h{horizon}_l{lag_window}.manifest.json").read_text(encoding="utf-8"))
        train_end = pd.Timestamp(manifest["split_boundaries"]["train_end"])
        train = panel[panel["date"] <= train_end]
        profiles = train.groupby("node_id", as_index=False).agg(
            train_mean=("sales_order", "mean"),
            zero_rate=("sales_order", lambda values: float((values == 0).mean())),
        )
        profiles["horizon"] = horizon
        profiles["lag_window"] = lag_window
        profiles["volume_group"] = pd.qcut(
            profiles["train_mean"].rank(method="first"),
            3,
            labels=["low_volume", "mid_volume", "high_volume"],
        )
        profiles["intermittency_group"] = np.where(profiles["zero_rate"] >= 0.5, "intermittent", "regular")
        rows.append(profiles)
    return pd.concat(rows, ignore_index=True)


def disaggregated_metrics(predictions: pd.DataFrame, settings: list[tuple[int, int]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = add_error_columns(predictions)
    data = data.merge(product_scales(settings), on=["horizon", "lag_window", "node_id"], how="left")
    data["scaled_abs"] = data["absolute_error"] / data["mase_scale"]
    data["scaled_sq"] = data["squared_error"] / data["rmsse_scale"]

    base = data.groupby(["horizon", "lag_window", "model", "seed"], as_index=False).agg(
        micro_mae=("absolute_error", "mean"),
        rmse=("squared_error", lambda values: float(np.sqrt(values.mean()))),
        mase=("scaled_abs", "mean"),
        rmsse=("scaled_sq", lambda values: float(np.sqrt(values.mean()))),
        bias=("bias", "mean"),
        median_ae=("absolute_error", "median"),
        p90_ae=("absolute_error", lambda values: float(values.quantile(0.9))),
    )
    per_product = data.groupby(["horizon", "lag_window", "model", "seed", "node_id"], as_index=False).agg(
        mae=("absolute_error", "mean"),
        bias=("bias", "mean"),
    )
    macro = per_product.groupby(["horizon", "lag_window", "model", "seed"], as_index=False).agg(macro_mae=("mae", "mean"))
    metrics = base.merge(macro, on=["horizon", "lag_window", "model", "seed"], how="left")

    tabular = metrics[metrics["model"] == "xgb_tabular"][
        ["horizon", "lag_window", "seed", "micro_mae", "macro_mae", "mase", "rmsse", "bias", "median_ae", "p90_ae"]
    ].rename(columns={column: f"tabular_{column}" for column in ["micro_mae", "macro_mae", "mase", "rmsse", "bias", "median_ae", "p90_ae"]})
    metrics = metrics.merge(tabular, on=["horizon", "lag_window", "seed"], how="left")
    for column in ["micro_mae", "macro_mae", "mase", "rmsse", "median_ae", "p90_ae"]:
        metrics[f"delta_{column}"] = metrics[column] - metrics[f"tabular_{column}"]
        metrics[f"relative_gain_{column}"] = -metrics[f"delta_{column}"] / metrics[f"tabular_{column}"]
    metrics["delta_bias"] = metrics["bias"] - metrics["tabular_bias"]

    tabular_product = per_product[per_product["model"] == "xgb_tabular"][
        ["horizon", "lag_window", "seed", "node_id", "mae"]
    ].rename(columns={"mae": "tabular_product_mae"})
    product = per_product.merge(tabular_product, on=["horizon", "lag_window", "seed", "node_id"], how="left")
    product["product_win"] = product["mae"] < product["tabular_product_mae"]
    win_rate = product.groupby(["horizon", "lag_window", "model", "seed"], as_index=False).agg(
        product_win_rate=("product_win", "mean")
    )
    metrics = metrics.merge(win_rate, on=["horizon", "lag_window", "model", "seed"], how="left")

    summary = metrics.groupby(["horizon", "lag_window", "model"], as_index=False).agg(
        seeds=("seed", "nunique"),
        micro_mae=("micro_mae", "mean"),
        macro_mae=("macro_mae", "mean"),
        mase=("mase", "mean"),
        rmsse=("rmsse", "mean"),
        bias=("bias", "mean"),
        median_ae=("median_ae", "mean"),
        p90_ae=("p90_ae", "mean"),
        delta_micro_mae=("delta_micro_mae", "mean"),
        delta_macro_mae=("delta_macro_mae", "mean"),
        delta_mase=("delta_mase", "mean"),
        delta_rmsse=("delta_rmsse", "mean"),
        delta_bias=("delta_bias", "mean"),
        product_win_rate=("product_win_rate", "mean"),
    )
    return summary.sort_values(["horizon", "model"]), metrics.sort_values(["horizon", "model", "seed"]), product


def regime_metrics(product: pd.DataFrame, settings: list[tuple[int, int]]) -> pd.DataFrame:
    profiles = demand_profiles(settings)
    product = product.merge(
        profiles[["horizon", "lag_window", "node_id", "volume_group", "intermittency_group"]],
        on=["horizon", "lag_window", "node_id"],
        how="left",
    )
    rows = []
    for group_column in ["volume_group", "intermittency_group"]:
        graph = product[product["model"].isin(["xgb_static_graph", "xgb_neighbor_graph"])].copy()
        graph[group_column] = graph[group_column].astype("string").fillna("unknown")
        grouped = graph.groupby(["horizon", "lag_window", "model", "seed", group_column], as_index=False, observed=True).agg(
            mae=("mae", "mean"),
            tabular_mae=("tabular_product_mae", "mean"),
            win_rate=("product_win", "mean"),
            products=("node_id", "nunique"),
        )
        grouped["delta_mae"] = grouped["mae"] - grouped["tabular_mae"]
        grouped["relative_gain"] = -grouped["delta_mae"] / grouped["tabular_mae"]
        grouped = grouped.rename(columns={group_column: "group_value"})
        grouped["group_type"] = group_column
        rows.append(grouped)
    regime = pd.concat(rows, ignore_index=True)
    return (
        regime.groupby(["horizon", "lag_window", "model", "group_type", "group_value"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            products=("products", "mean"),
            delta_mae=("delta_mae", "mean"),
            relative_gain=("relative_gain", "mean"),
            win_rate=("win_rate", "mean"),
        )
        .sort_values(["horizon", "model", "group_type", "group_value"])
    )


def threshold_sensitivity() -> pd.DataFrame:
    path = OUT / "paper_outputs" / "rq1_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    rq = pd.read_csv(path)
    rows = []
    for threshold in (0.02, 0.05, 0.10):
        frame = rq.copy()
        frame["threshold"] = threshold
        frame["meets_threshold"] = frame["relative_improvement_mean"] >= threshold
        rows.append(
            frame[
                [
                    "threshold",
                    "horizon",
                    "candidate",
                    "relative_improvement_mean",
                    "bootstrap_ci_low_mean",
                    "bootstrap_ci_high_mean",
                    "meets_threshold",
                    "supported_by_bootstrap",
                ]
            ]
        )
    return pd.concat(rows, ignore_index=True)


def optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def write_report(
    path: Path,
    disagg: pd.DataFrame,
    regime: pd.DataFrame,
    threshold: pd.DataFrame,
    null_distribution: pd.DataFrame,
    cv_summary: pd.DataFrame,
) -> None:
    graph_disagg = disagg[disagg["model"].isin(["xgb_static_graph", "xgb_neighbor_graph"])].copy()
    graph_disagg = graph_disagg[
        [
            "horizon",
            "model",
            "macro_mae",
            "mase",
            "rmsse",
            "delta_macro_mae",
            "delta_mase",
            "product_win_rate",
        ]
    ]
    lines = [
        "# Disaggregated error diagnostic tables",
        "",
        "This report gathers the final-paper disaggregated metrics, regime-level behavior, threshold sensitivity, multi-draw null controls, and split sensitivity if time-series CV has been run.",
        "",
        "## Disaggregated graph metrics",
        "",
        markdown_table(graph_disagg),
        "",
        "## Practical-threshold sensitivity",
        "",
        markdown_table(threshold) if not threshold.empty else "Run `focused_audit.build_paper_outputs` first.",
        "",
        "## Multi-draw negative-control distribution",
        "",
        markdown_table(null_distribution) if not null_distribution.empty else "Run `focused_audit.run_structural_specificity_controls` to generate this table.",
        "",
        "## Time-series CV / split sensitivity",
        "",
        markdown_table(cv_summary) if not cv_summary.empty else "Run `focused_audit.run_time_series_cv` for selected settings, then `focused_audit.evaluate_time_series_cv`.",
        "",
        "## Suggested paper reporting policy",
        "",
        "1. Main claim: use paired selected-split results and the 5% practical threshold.",
        "2. Split sensitivity: report time-series CV if the CV table exists; otherwise do not claim split robustness.",
        "3. Negative controls: report the multi-draw null distribution, not only one random graph.",
        "4. Disaggregation: report macro/scaled error, product win rate, and demand-regime behavior.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final-paper disaggregated error tables from focused-audit artifacts.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "final_paper" / "disaggregated_error")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.config.read_text(encoding="utf-8")

    settings = selected_lags()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "disaggregated": out_dir / "disaggregated_error_summary.csv",
        "seed_disaggregated": out_dir / "disaggregated_error_seed_level.csv",
        "product": out_dir / "per_product_mae.csv",
        "regime": out_dir / "regime_error_summary.csv",
        "threshold": out_dir / "threshold_sensitivity.csv",
        "report": out_dir / "disaggregated_error_report.md",
        "manifest": out_dir / "run_manifest.json",
    }
    for path in paths.values():
        refuse_overwrite(path, args.force)

    predictions = load_predictions(MAIN_MODELS, settings)
    disagg, seed_disagg, product = disaggregated_metrics(predictions, settings)
    regime = regime_metrics(product, settings)
    threshold = threshold_sensitivity()
    null_distribution = optional_csv(out_dir.parent / "structural_specificity" / "null_distribution_summary.csv")
    cv_summary = optional_csv(OUT / "analysis" / "time_series_cv" / "time_series_cv_summary.csv")
    if not cv_summary.empty:
        selected = set(settings)
        cv_summary = cv_summary[
            cv_summary[["horizon", "lag_window"]].apply(
                lambda row: (int(row.horizon), int(row.lag_window)) in selected,
                axis=1,
            )
        ].copy()
    disagg.to_csv(paths["disaggregated"], index=False)
    seed_disagg.to_csv(paths["seed_disaggregated"], index=False)
    product.to_csv(paths["product"], index=False)
    regime.to_csv(paths["regime"], index=False)
    threshold.to_csv(paths["threshold"], index=False)
    write_report(paths["report"], disagg, regime, threshold, null_distribution, cv_summary)
    write_json(
        paths["manifest"],
        {
            "config_path": str(args.config),
            "settings": [{"horizon": h, "lag_window": l} for h, l in settings],
            "outputs": {key: str(value) for key, value in paths.items()},
            "optional_inputs_found": {
                "structural_specificity_controls": not null_distribution.empty,
                "time_series_cv": not cv_summary.empty,
            },
        },
    )
    print(paths["report"])


if __name__ == "__main__":
    main()
