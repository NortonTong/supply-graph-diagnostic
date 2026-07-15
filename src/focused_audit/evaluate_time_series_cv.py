from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.common import OUT, config_path, refuse_overwrite


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def load_metrics() -> pd.DataFrame:
    paths = sorted((OUT / "time_series_cv").glob("h*_l*_seed*/metrics.csv"))
    if not paths:
        raise FileNotFoundError(f"No time-series CV metrics found under {OUT / 'time_series_cv'}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["metrics_path"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def add_tabular_delta(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["horizon", "lag_window", "seed", "fold"]
    tabular = metrics[metrics["model"] == "xgb_tabular"][keys + ["mae", "rmse"]].rename(
        columns={"mae": "tabular_mae", "rmse": "tabular_rmse"}
    )
    out = metrics.merge(tabular, on=keys, how="left")
    if out["tabular_mae"].isna().any():
        missing = out[out["tabular_mae"].isna()][keys].drop_duplicates()
        raise ValueError("Missing tabular fold rows:\n" + missing.to_string(index=False))
    out["delta_mae"] = out["mae"] - out["tabular_mae"]
    out["relative_improvement"] = -out["delta_mae"] / out["tabular_mae"].replace(0, np.nan)
    out["beats_tabular"] = out["delta_mae"] < 0
    return out


def write_report(path: Path, metrics: pd.DataFrame, summary: pd.DataFrame) -> None:
    graph = metrics[metrics["model"] != "xgb_tabular"].copy()
    best = graph.sort_values(["delta_mae", "relative_improvement"], ascending=[True, False]).head(20)
    worst = graph.sort_values(["delta_mae", "relative_improvement"], ascending=[False, True]).head(20)
    lines = [
        "# Time-series cross-validation audit report",
        "",
        "This diagnostic checks whether graph-vs-tabular conclusions are sensitive to the single chronological split.",
        "",
        "`delta_mae = MAE(candidate) - MAE(tabular)`. Negative values favor the graph candidate.",
        "",
        "## Summary by model and setting",
        "",
        markdown_table(
            summary[
                [
                    "model",
                    "horizon",
                    "lag_window",
                    "seeds",
                    "folds",
                    "mae_mean",
                    "tabular_mae_mean",
                    "delta_mae_mean",
                    "relative_improvement_mean",
                    "beats_tabular_rate",
                ]
            ].sort_values(["delta_mae_mean", "relative_improvement_mean"], ascending=[True, False])
        ),
        "",
        "## Best graph fold rows",
        "",
        markdown_table(
            best[
                [
                    "model",
                    "horizon",
                    "lag_window",
                    "seed",
                    "fold",
                    "mae",
                    "tabular_mae",
                    "delta_mae",
                    "relative_improvement",
                    "test_start",
                    "test_end",
                ]
            ]
        ),
        "",
        "## Worst graph fold rows",
        "",
        markdown_table(
            worst[
                [
                    "model",
                    "horizon",
                    "lag_window",
                    "seed",
                    "fold",
                    "mae",
                    "tabular_mae",
                    "delta_mae",
                    "relative_improvement",
                    "test_start",
                    "test_end",
                ]
            ]
        ),
        "",
        "Interpretation note: this is a split-sensitivity diagnostic. A graph claim is stronger only if gains are consistent across folds, not just strong in one block.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate time-series CV metrics for the focused audit.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.config.read_text(encoding="utf-8")

    out_dir = OUT / "analysis" / "time_series_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "time_series_cv_metrics.csv"
    summary_path = out_dir / "time_series_cv_summary.csv"
    report_path = out_dir / "time_series_cv_report.md"
    for path in (metrics_path, summary_path, report_path):
        refuse_overwrite(path, args.force)

    metrics = add_tabular_delta(load_metrics())
    summary = (
        metrics.groupby(["model", "horizon", "lag_window"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            folds=("fold", "nunique"),
            rows=("mae", "size"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            tabular_mae_mean=("tabular_mae", "mean"),
            delta_mae_mean=("delta_mae", "mean"),
            delta_mae_std=("delta_mae", "std"),
            relative_improvement_mean=("relative_improvement", "mean"),
            relative_improvement_std=("relative_improvement", "std"),
            beats_tabular_rate=("beats_tabular", "mean"),
            observations_mean=("observations", "mean"),
        )
        .sort_values(["horizon", "lag_window", "model"])
    )
    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    write_report(report_path, metrics, summary)
    print(report_path)


if __name__ == "__main__":
    main()
