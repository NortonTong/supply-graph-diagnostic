from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from focused_audit.common import OUT, Config, config_path, write_json


MAIN_MODELS = [
    "persistence",
    "xgb_tabular",
    "xgb_static_graph",
    "xgb_neighbor_graph",
]

CONTROL_MODELS = [
    "xgb_control_random",
    "xgb_control_degree_preserving",
    "xgb_control_permuted",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required analysis artifact: {path}")
    return pd.read_csv(path)


def maybe_read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def parse_horizon_lag_seed(path: Path) -> tuple[int, int, int]:
    match = re.search(r"_h(?P<h>\d+)_l(?P<l>\d+)_seed(?P<s>\d+)$", path.stem)
    if not match:
        raise ValueError(f"Could not parse horizon/lag/seed from filename: {path.name}")
    return int(match.group("h")), int(match.group("l")), int(match.group("s"))


def load_selected_lags() -> pd.DataFrame:
    source = OUT / "tuning" / "selected_lag_windows.json"
    if not source.exists():
        raise FileNotFoundError(f"Missing lag-selection artifact: {source}")
    selected = json.loads(source.read_text(encoding="utf-8"))
    return pd.DataFrame(
        [
            {
                "horizon": int(horizon),
                "lag_window": int(payload["lag_window"]),
                "selection_validation_mae": float(payload["validation_mae"]),
                "selection_model": payload["selection_model"],
                "selection_seed": int(payload["seed"]),
            }
            for horizon, payload in selected.items()
        ]
    ).sort_values("horizon")


def build_main_results(metrics: pd.DataFrame, selected_lags: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_metrics = metrics.merge(selected_lags[["horizon", "lag_window"]], on=["horizon", "lag_window"], how="inner")
    selected_test = selected_metrics[(selected_metrics["split"] == "test") & (selected_metrics["model"].isin(MAIN_MODELS))].copy()
    selected_test = selected_test.sort_values(["horizon", "model", "seed"])
    seed_level = selected_test.copy()
    summary = (
        selected_test.groupby(["horizon", "lag_window", "model"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            delta_mae_mean=("delta_mae", "mean"),
            relative_improvement_mean=("relative_improvement", "mean"),
        )
        .sort_values(["horizon", "model"])
    )
    return seed_level, summary


def build_controls_summary(metrics: pd.DataFrame, selected_lags: pd.DataFrame) -> pd.DataFrame:
    controls = metrics.merge(selected_lags[["horizon", "lag_window"]], on=["horizon", "lag_window"], how="inner")
    controls = controls[(controls["split"] == "test") & (controls["model"].isin(CONTROL_MODELS))].copy()
    if controls.empty:
        return controls
    return (
        controls.groupby(["horizon", "lag_window", "model"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            mae_mean=("mae", "mean"),
            delta_mae_mean=("delta_mae", "mean"),
            relative_improvement_mean=("relative_improvement", "mean"),
        )
        .sort_values(["horizon", "model"])
    )


def load_bootstrap_rows(selected_lags: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for path in sorted((OUT / "analysis").glob("paired_bootstrap_*_seed*.csv")):
        frame = pd.read_csv(path)
        if not frame.empty:
            rows.append(frame)
    if not rows:
        return pd.DataFrame(
            columns=[
                "candidate",
                "horizon",
                "lag_window",
                "seed",
                "delta_mae",
                "ci_low",
                "ci_high",
                "relative_improvement",
                "probability_better",
                "supported",
            ]
        )
    combined = pd.concat(rows, ignore_index=True)
    return combined.merge(selected_lags[["horizon", "lag_window"]], on=["horizon", "lag_window"], how="inner")


def build_bootstrap_summary(bootstrap: pd.DataFrame) -> pd.DataFrame:
    if bootstrap.empty:
        return bootstrap
    return (
        bootstrap.groupby(["candidate", "horizon", "lag_window"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            delta_mae_mean=("delta_mae", "mean"),
            ci_low_mean=("ci_low", "mean"),
            ci_high_mean=("ci_high", "mean"),
            relative_improvement_mean=("relative_improvement", "mean"),
            probability_better_mean=("probability_better", "mean"),
            supported_all=("supported", "all"),
            supported_any=("supported", "any"),
        )
        .sort_values(["horizon", "candidate"])
    )


def build_xai_summary(selected_lags: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    shap_rows: list[pd.DataFrame] = []
    for path in sorted((OUT / "analysis").glob("shap_groups_h*_l*_seed*.csv")):
        frame = pd.read_csv(path)
        if not frame.empty:
            shap_rows.append(frame)
    shap = pd.concat(shap_rows, ignore_index=True) if shap_rows else pd.DataFrame()
    if not shap.empty:
        shap = shap.merge(selected_lags[["horizon", "lag_window"]], on=["horizon", "lag_window"], how="inner")
        shap = (
            shap.groupby(["horizon", "lag_window", "feature_group"], as_index=False)
            .agg(seeds=("seed", "nunique"), mean_abs_shap_mean=("mean_abs_shap", "mean"))
            .sort_values(["horizon", "mean_abs_shap_mean"], ascending=[True, False])
        )

    ablation_rows: list[pd.DataFrame] = []
    for path in sorted((OUT / "analysis").glob("graph_ablation_h*_l*_seed*.csv")):
        frame = pd.read_csv(path)
        if not frame.empty:
            horizon, lag_window, seed = parse_horizon_lag_seed(path)
            frame["horizon"] = horizon
            frame["lag_window"] = lag_window
            frame["seed"] = seed
            ablation_rows.append(frame)
    ablation = pd.concat(ablation_rows, ignore_index=True) if ablation_rows else pd.DataFrame()
    if not ablation.empty:
        ablation = ablation.merge(selected_lags[["horizon", "lag_window"]], on=["horizon", "lag_window"], how="inner")
        ablation = (
            ablation.groupby(["horizon", "lag_window", "feature_group"], as_index=False)
            .agg(
                seeds=("seed", "nunique"),
                baseline_mae_mean=("baseline_mae", "mean"),
                permutation_mae_increase_mean=("permutation_mae_increase", "mean"),
                missing_ablation_mae_increase_mean=("missing_ablation_mae_increase", "mean"),
            )
            .sort_values(["horizon", "feature_group"])
        )

    return shap, ablation


def build_research_question_summary(
    config: Config,
    main_summary: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    controls_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for horizon in sorted(main_summary["horizon"].unique()):
        horizon_main = main_summary[main_summary["horizon"] == horizon].set_index("model")
        tabular = horizon_main.loc["xgb_tabular"]
        for candidate in ("xgb_static_graph", "xgb_neighbor_graph"):
            candidate_row = horizon_main.loc[candidate]
            bootstrap_row = bootstrap_summary[
                (bootstrap_summary["candidate"] == candidate)
                & (bootstrap_summary["horizon"] == horizon)
            ]
            control_random = controls_summary[
                (controls_summary["model"] == "xgb_control_random")
                & (controls_summary["horizon"] == horizon)
            ]
            control_degree = controls_summary[
                (controls_summary["model"] == "xgb_control_degree_preserving")
                & (controls_summary["horizon"] == horizon)
            ]
            control_permuted = controls_summary[
                (controls_summary["model"] == "xgb_control_permuted")
                & (controls_summary["horizon"] == horizon)
            ]
            supported = False
            ci_low = None
            ci_high = None
            probability_better = None
            if not bootstrap_row.empty:
                supported = bool(bootstrap_row.iloc[0]["supported_all"])
                ci_low = float(bootstrap_row.iloc[0]["ci_low_mean"])
                ci_high = float(bootstrap_row.iloc[0]["ci_high_mean"])
                probability_better = float(bootstrap_row.iloc[0]["probability_better_mean"])
            rows.append(
                {
                    "horizon": int(horizon),
                    "candidate": candidate,
                    "tabular_mae_mean": float(tabular["mae_mean"]),
                    "candidate_mae_mean": float(candidate_row["mae_mean"]),
                    "delta_mae_mean": float(candidate_row["delta_mae_mean"]),
                    "relative_improvement_mean": float(candidate_row["relative_improvement_mean"]),
                    "bootstrap_ci_low_mean": ci_low,
                    "bootstrap_ci_high_mean": ci_high,
                    "bootstrap_probability_better_mean": probability_better,
                    "meets_practical_threshold": float(candidate_row["relative_improvement_mean"]) >= config.practical_improvement,
                    "supported_by_bootstrap": supported,
                    "random_control_delta_mae_mean": None if control_random.empty else float(control_random.iloc[0]["delta_mae_mean"]),
                    "degree_preserving_control_delta_mae_mean": None if control_degree.empty else float(control_degree.iloc[0]["delta_mae_mean"]),
                    "permuted_control_delta_mae_mean": None if control_permuted.empty else float(control_permuted.iloc[0]["delta_mae_mean"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["horizon", "candidate"])


def write_markdown_summary(
    destination: Path,
    selected_lags: pd.DataFrame,
    rq_summary: pd.DataFrame,
    shap_summary: pd.DataFrame,
    ablation_summary: pd.DataFrame,
) -> None:
    lines = [
        "# Focused Audit Paper Summary",
        "",
        "This file summarizes the main paper-level evidence for the focused graph-signal audit.",
        "",
        "## Selected lag windows",
        "",
    ]
    for row in selected_lags.sort_values("horizon").itertuples(index=False):
        lines.append(
            f"- Horizon {row.horizon}: selected lag window L={row.lag_window} using {row.selection_model} "
            f"(validation MAE={row.selection_validation_mae:.4f}, seed={row.selection_seed})"
        )
    lines.extend(["", "## Research-question answer", ""])
    for row in rq_summary.itertuples(index=False):
        verdict = "supported" if row.supported_by_bootstrap and row.meets_practical_threshold else "not supported"
        ci_text = "n/a" if pd.isna(row.bootstrap_ci_low_mean) else f"[{row.bootstrap_ci_low_mean:.4f}, {row.bootstrap_ci_high_mean:.4f}]"
        prob_text = "n/a" if pd.isna(row.bootstrap_probability_better_mean) else f"{row.bootstrap_probability_better_mean:.4f}"
        lines.append(
            f"- Horizon {row.horizon}, {row.candidate}: test MAE {row.candidate_mae_mean:.4f} vs tabular {row.tabular_mae_mean:.4f}; "
            f"ΔMAE={row.delta_mae_mean:.4f}, relative improvement={row.relative_improvement_mean:.4%}, "
            f"bootstrap 95% CI={ci_text}, P(candidate better)={prob_text}, verdict={verdict}."
        )
    if not shap_summary.empty:
        lines.extend(["", "## Explainability snapshot", ""])
        for horizon in sorted(shap_summary["horizon"].unique()):
            top = shap_summary[shap_summary["horizon"] == horizon].sort_values("mean_abs_shap_mean", ascending=False).head(3)
            summary = ", ".join(f"{row.feature_group} ({row.mean_abs_shap_mean:.4f})" for row in top.itertuples(index=False))
            lines.append(f"- Horizon {horizon}: top grouped SHAP contributions are {summary}.")
    if not ablation_summary.empty:
        lines.extend(["", "## Graph ablation snapshot", ""])
        for horizon in sorted(ablation_summary["horizon"].unique()):
            subset = ablation_summary[ablation_summary["horizon"] == horizon]
            summary = ", ".join(
                f"{row.feature_group} perm +{row.permutation_mae_increase_mean:.4f}, drop +{row.missing_ablation_mae_increase_mean:.4f}"
                for row in subset.itertuples(index=False)
            )
            lines.append(f"- Horizon {horizon}: {summary}.")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    metrics = read_csv(OUT / "analysis" / "model_metrics.csv")
    selected_lags = load_selected_lags()

    paper = OUT / "paper_outputs"
    paper.mkdir(parents=True, exist_ok=True)

    seed_level, main_summary = build_main_results(metrics, selected_lags)
    controls_summary = build_controls_summary(metrics, selected_lags)
    bootstrap = load_bootstrap_rows(selected_lags)
    bootstrap_summary = build_bootstrap_summary(bootstrap)
    shap_summary, ablation_summary = build_xai_summary(selected_lags)
    rq_summary = build_research_question_summary(config, main_summary, bootstrap_summary, controls_summary)

    selected_lags.to_csv(paper / "selected_lag_windows.csv", index=False)
    seed_level.to_csv(paper / "main_results_seed_level.csv", index=False)
    main_summary.to_csv(paper / "main_results_summary.csv", index=False)
    bootstrap_summary.to_csv(paper / "bootstrap_summary.csv", index=False)
    controls_summary.to_csv(paper / "controls_summary.csv", index=False)
    shap_summary.to_csv(paper / "xai_shap_summary.csv", index=False)
    ablation_summary.to_csv(paper / "xai_ablation_summary.csv", index=False)
    rq_summary.to_csv(paper / "rq1_summary.csv", index=False)

    write_json(
        paper / "paper_summary_manifest.json",
        {
            "config_path": str(args.config),
            "selected_lag_windows_rows": int(len(selected_lags)),
            "main_results_seed_level_rows": int(len(seed_level)),
            "main_results_summary_rows": int(len(main_summary)),
            "bootstrap_summary_rows": int(len(bootstrap_summary)),
            "controls_summary_rows": int(len(controls_summary)),
            "xai_shap_summary_rows": int(len(shap_summary)),
            "xai_ablation_summary_rows": int(len(ablation_summary)),
            "rq1_summary_rows": int(len(rq_summary)),
        },
    )
    write_markdown_summary(paper / "final_paper_summary.md", selected_lags, rq_summary, shap_summary, ablation_summary)
    print((paper / "final_paper_summary.md").as_posix())


if __name__ == "__main__":
    main()
