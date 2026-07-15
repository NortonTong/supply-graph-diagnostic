from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.common import OUT, ROOT


DEFAULT_SETTINGS = [(7, 30), (14, 30), (30, 7)]
DEFAULT_SEEDS = [0, 1, 2]
GRAPH_CANDIDATES = ["xgb_static_graph", "xgb_neighbor_graph"]
KEY_COLUMNS = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split", "seed"]
FEATURE_GROUP_ORDER = ["own_history", "neighbor_graph", "metadata", "static_graph", "calendar"]
RELATION_ORDER = ["group", "sub_group", "plant", "storage_location"]
TASK_CHOICES = [
    "dataset_graph_summary",
    "incremental_utility",
    "split_sensitivity",
    "feature_utilization",
    "figures",
]


def parse_settings(value: str) -> list[tuple[int, int]]:
    settings: list[tuple[int, int]] = []
    for item in value.split(","):
        h, lag = item.split(":")
        settings.append((int(h), int(lag)))
    return settings


def parse_int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_path(audit_root: Path, model: str, horizon: int, lag_window: int, seed: int) -> Path:
    return audit_root / "predictions" / model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"


def model_path(audit_root: Path, model: str, horizon: int, lag_window: int, seed: int) -> Path:
    return audit_root / "models" / model / f"h{horizon}_l{lag_window}_seed{seed}" / "model.json"


def feature_path(audit_root: Path, horizon: int, lag_window: int) -> Path:
    return audit_root / "features" / f"features_h{horizon}_l{lag_window}.parquet"


def manifest_path(audit_root: Path, horizon: int, lag_window: int) -> Path:
    return audit_root / "features" / f"features_h{horizon}_l{lag_window}.manifest.json"


def columns_for(manifest: dict, model: str) -> list[str]:
    groups = manifest["feature_groups"]
    columns = groups["own_history"] + groups["calendar"] + groups["metadata"]
    if model in {"xgb_static_graph", "xgb_neighbor_graph"} or model.startswith("xgb_control_"):
        columns += groups["static_graph"]
    if model == "xgb_neighbor_graph" or model.startswith("xgb_control_"):
        columns += groups["neighbor_graph"]
    return columns


def matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        suffix = "..." if len(missing) > 10 else ""
        raise KeyError(f"Missing feature columns: {missing[:10]}{suffix}")
    return frame[columns].astype(float)


def load_test_predictions(audit_root: Path, model: str, horizon: int, lag_window: int, seed: int) -> pd.DataFrame:
    path = prediction_path(audit_root, model, horizon, lag_window, seed)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_parquet(path)
    frame = frame[frame["split"] == "test"].copy()
    frame["forecast_origin"] = pd.to_datetime(frame["forecast_origin"])
    frame["target_date"] = pd.to_datetime(frame["target_date"])
    return frame


def date_block_bootstrap(delta_by_date: pd.DataFrame, reps: int, block_length: int, seed: int) -> np.ndarray:
    ordered = delta_by_date.sort_values("target_date").reset_index(drop=True)
    sums = ordered["delta_sum"].to_numpy(dtype=float)
    counts = ordered["delta_count"].to_numpy(dtype=float)
    n_dates = len(ordered)
    if n_dates == 0:
        raise ValueError("No target dates available for bootstrap")
    blocks_per_draw = int(math.ceil(n_dates / block_length))
    rng = np.random.default_rng(seed)
    draws = np.empty(reps, dtype=float)
    offsets = np.arange(block_length)
    for draw_id in range(reps):
        starts = rng.integers(0, n_dates, size=blocks_per_draw)
        indices = np.concatenate([(start + offsets) % n_dates for start in starts])[:n_dates]
        draws[draw_id] = sums[indices].sum() / counts[indices].sum()
    return draws


def compute_date_block_bootstrap(
    audit_root: Path,
    results_dir: Path,
    settings: list[tuple[int, int]],
    seeds: list[int],
    reps: int,
    block_length: int,
    prefix: str,
) -> pd.DataFrame:
    rows = []
    seed_rows = []
    for horizon, lag_window in settings:
        for candidate in GRAPH_CANDIDATES:
            paired_seed_frames = []
            for seed in seeds:
                base = load_test_predictions(audit_root, "xgb_tabular", horizon, lag_window, seed)
                cand = load_test_predictions(audit_root, candidate, horizon, lag_window, seed)
                base_cols = KEY_COLUMNS + ["y_true", "y_pred"]
                cand_cols = KEY_COLUMNS + ["y_pred"]
                paired = base[base_cols].merge(
                    cand[cand_cols],
                    on=KEY_COLUMNS,
                    validate="one_to_one",
                    suffixes=("_base", "_candidate"),
                )
                paired["base_abs_error"] = (paired["y_true"] - paired["y_pred_base"]).abs()
                paired["candidate_abs_error"] = (paired["y_true"] - paired["y_pred_candidate"]).abs()
                paired["error_delta"] = paired["candidate_abs_error"] - paired["base_abs_error"]
                seed_rows.append(
                    {
                        "horizon": horizon,
                        "lag_window": lag_window,
                        "candidate": candidate,
                        "seed": seed,
                        "rows": len(paired),
                        "tabular_mae": paired["base_abs_error"].mean(),
                        "candidate_mae": paired["candidate_abs_error"].mean(),
                        "delta_mae": paired["error_delta"].mean(),
                    }
                )
                paired_seed_frames.append(
                    paired[["target_date", "node_id", "base_abs_error", "candidate_abs_error", "error_delta"]]
                )

            all_seed_rows = pd.concat(paired_seed_frames, ignore_index=True)
            cell = (
                all_seed_rows.groupby(["target_date", "node_id"], as_index=False)
                .agg(
                    base_abs_error=("base_abs_error", "mean"),
                    candidate_abs_error=("candidate_abs_error", "mean"),
                    error_delta=("error_delta", "mean"),
                )
            )
            by_date = (
                cell.groupby("target_date", as_index=False)
                .agg(delta_sum=("error_delta", "sum"), delta_count=("error_delta", "size"))
            )
            draws = date_block_bootstrap(
                by_date,
                reps=reps,
                block_length=block_length,
                seed=20260715 + horizon * 1000 + lag_window * 10 + (0 if candidate == "xgb_static_graph" else 1),
            )
            tabular_mae = cell["base_abs_error"].mean()
            candidate_mae = cell["candidate_abs_error"].mean()
            delta_mae = cell["error_delta"].mean()
            relative_gain = -delta_mae / tabular_mae if tabular_mae else np.nan
            ci_low, ci_high = np.quantile(draws, [0.025, 0.975])
            rows.append(
                {
                    "horizon": horizon,
                    "lag_window": lag_window,
                    "candidate": candidate,
                    "target_dates": by_date["target_date"].nunique(),
                    "products": cell["node_id"].nunique(),
                    "paired_product_dates": len(cell),
                    "seeds_averaged": len(seeds),
                    "tabular_mae": tabular_mae,
                    "candidate_mae": candidate_mae,
                    "delta_mae": delta_mae,
                    "relative_gain_pct": 100.0 * relative_gain,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "probability_better": float((draws < 0).mean()),
                    "ci_below_zero": bool(ci_high < 0),
                    "gain_ge_2pct": bool(relative_gain >= 0.02),
                    "gain_ge_5pct": bool(relative_gain >= 0.05),
                    "gain_ge_10pct": bool(relative_gain >= 0.10),
                    "bootstrap_reps": reps,
                    "bootstrap_block_target_dates": block_length,
                }
            )

    out = pd.DataFrame(rows).sort_values(["horizon", "candidate"])
    seed_out = pd.DataFrame(seed_rows).sort_values(["horizon", "lag_window", "candidate", "seed"])
    out.to_csv(results_dir / f"{prefix}_date_block_bootstrap_summary.csv", index=False)
    seed_out.to_csv(results_dir / f"{prefix}_date_block_bootstrap_seed_level.csv", index=False)
    return out


def compute_fold_level_stability(
    audit_root: Path,
    results_dir: Path,
    settings: list[tuple[int, int]],
    prefix: str,
) -> pd.DataFrame:
    metrics_path = audit_root / "analysis" / "time_series_cv" / "time_series_cv_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(metrics_path)
    metrics = pd.read_csv(metrics_path)
    selected = pd.DataFrame(settings, columns=["horizon", "lag_window"])
    metrics = metrics.merge(selected, on=["horizon", "lag_window"], how="inner")
    metrics = metrics[metrics["model"].isin(GRAPH_CANDIDATES)].copy()

    fold_level = (
        metrics.groupby(["horizon", "lag_window", "model", "fold"], as_index=False)
        .agg(
            candidate_mae=("mae", "mean"),
            tabular_mae=("tabular_mae", "mean"),
            delta_mae=("delta_mae", "mean"),
            seed_delta_sd=("delta_mae", "std"),
            test_start=("test_start", "first"),
            test_end=("test_end", "first"),
            seeds=("seed", "nunique"),
        )
        .sort_values(["horizon", "lag_window", "model", "fold"])
    )
    fold_level["relative_gain_pct"] = -100.0 * fold_level["delta_mae"] / fold_level["tabular_mae"]
    fold_level.to_csv(results_dir / f"{prefix}_split_stability_fold_level_long.csv", index=False)

    rows = []
    for keys, group in fold_level.groupby(["horizon", "lag_window", "model"]):
        horizon, lag_window, model = keys
        fold_values = group.sort_values("fold")["delta_mae"].to_list()
        row = {
            "horizon": horizon,
            "lag_window": lag_window,
            "candidate": model,
            "folds": len(fold_values),
            "delta_mae_mean": np.mean(fold_values),
            "delta_mae_sd_across_folds": np.std(fold_values, ddof=1) if len(fold_values) > 1 else 0.0,
            "fold_win_count": int((group["delta_mae"] < 0).sum()),
            "fold_win_total": len(fold_values),
            "candidate_mae_mean": group["candidate_mae"].mean(),
            "tabular_mae_mean": group["tabular_mae"].mean(),
            "relative_gain_pct_mean": group["relative_gain_pct"].mean(),
            "seed_delta_sd_mean": group["seed_delta_sd"].mean(),
        }
        for _, fold_row in group.sort_values("fold").iterrows():
            fold_id = int(fold_row["fold"])
            row[f"fold{fold_id}_delta_mae"] = fold_row["delta_mae"]
            row[f"fold{fold_id}_test_range"] = f"{fold_row['test_start']}--{fold_row['test_end']}"
        rows.append(row)

    summary = pd.DataFrame(rows).sort_values(["horizon", "candidate"])
    summary.to_csv(results_dir / f"{prefix}_split_stability_fold_level_summary.csv", index=False)
    return summary


def compute_dataset_and_graph_summary(
    audit_root: Path,
    results_dir: Path,
    settings: list[tuple[int, int]],
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel_path = audit_root / "preprocessed" / "panel.parquet"
    edge_path = audit_root / "graph" / "projected_edges.parquet"
    raw_ledger_path = audit_root / "ledgers" / "raw_data.json"
    if not panel_path.exists():
        raise FileNotFoundError(panel_path)
    if not edge_path.exists():
        raise FileNotFoundError(edge_path)

    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    demand = panel["sales_order"].astype(float)
    product_zero = panel.groupby("node_id")["sales_order"].apply(lambda series: float((series == 0).mean()))
    ledger = read_json(raw_ledger_path) if raw_ledger_path.exists() else {}

    temporal_rows = [
        ("target", "daily product-level sales_order"),
        ("date_range", f"{panel['date'].min().date()}--{panel['date'].max().date()}"),
        ("dates", int(panel["date"].nunique())),
        ("retained_products", int(panel["node_id"].nunique())),
        ("panel_rows", int(len(panel))),
        ("temporal_products_raw", ledger.get("temporal_products", "")),
        ("metadata_products_raw", ledger.get("metadata_products", "")),
        ("excluded_temporal_only", ", ".join(ledger.get("excluded_temporal_only", []))),
        ("overall_zero_demand_rate_pct", 100.0 * float((demand == 0).mean())),
        ("mean_demand", float(demand.mean())),
        ("median_demand", float(demand.median())),
        ("p90_demand", float(demand.quantile(0.90))),
        ("p95_demand", float(demand.quantile(0.95))),
        ("max_demand", float(demand.max())),
        ("product_zero_rate_min_pct", 100.0 * float(product_zero.min())),
        ("product_zero_rate_max_pct", 100.0 * float(product_zero.max())),
    ]
    temporal_summary = pd.DataFrame(temporal_rows, columns=["metric", "value"])
    temporal_summary.to_csv(results_dir / f"{prefix}_dataset_temporal_summary.csv", index=False)

    forecast_rows = []
    for horizon, lag_window in settings:
        frame = pd.read_parquet(feature_path(audit_root, horizon, lag_window))
        frame["target_date"] = pd.to_datetime(frame["target_date"])
        row = {
            "horizon": horizon,
            "lag_window": lag_window,
            "forecast_rows_total": int(len(frame)),
            "target_date_start": str(frame["target_date"].min().date()),
            "target_date_end": str(frame["target_date"].max().date()),
        }
        for split in ["train", "val", "test"]:
            part = frame[frame["split"] == split]
            row[f"{split}_rows"] = int(len(part))
            row[f"{split}_target_dates"] = int(part["target_date"].nunique())
            row[f"{split}_target_range"] = (
                f"{part['target_date'].min().date()}--{part['target_date'].max().date()}" if len(part) else ""
            )
        forecast_rows.append(row)
    forecast_summary = pd.DataFrame(forecast_rows)
    forecast_summary.to_csv(results_dir / f"{prefix}_forecast_row_summary.csv", index=False)

    edges = pd.read_parquet(edge_path)
    nodes = sorted(set(edges["source"]).union(set(edges["target"])))
    n_nodes = len(nodes)
    n_pairs = len(edges)
    relation_long = edges.assign(relation=edges["relations"].str.split("|")).explode("relation")
    relation_counts = relation_long["relation"].value_counts().to_dict()
    relation_edges = int(relation_long.shape[0])
    density = n_pairs / (n_nodes * (n_nodes - 1) / 2.0) if n_nodes > 1 else np.nan
    degree_counts = pd.concat([edges["source"], edges["target"]]).value_counts()

    try:
        import networkx as nx

        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for edge in edges.itertuples(index=False):
            graph.add_edge(edge.source, edge.target, weight=edge.weight)
        components = nx.number_connected_components(graph)
    except Exception:
        components = ""

    graph_rows = [
        ("nodes", n_nodes),
        ("unique_product_pairs", n_pairs),
        ("relation_labeled_edges", relation_edges),
        ("average_degree", float(2 * n_pairs / n_nodes)),
        ("density", float(density)),
        ("connected_components", components),
        ("degree_min", int(degree_counts.min())),
        ("degree_max", int(degree_counts.max())),
    ]
    for relation in RELATION_ORDER:
        graph_rows.append((f"edges_{relation}", int(relation_counts.get(relation, 0))))
    graph_summary = pd.DataFrame(graph_rows, columns=["metric", "value"])
    graph_summary.to_csv(results_dir / f"{prefix}_graph_summary.csv", index=False)
    return temporal_summary, forecast_summary, graph_summary


def within_date_permute(frame: pd.DataFrame, features: list[str], rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    grouped_indices = out.groupby("target_date", sort=False).indices
    for feature in features:
        values = out[feature].to_numpy(copy=True)
        for indices in grouped_indices.values():
            idx = np.asarray(indices)
            values[idx] = rng.permutation(values[idx])
        out[feature] = values
    return out


def compute_xai_usage(
    audit_root: Path,
    results_dir: Path,
    settings: list[tuple[int, int]],
    seeds: list[int],
    shap_sample: int,
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        import shap
        from sklearn.metrics import mean_absolute_error
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError(
            "XAI diagnostics require shap, sklearn, and xgboost. "
            "Use the local .audit_deps directory in PYTHONPATH."
        ) from exc

    shap_rows = []
    perturb_rows = []
    for horizon, lag_window in settings:
        frame = pd.read_parquet(feature_path(audit_root, horizon, lag_window))
        frame["target_date"] = pd.to_datetime(frame["target_date"])
        manifest = read_json(manifest_path(audit_root, horizon, lag_window))
        cols = columns_for(manifest, "xgb_neighbor_graph")
        test = frame[frame["split"] == "test"].copy()
        for seed in seeds:
            path = model_path(audit_root, "xgb_neighbor_graph", horizon, lag_window, seed)
            if not path.exists():
                raise FileNotFoundError(path)
            model = XGBRegressor()
            model.load_model(path)

            sample_n = min(shap_sample, len(test))
            sample = test.sample(n=sample_n, random_state=seed) if sample_n < len(test) else test
            shap_values = shap.TreeExplainer(model).shap_values(matrix(sample, cols))
            shap_values = np.asarray(shap_values)
            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 0]
            abs_values = np.abs(shap_values)
            total_abs = float(abs_values.sum())
            for group in FEATURE_GROUP_ORDER:
                features = [feature for feature in manifest["feature_groups"].get(group, []) if feature in cols]
                indices = [cols.index(feature) for feature in features]
                group_abs = float(abs_values[:, indices].sum()) if indices else 0.0
                shap_rows.append(
                    {
                        "horizon": horizon,
                        "lag_window": lag_window,
                        "seed": seed,
                        "feature_group": group,
                        "features": len(features),
                        "mean_abs_shap": group_abs / len(sample),
                        "shap_share_pct": 100.0 * group_abs / total_abs if total_abs else np.nan,
                        "sample_rows": len(sample),
                    }
                )

            base_pred = np.maximum(model.predict(matrix(test, cols)), 0.0)
            base_mae = float(mean_absolute_error(test["target"], base_pred))
            for group in ["static_graph", "neighbor_graph"]:
                features = [feature for feature in manifest["feature_groups"].get(group, []) if feature in cols]
                rng = np.random.default_rng(9100 + horizon * 100 + lag_window * 10 + seed + len(group))
                perturbed = within_date_permute(test, features, rng)
                pred = np.maximum(model.predict(matrix(perturbed, cols)), 0.0)
                pmae = float(mean_absolute_error(test["target"], pred))
                perturb_rows.append(
                    {
                        "horizon": horizon,
                        "lag_window": lag_window,
                        "seed": seed,
                        "feature_group": group,
                        "features": len(features),
                        "baseline_mae": base_mae,
                        "within_date_permutation_mae": pmae,
                        "within_date_permutation_mae_increase": pmae - base_mae,
                    }
                )

    shap_seed = pd.DataFrame(shap_rows)
    perturb_seed = pd.DataFrame(perturb_rows)
    shap_summary = (
        shap_seed.groupby(["horizon", "lag_window", "feature_group"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            features=("features", "first"),
            mean_abs_shap_mean=("mean_abs_shap", "mean"),
            mean_abs_shap_sd=("mean_abs_shap", "std"),
            shap_share_pct_mean=("shap_share_pct", "mean"),
            shap_share_pct_sd=("shap_share_pct", "std"),
            sample_rows=("sample_rows", "min"),
        )
        .sort_values(["horizon", "lag_window", "shap_share_pct_mean"], ascending=[True, True, False])
    )
    perturb_summary = (
        perturb_seed.groupby(["horizon", "lag_window", "feature_group"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            features=("features", "first"),
            baseline_mae_mean=("baseline_mae", "mean"),
            within_date_permutation_mae_increase_mean=("within_date_permutation_mae_increase", "mean"),
            within_date_permutation_mae_increase_sd=("within_date_permutation_mae_increase", "std"),
        )
        .sort_values(["horizon", "lag_window", "feature_group"])
    )
    shap_seed.to_csv(results_dir / f"{prefix}_xai_shap_seed_level.csv", index=False)
    shap_summary.to_csv(results_dir / f"{prefix}_xai_shap_seed_aggregated.csv", index=False)
    perturb_seed.to_csv(results_dir / f"{prefix}_xai_within_date_permutation_seed_level.csv", index=False)
    perturb_summary.to_csv(results_dir / f"{prefix}_xai_within_date_permutation_aggregated.csv", index=False)
    return shap_summary, perturb_summary


def make_usage_figure(
    figures_dir: Path,
    shap_summary: pd.DataFrame,
    perturb_summary: pd.DataFrame,
    settings: list[tuple[int, int]],
    prefix: str,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    labels = [f"H={h}, L={lag}" for h, lag in settings]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    pivot = shap_summary.pivot_table(
        index=["horizon", "lag_window"], columns="feature_group", values="shap_share_pct_mean", fill_value=0.0
    ).reindex(settings)
    colors = {
        "own_history": "#4C78A8",
        "neighbor_graph": "#F58518",
        "metadata": "#54A24B",
        "static_graph": "#B279A2",
        "calendar": "#9D755D",
    }
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for group in FEATURE_GROUP_ORDER:
        values = pivot[group].to_numpy() if group in pivot else np.zeros(len(pivot))
        axes[0].bar(x, values, bottom=bottom, label=group.replace("_", " "), color=colors.get(group))
        bottom += values
    axes[0].set_xticks(x, labels, rotation=25, ha="right")
    axes[0].set_ylabel("SHAP share (%)")
    axes[0].set_title("A. Feature utilization")
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=7, loc="upper right")

    p = perturb_summary.copy()
    groups = ["static_graph", "neighbor_graph"]
    width = 0.35
    for offset, group in enumerate(groups):
        part = p[p["feature_group"] == group].set_index(["horizon", "lag_window"]).reindex(settings)
        axes[1].bar(
            x + (offset - 0.5) * width,
            part["within_date_permutation_mae_increase_mean"].to_numpy(),
            width=width,
            yerr=part["within_date_permutation_mae_increase_sd"].fillna(0).to_numpy(),
            capsize=3,
            label=group.replace("_", " "),
            color=colors.get(group),
        )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, labels, rotation=25, ha="right")
    axes[1].set_ylabel("MAE increase")
    axes[1].set_title("B. Within-date perturbation")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_usage_diagnostics_combined.pdf", bbox_inches="tight")
    fig.savefig(figures_dir / f"{prefix}_usage_diagnostics_combined.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_null_distribution_figure(source_root: Path, figures_dir: Path, prefix: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    null_path = source_root / "results" / "final_paper" / "structural_specificity" / "null_draw_summary.csv"
    if not null_path.exists():
        return
    nulls = pd.read_csv(null_path)
    kinds = ["degree_preserving", "permuted", "random"]
    settings = [(7, 30), (14, 30), (30, 7)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, (horizon, lag_window) in zip(axes, settings):
        part = nulls[(nulls["horizon"] == horizon) & (nulls["lag_window"] == lag_window)]
        data = [part[part["kind"] == kind]["delta_mae"].to_numpy() for kind in kinds]
        ax.boxplot(data, labels=[kind.replace("_", "\n") for kind in kinds], widths=0.55, showfliers=True)
        real = part["real_neighbor_delta_mae"].dropna().iloc[0] if "real_neighbor_delta_mae" in part.columns else np.nan
        ax.axhline(0, color="black", linewidth=0.8)
        if not np.isnan(real):
            ax.axhline(real, color="#D62728", linewidth=1.5, linestyle="--", label="real graph")
        ax.set_title(f"H={horizon}, L={lag_window}")
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel(r"$\Delta$MAE vs. tabular")
    axes[-1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{prefix}_null_specificity_distribution.pdf", bbox_inches="tight")
    fig.savefig(figures_dir / f"{prefix}_null_specificity_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_run_manifest(
    results_dir: Path,
    prefix: str,
    args: argparse.Namespace,
    settings: list[tuple[int, int]],
    seeds: list[int],
) -> None:
    produced = sorted(path.name for path in results_dir.glob(f"{prefix}_*") if path.is_file())
    manifest = {
        "script": "focused_audit.final_paper_analysis",
        "audit_root": str(args.audit_root),
        "results_dir": str(args.results_dir),
        "figures_dir": str(args.figures_dir),
        "settings": settings,
        "seeds": seeds,
        "tasks": args.tasks,
        "bootstrap_reps": args.bootstrap_reps,
        "bootstrap_block_length": args.bootstrap_block,
        "produced_result_files": produced,
    }
    (results_dir / f"{prefix}_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Final-paper computations for the SG-24 three-level graph-signal audit."
    )
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--audit-root", type=Path, default=OUT)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "final_paper")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures" / "final_paper")
    parser.add_argument("--prefix", default="final_paper")
    parser.add_argument("--settings", default="7:30,14:30,30:7", help="Comma list of H:L pairs")
    parser.add_argument("--seeds", default="0,1,2", help="Comma list of model seeds")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=TASK_CHOICES,
        default=TASK_CHOICES,
        help="Final-paper experiment artifacts to generate.",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--bootstrap-block", type=int, default=7)
    parser.add_argument("--shap-sample", type=int, default=2000)
    args = parser.parse_args()

    args.source_root = args.source_root.resolve()
    args.audit_root = (args.source_root / args.audit_root).resolve() if not args.audit_root.is_absolute() else args.audit_root
    args.results_dir = (args.source_root / args.results_dir).resolve() if not args.results_dir.is_absolute() else args.results_dir
    args.figures_dir = (args.source_root / args.figures_dir).resolve() if not args.figures_dir.is_absolute() else args.figures_dir
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    settings = parse_settings(args.settings)
    seeds = parse_int_list(args.seeds)

    print(f"Writing final-paper CSVs to {args.results_dir}")
    if "incremental_utility" in args.tasks:
        bootstrap = compute_date_block_bootstrap(
            args.audit_root,
            args.results_dir,
            settings=settings,
            seeds=seeds,
            reps=args.bootstrap_reps,
            block_length=args.bootstrap_block,
            prefix=args.prefix,
        )
        print("Date-block bootstrap:")
        print(bootstrap[["horizon", "candidate", "delta_mae", "ci_low", "ci_high", "relative_gain_pct"]].to_string(index=False))

    if "split_sensitivity" in args.tasks:
        stability = compute_fold_level_stability(args.audit_root, args.results_dir, settings=settings, prefix=args.prefix)
        print("Fold-level split stability:")
        print(
            stability[
                ["horizon", "candidate", "delta_mae_mean", "delta_mae_sd_across_folds", "fold_win_count", "fold_win_total"]
            ].to_string(index=False)
        )

    if "dataset_graph_summary" in args.tasks:
        compute_dataset_and_graph_summary(args.audit_root, args.results_dir, settings=settings, prefix=args.prefix)

    shap_summary = pd.DataFrame()
    perturb_summary = pd.DataFrame()
    if "feature_utilization" in args.tasks:
        shap_summary, perturb_summary = compute_xai_usage(
            args.audit_root,
            args.results_dir,
            settings=settings,
            seeds=seeds,
            shap_sample=args.shap_sample,
            prefix=args.prefix,
        )
        print("XAI summaries written.")

    if "figures" in args.tasks:
        if not shap_summary.empty and not perturb_summary.empty:
            make_usage_figure(args.figures_dir, shap_summary, perturb_summary, settings=settings, prefix=args.prefix)
        make_null_distribution_figure(args.source_root, args.figures_dir, prefix=args.prefix)

    write_run_manifest(args.results_dir, args.prefix, args, settings, seeds)
    print("Done.")


if __name__ == "__main__":
    main()
