from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from focused_audit.common import Config, config_path, refuse_overwrite, write_json


PAIR_KEYS = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
IDENTITY_KEYS = PAIR_KEYS + ["seed", "y_true"]
INTERSECTION_KEYS = ["node_id", "forecast_origin", "target_date", "horizon", "split"]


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


def prediction_file(root: Path, model: str, horizon: int, lag_window: int, seed: int) -> Path:
    return root / "predictions" / model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"


def available_prediction_models(root: Path) -> list[str]:
    pred_root = root / "predictions"
    if not pred_root.exists():
        return []
    return sorted(path.name for path in pred_root.iterdir() if path.is_dir())


def load_prediction(root: Path, model: str, horizon: int, lag_window: int, seed: int) -> pd.DataFrame:
    path = prediction_file(root, model, horizon, lag_window, seed)
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    return pd.read_parquet(path)


def _pair_exact(candidate: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    cand = candidate[IDENTITY_KEYS + ["y_pred"]].rename(columns={"y_pred": "candidate_pred"})
    base = baseline[IDENTITY_KEYS + ["y_pred"]].rename(columns={"y_pred": "baseline_pred"})
    return cand.merge(base, on=IDENTITY_KEYS, validate="one_to_one")


def _pair_intersection(candidate: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    cand = candidate[
        INTERSECTION_KEYS + ["lag_window", "seed", "y_true", "y_pred"]
    ].rename(columns={"lag_window": "candidate_lag_window", "y_pred": "candidate_pred"})
    base = baseline[
        INTERSECTION_KEYS + ["lag_window", "seed", "y_true", "y_pred"]
    ].rename(columns={"lag_window": "baseline_lag_window", "y_pred": "baseline_pred"})
    return cand.merge(base, on=INTERSECTION_KEYS + ["seed", "y_true"], validate="one_to_one")


def paired_errors(candidate: pd.DataFrame, baseline: pd.DataFrame, split: str, intersection: bool = False) -> pd.DataFrame:
    candidate = candidate[candidate["split"].eq(split)].copy()
    baseline = baseline[baseline["split"].eq(split)].copy()
    paired = _pair_intersection(candidate, baseline) if intersection else _pair_exact(candidate, baseline)
    if paired.empty:
        raise ValueError("No matched prediction rows for paired inference")
    paired["candidate_abs_error"] = (paired["y_true"] - paired["candidate_pred"]).abs()
    paired["baseline_abs_error"] = (paired["y_true"] - paired["baseline_pred"]).abs()
    paired["error_delta"] = paired["candidate_abs_error"] - paired["baseline_abs_error"]
    if not intersection:
        paired["candidate_lag_window"] = paired["lag_window"]
        paired["baseline_lag_window"] = paired["lag_window"]
    return paired


def seed_averaged_errors(paired: pd.DataFrame, intersection: bool = False) -> pd.DataFrame:
    keys = INTERSECTION_KEYS if intersection else PAIR_KEYS
    group_keys = keys + ["y_true"]
    return (
        paired.groupby(group_keys, as_index=False)
        .agg(
            candidate_abs_error=("candidate_abs_error", "mean"),
            baseline_abs_error=("baseline_abs_error", "mean"),
            error_delta=("error_delta", "mean"),
            seeds=("seed", "nunique"),
            candidate_lag_windows=("candidate_lag_window", lambda values: "|".join(str(int(v)) for v in sorted(set(values)))),
            baseline_lag_windows=("baseline_lag_window", lambda values: "|".join(str(int(v)) for v in sorted(set(values)))),
        )
        .sort_values(["target_date", "node_id"], kind="mergesort")
    )


def target_date_block_bootstrap(averaged: pd.DataFrame, reps: int, block: int, seed: int) -> np.ndarray:
    if reps < 1:
        raise ValueError("Bootstrap replicate count must be positive")
    if block < 1:
        raise ValueError("Bootstrap block length must be positive")
    per_date = (
        averaged.groupby("target_date", as_index=False)
        .agg(delta_sum=("error_delta", "sum"), rows=("error_delta", "size"))
        .sort_values("target_date", kind="mergesort")
    )
    if per_date.empty:
        raise ValueError("No target dates available for bootstrap")
    sums = per_date["delta_sum"].to_numpy(float)
    counts = per_date["rows"].to_numpy(float)
    n_dates = len(per_date)
    rng = np.random.default_rng(seed)
    draws = np.empty(reps, dtype=float)
    blocks_per_draw = max(1, int(np.ceil(n_dates / block)))
    offsets = np.arange(block)
    for idx in range(reps):
        starts = rng.integers(0, n_dates, size=blocks_per_draw)
        sampled = np.concatenate([(start + offsets) % n_dates for start in starts])[:n_dates]
        draws[idx] = float(sums[sampled].sum() / counts[sampled].sum())
    return draws


def summarize_pair(
    paired: pd.DataFrame,
    baseline_model: str,
    candidate_model: str,
    split: str,
    reps: int,
    block: int,
    seed: int,
    practical_improvement: float,
    intersection: bool = False,
) -> dict:
    averaged = seed_averaged_errors(paired, intersection=intersection)
    draws = target_date_block_bootstrap(averaged, reps, block, seed)
    baseline_mae = float(averaged["baseline_abs_error"].mean())
    candidate_mae = float(averaged["candidate_abs_error"].mean())
    delta = float(averaged["error_delta"].mean())
    ci_low, ci_high = np.quantile(draws, [0.025, 0.975])
    horizons = sorted(set(int(x) for x in averaged["horizon"]))
    row = {
        "model": candidate_model,
        "baseline_model": baseline_model,
        "split": split,
        "horizon": horizons[0] if len(horizons) == 1 else "|".join(str(x) for x in horizons),
        "lag_window": "|".join(str(x) for x in sorted(set(int(x) for x in paired.get("lag_window", paired["candidate_lag_window"])))),
        "candidate_lag_windows": "|".join(str(x) for x in sorted(set(str(v) for v in averaged["candidate_lag_windows"]))),
        "baseline_lag_windows": "|".join(str(x) for x in sorted(set(str(v) for v in averaged["baseline_lag_windows"]))),
        "seeds": int(paired["seed"].nunique()),
        "paired_rows": int(len(paired)),
        "seed_averaged_rows": int(len(averaged)),
        "target_dates": int(averaged["target_date"].nunique()),
        "baseline_mae": baseline_mae,
        "candidate_mae": candidate_mae,
        "delta_mae": delta,
        "relative_gain": float(-delta / baseline_mae) if baseline_mae else np.nan,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_delta_lt_0": float((draws < 0).mean()),
        "supported": bool(ci_high < 0 and baseline_mae and (-delta / baseline_mae) >= practical_improvement),
        "bootstrap_replicates": int(reps),
        "bootstrap_block_length": int(block),
    }
    return row


def paired_inference_by_setting(
    root: Path,
    config: Config,
    models: Iterable[str],
    baseline_model: str = "xgb_tabular",
    split: str = "test",
    reps: int | None = None,
) -> pd.DataFrame:
    rows = []
    reps = int(reps or config.bootstrap_replicates)
    models = [model for model in models if model != baseline_model]
    for horizon in config.horizons:
        for lag_window in config.lag_windows:
            for model in models:
                pair_rows = []
                for seed in config.seeds:
                    cand_path = prediction_file(root, model, int(horizon), int(lag_window), int(seed))
                    base_path = prediction_file(root, baseline_model, int(horizon), int(lag_window), int(seed))
                    if not cand_path.exists() or not base_path.exists():
                        continue
                    pair_rows.append(
                        paired_errors(
                            pd.read_parquet(cand_path),
                            pd.read_parquet(base_path),
                            split=split,
                            intersection=False,
                        )
                    )
                if pair_rows:
                    paired = pd.concat(pair_rows, ignore_index=True)
                    row = summarize_pair(
                        paired,
                        baseline_model=baseline_model,
                        candidate_model=model,
                        split=split,
                        reps=reps,
                        block=int(config.bootstrap_block_length),
                        seed=20260821 + int(horizon) * 100 + int(lag_window),
                        practical_improvement=float(config.practical_improvement),
                        intersection=False,
                    )
                    row["horizon"] = int(horizon)
                    row["lag_window"] = int(lag_window)
                    rows.append(row)
    return pd.DataFrame(rows).sort_values(["horizon", "lag_window", "model"]) if rows else pd.DataFrame()


def paired_inference_best_by_horizon(
    root: Path,
    config: Config,
    best_by_horizon: pd.DataFrame,
    models: Iterable[str],
    baseline_model: str = "xgb_tabular",
    split: str = "test",
    reps: int | None = None,
) -> pd.DataFrame:
    if best_by_horizon.empty:
        return pd.DataFrame()
    rows = []
    reps = int(reps or config.bootstrap_replicates)
    models = [model for model in models if model != baseline_model]
    chosen = best_by_horizon[["model", "horizon", "seed", "selected_lag_window"]].copy()
    for horizon in sorted(chosen["horizon"].astype(int).unique()):
        for model in models:
            pair_rows = []
            for seed in config.seeds:
                cand = chosen[(chosen["model"].eq(model)) & (chosen["horizon"].eq(horizon)) & (chosen["seed"].eq(seed))]
                base = chosen[
                    (chosen["model"].eq(baseline_model)) & (chosen["horizon"].eq(horizon)) & (chosen["seed"].eq(seed))
                ]
                if cand.empty or base.empty:
                    continue
                cand_lag = int(cand.iloc[0]["selected_lag_window"])
                base_lag = int(base.iloc[0]["selected_lag_window"])
                cand_path = prediction_file(root, model, int(horizon), cand_lag, int(seed))
                base_path = prediction_file(root, baseline_model, int(horizon), base_lag, int(seed))
                if not cand_path.exists() or not base_path.exists():
                    continue
                pair_rows.append(
                    paired_errors(
                        pd.read_parquet(cand_path),
                        pd.read_parquet(base_path),
                        split=split,
                        intersection=True,
                    )
                )
            if pair_rows:
                paired = pd.concat(pair_rows, ignore_index=True)
                row = summarize_pair(
                    paired,
                    baseline_model=baseline_model,
                    candidate_model=model,
                    split=split,
                    reps=reps,
                    block=int(config.bootstrap_block_length),
                    seed=20260903 + int(horizon) * 100,
                    practical_improvement=float(config.practical_improvement),
                    intersection=True,
                )
                row["horizon"] = int(horizon)
                row["lag_window"] = "selected"
                rows.append(row)
    return pd.DataFrame(rows).sort_values(["horizon", "model"]) if rows else pd.DataFrame()


def write_report(path: Path, setting: pd.DataFrame, best: pd.DataFrame) -> None:
    lines = [
        "# Paired inference",
        "",
        "`delta_mae = MAE(candidate) - MAE(baseline)`. Negative values favor the candidate.",
        "Rows are paired by product/date identity, averaged over seeds before inference, then bootstrapped by target-date circular blocks.",
        "",
        "## Per-setting test comparison",
        "",
        markdown_table(setting),
        "",
        "## Validation-selected best-by-horizon comparison",
        "",
        markdown_table(best),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_paired_outputs(
    root: Path,
    config: Config,
    models: Iterable[str] | None = None,
    baseline_model: str = "xgb_tabular",
    split: str = "test",
    reps: int | None = None,
    force: bool = False,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    models = list(models or available_prediction_models(root))
    setting = paired_inference_by_setting(root, config, models, baseline_model=baseline_model, split=split, reps=reps)
    best_path = root / "fair_tuning_best_by_horizon.csv"
    best_input = pd.read_csv(best_path) if best_path.exists() else pd.DataFrame()
    best = paired_inference_best_by_horizon(root, config, best_input, models, baseline_model=baseline_model, split=split, reps=reps)
    paths = {
        "setting": root / "fair_tuning_paired_inference.csv",
        "best": root / "fair_tuning_best_by_horizon_paired.csv",
        "report": root / "paired_inference_report.md",
        "manifest": root / "paired_inference_manifest.json",
    }
    for path in paths.values():
        refuse_overwrite(path, force)
    setting.to_csv(paths["setting"], index=False)
    best.to_csv(paths["best"], index=False)
    write_report(paths["report"], setting, best)
    write_json(
        paths["manifest"],
        {
            "prediction_root": str(root),
            "models": models,
            "baseline_model": baseline_model,
            "split": split,
            "bootstrap_replicates": int(reps or config.bootstrap_replicates),
            "bootstrap_block_length": int(config.bootstrap_block_length),
            "outputs": {key: str(value) for key, value in paths.items() if key != "manifest"},
        },
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paired inference tables from an SG-24 prediction root.")
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--baseline-model", default="xgb_tabular")
    parser.add_argument("--split", default="test")
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    paths = build_paired_outputs(
        root=args.prediction_root,
        config=config,
        models=args.models,
        baseline_model=args.baseline_model,
        split=args.split,
        reps=args.bootstrap_replicates,
        force=args.force,
    )
    print(paths["report"])


if __name__ == "__main__":
    main()
