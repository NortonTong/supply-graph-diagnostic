"""Evaluate the added models with the paper's own Level-2 and error-profile machinery.

* Level 2: paired test-row delta MAE against the matched ``xgb_tabular`` reference,
  seed-averaged by product-date, with the 7-date circular block bootstrap
  (``paired_inference.paired_inference_by_setting``); ``supported`` uses the paper's
  rule (interval below zero and at least the configured 5% practical gain).
* Incremental foundation-model value: ``fm_calendar_ensemble`` against
  ``calendar_ensemble`` on the same rows and bootstrap.
* Error profile: the paper's Table-4 metrics (MAE, RMSE, bias, MedAE, P90AE,
  MASE/RMSSE, macro MAE, product win rate) via ``build_disaggregated_error_tables``.

Graph-specific Levels 1 and 3 do not apply: none of the added models uses the projected
graph. Chronos-2 cross-learning, if selected, mixes products without the graph.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.build_disaggregated_error_tables import disaggregated_metrics, load_predictions, markdown_table, selected_lags
from focused_audit.common import OUT, ROOT, Config, config_path, prediction_path, refuse_overwrite, write_json
from focused_audit.new_models import COMPONENT_MODELS, ENSEMBLE_MODELS
from focused_audit.paired_inference import paired_errors, paired_inference_by_setting, summarize_pair

PAPER_MODELS = ["persistence", "xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"]
ORDER = PAPER_MODELS + COMPONENT_MODELS + ENSEMBLE_MODELS
INCREMENTS = [("fm_calendar_ensemble", "calendar_ensemble")]


def complete_models(settings: list[tuple[int, int]], seeds: list[int]) -> list[str]:
    return [m for m in ORDER if all(prediction_path(m, h, l, s).exists() for h, l in settings for s in seeds)]


def increment_rows(config: Config, settings, seeds, reps: int) -> pd.DataFrame:
    rows = []
    for candidate, baseline in INCREMENTS:
        for horizon, lag_window in settings:
            paths = [(prediction_path(candidate, horizon, lag_window, s), prediction_path(baseline, horizon, lag_window, s)) for s in seeds]
            if not all(c.exists() and b.exists() for c, b in paths):
                continue
            paired = pd.concat([paired_errors(pd.read_parquet(c), pd.read_parquet(b), split="test") for c, b in paths], ignore_index=True)
            row = summarize_pair(paired, baseline_model=baseline, candidate_model=candidate, split="test", reps=reps,
                                 block=int(config.bootstrap_block_length), seed=20261125 + horizon * 100 + lag_window,
                                 practical_improvement=float(config.practical_improvement))
            row["horizon"], row["lag_window"] = horizon, lag_window
            rows.append(row)
    return pd.DataFrame(rows)


def validation_mae(models: list[str], settings, seeds) -> pd.DataFrame:
    rows = []
    for model in models:
        for horizon, lag_window in settings:
            maes = []
            for seed in seeds:
                frame = pd.read_parquet(prediction_path(model, horizon, lag_window, seed))
                val = frame[frame["split"].eq("val")]
                maes.append(float((val["y_true"] - val["y_pred"]).abs().mean()))
            rows.append({"model": model, "horizon": horizon, "lag_window": lag_window, "validation_mae": float(np.mean(maes))})
    return pd.DataFrame(rows)


def report_table(profile: pd.DataFrame, level2: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    table = profile[["horizon", "lag_window", "model", "micro_mae", "bias", "median_ae", "p90_ae", "mase", "rmsse",
                     "macro_mae", "product_win_rate"]].copy()
    if not level2.empty:
        paired = level2[["horizon", "model", "delta_mae", "ci_low", "ci_high", "relative_gain", "supported"]]
        table = table.merge(paired, on=["horizon", "model"], how="left")
    table = table.merge(validation, on=["horizon", "lag_window", "model"], how="left")
    table["order"] = table["model"].map({m: i for i, m in enumerate(ORDER)})
    return table.sort_values(["horizon", "order"]).drop(columns="order")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "new_models")
    p.add_argument("--bootstrap-reps", type=int)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config = Config.load(a.config)
    reps = int(a.bootstrap_reps or config.bootstrap_replicates)
    settings, seeds = selected_lags(), list(config.seeds)
    models = complete_models(settings, seeds)
    if "xgb_tabular" not in models:
        raise FileNotFoundError("Run the fixed-capacity benchmark first: xgb_tabular predictions are the matched reference")
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paths = {name: out / f"{name}.csv" for name in ("level2_vs_tabular", "foundation_increment", "error_profile",
                                                    "error_profile_seed_level", "per_product_mae", "validation_mae", "summary")}
    paths["report"] = out / "new_models_report.md"
    for path in paths.values():
        refuse_overwrite(path, a.force)

    level2 = paired_inference_by_setting(OUT, config, [m for m in models if m != "xgb_tabular"], split="test", reps=reps)
    if level2.empty:
        raise ValueError("No paired Level-2 rows: candidate predictions are missing for the selected settings")
    level2 = level2[level2.apply(lambda r: (int(r.horizon), int(r.lag_window)) in set(settings), axis=1)]
    rows_per_horizon = level2.groupby("horizon")["seed_averaged_rows"].nunique()
    if (rows_per_horizon > 1).any():
        raise ValueError("Models were scored on different row counts within a horizon")
    increments = increment_rows(config, settings, seeds, reps)
    profile, seed_level, product = disaggregated_metrics(load_predictions(models, settings), settings)
    validation = validation_mae(models, settings, seeds)
    summary = report_table(profile, level2, validation)

    for name, frame in (("level2_vs_tabular", level2), ("foundation_increment", increments), ("error_profile", profile),
                        ("error_profile_seed_level", seed_level), ("per_product_mae", product),
                        ("validation_mae", validation), ("summary", summary)):
        frame.to_csv(paths[name], index=False)
    shown = summary.copy()
    for column in ("relative_gain", "product_win_rate"):
        if column in shown:
            shown[column] = (100 * shown[column]).round(2)
    lines = ["# Added models: paper-framework evaluation", "",
             f"Settings (tabular-selected H:L): {', '.join(f'{h}:{l}' for h, l in settings)}; seeds {seeds}; "
             f"{reps} date-block bootstrap replicates, block {config.bootstrap_block_length} target dates.",
             "`delta_mae`/CI are paired against `xgb_tabular` on identical test rows; negative favors the model. "
             "`relative_gain` and `product_win_rate` are percentages. `supported` = CI below zero and gain >= "
             f"{100 * config.practical_improvement:.0f}%.", "", "## Test error profile and Level-2 paired effects", "",
             markdown_table(shown), "", "## Do the foundation models add value inside the average?", "",
             markdown_table(increments) if not increments.empty else "Foundation-model ensemble not available.", ""]
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "run_manifest.json", {"settings": [{"horizon": h, "lag_window": l} for h, l in settings], "seeds": seeds,
                                           "models": models, "bootstrap_replicates": reps,
                                           "bootstrap_block_length": int(config.bootstrap_block_length),
                                           "baseline_model": "xgb_tabular",
                                           "outputs": {k: str(v.relative_to(ROOT)) if v.is_relative_to(ROOT) else v.name
                                                       for k, v in paths.items()}})
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
