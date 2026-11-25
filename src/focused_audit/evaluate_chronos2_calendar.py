"""Evaluate Chronos-2 v2 against ``xgb_calendar`` with the paper's framework.

``xgb_calendar`` is the calendar pipeline's tabular XGBoost (``xgb_tabular`` in that
pipeline's folder). Every comparison uses identical test rows and the paper's paired,
seed-averaged errors with the 7-date circular block bootstrap.

Pre-registered decision rules:

* Primary comparison: for each horizon, the Chronos-2 variant with the lowest validation
  MAE (selected without looking at test) against ``xgb_calendar``. It "beats" xgb_calendar
  when the 95% interval of delta MAE is below zero and the gain is at least the paper's 5%.
* Secondary comparisons: every variant against ``xgb_calendar``, with Holm-adjusted
  bootstrap p-values across variants and horizons (two-sided p = 2 * min(P(d<0), P(d>0)),
  resolution 1/replicates).
* Graph effect: each grouping (``all``, ``group``, ``subgroup``) against the no-graph twin
  (``independent``) of the same mode, by product stratum. Level 3 for ``group`` and
  ``subgroup``: observed effect against random groupings of the same sizes.
* Error profile: the paper's Table-4 metrics for all variants and ``xgb_calendar``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.build_disaggregated_error_tables import disaggregated_metrics, load_predictions, markdown_table, selected_lags
from focused_audit.common import OUT, ROOT, Config, config_path, prediction_path, refuse_overwrite, write_json
from focused_audit.evaluate_graph_models import level3, paired_over_seeds, strata, stratified_effects
from focused_audit.paired_inference import paired_inference_by_setting
from focused_audit.train_chronos2_calendar import GRAPH_GROUPINGS, MODES, model_name, require_calendar_pipeline

COMPARATOR = "xgb_tabular"  # xgb_calendar in the calendar pipeline
GROUPINGS = ("independent", "all", "group", "subgroup")


def holm(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    order = np.argsort(p_values)
    reject = np.zeros(len(p_values), dtype=bool)
    for rank, index in enumerate(order):
        if p_values[index] > alpha / (len(p_values) - rank):
            break
        reject[index] = True
    return reject


def validation_mae(model: str, horizon: int, lag_window: int, seeds: list[int]) -> float:
    values = []
    for seed in seeds:
        frame = pd.read_parquet(prediction_path(model, horizon, lag_window, seed))
        val = frame[frame["split"].eq("val")]
        values.append(float((val["y_true"] - val["y_pred"]).abs().mean()))
    return float(np.mean(values))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "calendar_audit" / "chronos2")
    p.add_argument("--bootstrap-reps", type=int)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    require_calendar_pipeline()
    config = Config.load(a.config)
    reps = int(a.bootstrap_reps or config.bootstrap_replicates)
    settings, seeds = selected_lags(), list(config.seeds)
    complete = lambda m: all(prediction_path(m, h, l, s).exists() for h, l in settings for s in seeds)  # noqa: E731
    if not complete(COMPARATOR):
        raise FileNotFoundError("xgb_calendar predictions are missing: run the calendar pipeline core first")
    models = [model_name(mode, g) for mode in MODES for g in GROUPINGS if complete(model_name(mode, g))]
    if not models:
        raise FileNotFoundError("No complete Chronos-2 v2 predictions: run train_chronos2_calendar first")
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    names = ("vs_xgb_calendar", "primary_vs_xgb_calendar", "graph_effect_vs_twin", "level3_nulls", "level3_null_draws",
             "validation_mae", "error_profile")
    paths = {name: out / f"{name}.csv" for name in names}
    paths["report"] = out / "chronos2_vs_xgb_calendar_report.md"
    for path in paths.values():
        refuse_overwrite(path, a.force)

    validation = pd.DataFrame([{"model": m, "horizon": h, "lag_window": l, "validation_mae": validation_mae(m, h, l, seeds)}
                               for m in models + [COMPARATOR] for h, l in settings])
    versus = paired_inference_by_setting(OUT, config, models, baseline_model=COMPARATOR, split="test", reps=reps)
    versus = versus[versus.apply(lambda r: (int(r.horizon), int(r.lag_window)) in set(settings), axis=1)].copy()
    versus["baseline_model"] = "xgb_calendar"
    p_less = versus["p_delta_lt_0"].to_numpy(float)
    versus["p_two_sided"] = np.minimum(1.0, 2 * np.minimum(p_less, 1 - p_less))
    versus["holm_reject"] = holm(versus["p_two_sided"].to_numpy())
    versus["beats_xgb_calendar"] = versus["supported"] & versus["holm_reject"]
    chronos_val = validation[validation["model"].isin(models)]
    selected = chronos_val.loc[chronos_val.groupby("horizon")["validation_mae"].idxmin(), ["horizon", "model", "validation_mae"]]
    primary = versus.merge(selected[["horizon", "model"]], on=["horizon", "model"], how="inner")
    primary["selected_on"] = "lowest validation MAE among Chronos-2 v2 variants"
    primary["beats_xgb_calendar"] = primary["supported"]

    info = strata(settings)
    effects, nulls, draws = [], [], []
    for mode in MODES:
        twin = model_name(mode, "independent")
        for grouping in ("all",) + GRAPH_GROUPINGS:
            model = model_name(mode, grouping)
            for horizon, lag_window in settings:
                paired = paired_over_seeds(model, twin, horizon, lag_window, seeds)
                if paired is None:
                    continue
                effects += stratified_effects(paired, info, model, twin, horizon, lag_window, config, reps)
                if grouping in GRAPH_GROUPINGS:
                    summary, rows = level3(paired, {"model": model, "nulls": ["random_groups"]}, horizon, lag_window)
                    nulls += summary
                    draws += rows
    profile, _, _ = disaggregated_metrics(load_predictions(models + [COMPARATOR], settings), settings)
    profile["model"] = profile["model"].replace({COMPARATOR: "xgb_calendar"})
    frames = {"vs_xgb_calendar": versus, "primary_vs_xgb_calendar": primary, "graph_effect_vs_twin": pd.DataFrame(effects),
              "level3_nulls": pd.DataFrame(nulls), "level3_null_draws": pd.DataFrame(draws),
              "validation_mae": validation.replace({COMPARATOR: "xgb_calendar"}), "error_profile": profile}
    for name, frame in frames.items():
        frame.to_csv(paths[name], index=False)
    cols = ["horizon", "model", "baseline_mae", "candidate_mae", "delta_mae", "ci_low", "ci_high", "relative_gain", "supported"]
    lines = ["# Chronos-2 v2 against xgb_calendar", "",
             f"Settings {', '.join(f'{h}:{l}' for h, l in settings)}; seeds {seeds}; {reps} date-block replicates. "
             "Negative delta_mae favors Chronos-2. 'supported' = 95% interval below zero and gain >= "
             f"{100 * config.practical_improvement:.0f}%.", "",
             "## Primary comparison (Chronos-2 variant selected on validation, per horizon)", "",
             markdown_table(primary[cols + ["beats_xgb_calendar"]]), "",
             "## All variants (Holm-adjusted across variants and horizons)", "",
             markdown_table(versus[cols + ["p_two_sided", "holm_reject", "beats_xgb_calendar"]]), "",
             "## Graph effect against the no-graph twin (independent)", "",
             markdown_table(frames["graph_effect_vs_twin"][["model", "baseline_model", "horizon", "stratum", "delta_mae", "ci_low",
                                                            "ci_high", "relative_gain", "delta_mase"]]) if effects else "Not available.", "",
             "## Level 3: observed grouping against random groupings of the same sizes", "",
             markdown_table(frames["level3_nulls"]) if nulls else "No null draws found.", ""]
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "run_manifest.json", {"settings": [{"horizon": h, "lag_window": l} for h, l in settings], "seeds": seeds,
                                           "models": models, "comparator": "xgb_calendar (calendar pipeline xgb_tabular)",
                                           "bootstrap_replicates": reps, "outputs": {k: v.name for k, v in paths.items()}})
    print(primary[cols + ["beats_xgb_calendar"]].to_string(index=False))


if __name__ == "__main__":
    main()
