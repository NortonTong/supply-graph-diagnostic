"""Evaluate the calendar study with the paper's own selection and paired-inference code.

Works on whatever has been run so far (``--families`` restricts it), so results can be
reported family by family. Every family shares one fair-tuning root and is handled the same
way: the paper's ``best_by_horizon`` picks each model's lag (and configuration) per seed on
validation, and ``paired_inference_best_by_horizon`` compares models on identical test rows
with the 7-date circular block bootstrap (rows matched across lag windows).

Pre-registered confirmatory hypotheses (PREREGISTRATION.md):

* H1 accuracy: per horizon, the validation-best model of each challenger family (GNN,
  Chronos-2) against ``xgb_calendar``; 2 families x 3 horizons = 6 tests.
* H2 graph utility (Level 2): per horizon and family (XGBoost, GNN, Chronos-2), the
  validation-best graph model against its no-graph twin; 3 x 3 = 9 tests.

Only complete models are compared: every planned lag and seed, at the pre-registered budget.
Results are **provisional** until every family is complete at every horizon. Until then no
test is called confirmed, because a later run can change which model validation selects and
so which models a test compares. Once the study is complete, a test is confirmed when the 95%
interval is below zero, the gain is at least 5%, and the two-sided bootstrap p-value survives
the Holm correction over all planned tests.

Also reported: every model against ``xgb_calendar`` and every graph model against its twin
(exploratory, Holm), graph effects by product stratum, Level 1 usage, Level 3 against null
graphs (empirical rank, median advantage), the excluded-cutoff-dates sensitivity, and the
paper's error profile.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.build_disaggregated_error_tables import disaggregated_metrics
from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import OUT, ROOT, Config, config_path, write_json
from focused_audit.graph_structures import group_assignment, memberships_for
from focused_audit.paired_inference import paired_errors, paired_inference_best_by_horizon, summarize_pair
from focused_audit.run_fair_tuning_sensitivity import best_by_horizon, best_configs, run_paths
from focused_audit.study_common import (BASELINES, FAMILIES, REFERENCE, completeness, family_of, git_commit, source_of, study_root,
                                        twin_of)

KEYS = ["node_id", "forecast_origin", "target_date", "horizon", "split"]
H1_FAMILIES = ("gnn", "chronos2")
H2_FAMILIES = ("xgboost", "gnn", "chronos2")


def load_runs(root: Path, complete: set[tuple[str, int]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs of the (model, horizon) pairs whose planned runs are all done."""
    metrics, records = [], []
    for manifest_path in sorted(root.glob("models/*/h*_l*_seed*/run_manifest.json")):
        model = manifest_path.parent.parent.name
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (model, int(manifest["horizon"])) not in complete:
            continue
        frame = pd.read_csv(manifest_path.parent / "metrics.csv")
        best = manifest.get("best")
        if best is None:  # the paper's persistence runs have no tuning record
            val = frame[frame["split"].eq("val")]
            best = {"trial": 0, "model": model, "horizon": manifest["horizon"], "lag_window": manifest["lag_window"],
                    "seed": manifest["seed"], "validation_mae": float(val["mae"].iloc[0])}
        metrics.append(frame)
        records.append({k: best[k] for k in ("trial", "model", "horizon", "lag_window", "seed", "validation_mae")})
    if not metrics:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(metrics, ignore_index=True), pd.DataFrame(records)


def two_sided(p_less: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, 2 * np.minimum(p_less, 1 - p_less))


def holm(p_values: np.ndarray, alpha: float) -> np.ndarray:
    order, reject = np.argsort(p_values), np.zeros(len(p_values), dtype=bool)
    for rank, index in enumerate(order):
        if p_values[index] > alpha / (len(p_values) - rank):
            break
        reject[index] = True
    return reject


def correct(frame: pd.DataFrame, planned: int, alpha: float, study_complete: bool) -> pd.DataFrame:
    """Holm and a confirmed verdict for a complete study; otherwise every verdict is provisional.

    Counting rows is not enough: a family with one architecture run already yields a row per
    horizon, but its validation-best model can still change.
    """
    if frame.empty:
        return frame
    out = frame.copy()
    out["p_two_sided"] = two_sided(out["p_delta_lt_0"].to_numpy(float))
    if study_complete:
        if len(out) != planned:
            raise ValueError(f"A complete study has {planned} tests, found {len(out)}")
        out["correction"] = "holm"
        out["confirmed"] = np.where(out["supported"].astype(bool) & holm(out["p_two_sided"].to_numpy(), alpha), "yes", "no")
    else:
        out["correction"], out["confirmed"] = "none (study incomplete)", "provisional"
    return out


def is_final(status: pd.DataFrame, reps: int, config: Config) -> bool:
    """Every family complete at every horizon, evaluated with the pre-registered replicates."""
    families = status[status["family"].isin(FAMILIES)]
    return bool(families["complete"].all() and reps >= int(config.bootstrap_replicates))


def compare(root: Path, config: Config, chosen: pd.DataFrame, candidate: str, baseline: str, horizon: int, reps: int,
            exclude_dates: list[str] | None = None) -> dict | None:
    if exclude_dates is None:
        result = paired_inference_best_by_horizon(root, config, chosen, [candidate], baseline_model=baseline, split="test", reps=reps)
        rows = result[result["horizon"].eq(horizon)] if not result.empty else result
        return rows.iloc[0].to_dict() if not rows.empty else None
    paired = paired_rows(root, config, chosen, candidate, baseline, horizon)
    if paired is None:
        return None
    paired = paired[~pd.to_datetime(paired["target_date"]).isin(pd.to_datetime(exclude_dates))]
    row = summarize_pair(paired, baseline, candidate, "test", reps, int(config.bootstrap_block_length), 20261127 + horizon,
                         float(config.practical_improvement), intersection=True)
    row["horizon"] = horizon
    return row


def paired_rows(root: Path, config: Config, chosen: pd.DataFrame, candidate: str, baseline: str, horizon: int) -> pd.DataFrame | None:
    frames = []
    for seed in config.seeds:
        lags = {}
        for model in (candidate, baseline):
            row = chosen[chosen["model"].eq(model) & chosen["horizon"].eq(horizon) & chosen["seed"].eq(seed)]
            if row.empty:
                return None
            lags[model] = int(row.iloc[0]["selected_lag_window"])
        cand = pd.read_parquet(run_paths(root, candidate, horizon, lags[candidate], seed)[0])
        base = pd.read_parquet(run_paths(root, baseline, horizon, lags[baseline], seed)[0])
        frames.append(paired_errors(cand, base, split="test", intersection=True))
    return pd.concat(frames, ignore_index=True)


def strata(config: Config) -> pd.DataFrame:
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    nodes = sorted(panel["node_id"].astype(str).unique())
    groups = group_assignment(memberships_for(nodes), nodes, "sub_group")
    sizes = np.bincount(groups)[groups]
    selected = json.loads((OUT / "tuning" / "selected_lag_windows.json").read_text(encoding="utf-8"))
    horizon, item = next(iter(selected.items()))
    manifest = json.loads((OUT / "features" / f"features_h{horizon}_l{item['lag_window']}.manifest.json").read_text(encoding="utf-8"))
    train = panel[panel["date"] <= pd.Timestamp(manifest["split_boundaries"]["train_end"])].sort_values(["node_id", "date"])
    stats = train.groupby("node_id").agg(zero_rate=("sales_order", lambda v: float((v == 0).mean())),
                                         mase_scale=("sales_order", lambda v: float(v.diff().abs().mean())))
    out = pd.DataFrame({"node_id": nodes, "siblings": sizes - 1}).merge(stats, left_on="node_id", right_index=True)
    out["mase_scale"] = out["mase_scale"].where(out["mase_scale"] > 0)
    return out


STRATA = {"all": lambda s: s["node_id"].notna(), "with_siblings": lambda s: s["siblings"] > 0,
          "without_siblings": lambda s: s["siblings"] == 0,
          "intermittent_with_siblings": lambda s: (s["siblings"] > 0) & (s["zero_rate"] >= 0.5)}


def stratified(paired: pd.DataFrame, info: pd.DataFrame, candidate: str, baseline: str, horizon: int, config: Config, reps: int) -> list[dict]:
    rows = []
    merged = paired.merge(info[["node_id", "mase_scale"]], on="node_id", how="left")
    for name, rule in STRATA.items():
        part = merged[merged["node_id"].isin(set(info.loc[rule(info), "node_id"]))]
        if part.empty:
            continue
        row = summarize_pair(part, baseline, candidate, "test", reps, int(config.bootstrap_block_length), 20261128 + horizon,
                             float(config.practical_improvement), intersection=True)
        scaled = part.dropna(subset=["mase_scale"])
        row.update({"stratum": name, "horizon": horizon,
                    "delta_mase": float(((scaled["candidate_abs_error"] - scaled["baseline_abs_error"]) / scaled["mase_scale"]).mean())})
        rows.append(row)
    return rows


def selected_sources(root: Path, chosen: pd.DataFrame, model: str, horizon: int) -> list[dict]:
    rows = chosen[chosen["model"].eq(model) & chosen["horizon"].eq(horizon)].sort_values("seed")
    out = []
    for r in rows.itertuples():
        manifest = json.loads(run_paths(root, model, horizon, int(r.selected_lag_window), int(r.seed))[2].read_text(encoding="utf-8"))
        out.append(source_of(manifest["best"]))
    return out


def level3(root: Path, paired: pd.DataFrame, model: str, horizon: int, planned_draws: int,
           sources: list[dict]) -> tuple[list[dict], list[dict]]:
    """Observed graph (mean over seeds) against single-seed null refits made from the selected runs."""
    averaged = paired.groupby(KEYS + ["y_true"], as_index=False).agg(twin_abs=("baseline_abs_error", "mean"),
                                                                     real_abs=("candidate_abs_error", "mean"))
    real = float((averaged["real_abs"] - averaged["twin_abs"]).mean())
    summary, draws = [], []
    for kind_dir in sorted((root / "graph_nulls" / model).glob("*")):
        effects, stale = [], 0
        for path in sorted(kind_dir.glob(f"h{horizon}_draw*.parquet")):
            manifest = path.with_suffix(".manifest.json")
            source = json.loads(manifest.read_text(encoding="utf-8")).get("source") if manifest.exists() else None
            if source not in sources:
                stale += 1
                continue
            null = pd.read_parquet(path)
            null = null[null["split"].eq("test")][KEYS + ["y_pred"]]
            joined = averaged.merge(null, on=KEYS, how="inner", validate="one_to_one")
            if len(joined) != len(averaged):
                raise ValueError(f"{path} does not cover the compared test rows")
            effect = float(((joined["y_true"] - joined["y_pred"]).abs() - joined["twin_abs"]).mean())
            effects.append(effect)
            draws.append({"model": model, "kind": kind_dir.name, "horizon": horizon, "draw": path.stem.split("draw")[-1],
                          "null_delta_mae_vs_twin": effect})
        if effects:
            values = np.array(effects)
            summary.append({"model": model, "kind": kind_dir.name, "horizon": horizon, "B": len(values), "planned_B": planned_draws,
                            "status": "complete" if len(values) == planned_draws else "provisional", "stale_draws_ignored": stale,
                            "real_delta_mae_vs_twin": real, "null_median": float(np.median(values)),
                            "p_emp": float((1 + (values <= real).sum()) / (len(values) + 1)),
                            "median_advantage": float(np.median(values) - real),
                            "note": "descriptive; smallest attainable p is 1/(B+1)"})
    return summary, draws


def level1(root: Path, chosen: pd.DataFrame, model: str, horizon: int) -> dict | None:
    usage = []
    for row in chosen[chosen["model"].eq(model) & chosen["horizon"].eq(horizon)].itertuples():
        path = run_paths(root, model, horizon, int(row.selected_lag_window), int(row.seed))[2]
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if manifest.get("level1_usage"):
            usage.append(manifest["level1_usage"])
    if not usage:
        return None
    keys = [k for k, v in usage[0].items() if isinstance(v, (int, float))]
    return {"model": model, "horizon": horizon, "seeds": len(usage), **{k: float(np.mean([u[k] for u in usage])) for k in keys}}


def selected_predictions(root: Path, chosen: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(run_paths(root, r.model, int(r.horizon), int(r.selected_lag_window), int(r.seed))[0])
              for r in chosen[chosen["model"].isin(models)].itertuples()]
    data = pd.concat(frames, ignore_index=True)
    return data[data["split"].eq("test")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--families", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "study")
    p.add_argument("--bootstrap-reps", type=int)
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    study = new_config["study"]
    reps = int(a.bootstrap_reps or config.bootstrap_replicates)
    alpha = float(study["alpha"])
    root = study_root()
    wanted = set(BASELINES) | {REFERENCE} | {m for f in a.families for m in FAMILIES[f]["models"]}
    coverage = completeness(root, config, new_config)
    final = is_final(coverage, reps, config)
    usable = coverage[coverage["complete"] & coverage["model"].isin(wanted)]
    seed_metrics, records = load_runs(root, set(zip(usable["model"], usable["horizon"])))
    if seed_metrics.empty or REFERENCE not in set(records["model"]):
        raise FileNotFoundError("xgb_calendar is not complete at any horizon (every lag and seed, equal budget): "
                                "run `python experiments/run_study.py --stage xgb`")
    chosen, summary = best_by_horizon(seed_metrics, best_configs(records))
    present = sorted(set(chosen["model"]))
    horizons = sorted(int(h) for h in chosen.loc[chosen["model"].eq(REFERENCE), "horizon"].unique())
    val = summary[summary["split"].eq("val")][["model", "horizon", "mae_mean"]].rename(columns={"mae_mean": "validation_mae"})

    def best_of(models: list[str], horizon: int) -> str | None:
        rows = val[val["model"].isin(models) & val["horizon"].eq(horizon)]
        return rows.sort_values(["validation_mae", "model"]).iloc[0]["model"] if not rows.empty else None

    h1, h2, strata_rows, l3, l3_draws, l1, sensitivity = [], [], [], [], [], [], []
    info = strata(config)
    for horizon in horizons:
        for family in [f for f in H1_FAMILIES if f in a.families]:
            best = best_of([m for m in FAMILIES[family]["models"] if m in present], horizon)
            row = compare(root, config, chosen, best, REFERENCE, horizon, reps) if best else None
            if row:
                h1.append({"hypothesis": "H1", "family": family, **row})
                cut = compare(root, config, chosen, best, REFERENCE, horizon, reps, study["excluded_target_dates_sensitivity"])
                if cut:
                    sensitivity.append({"hypothesis": "H1", "family": family, "excluded_target_dates": ",".join(study["excluded_target_dates_sensitivity"]), **cut})
        for family in [f for f in H2_FAMILIES if f in a.families]:
            graph_models = [m for m in FAMILIES[family]["graph"] if m in present and twin_of(m) in present]
            best = best_of(graph_models, horizon)
            if not best:
                continue
            twin = twin_of(best)
            row = compare(root, config, chosen, best, twin, horizon, reps)
            if row:
                h2.append({"hypothesis": "H2", "family": family, **row})
                cut = compare(root, config, chosen, best, twin, horizon, reps, study["excluded_target_dates_sensitivity"])
                if cut:
                    sensitivity.append({"hypothesis": "H2", "family": family, "excluded_target_dates": ",".join(study["excluded_target_dates_sensitivity"]), **cut})
        for model in [m for m in present if twin_of(m) and twin_of(m) in present]:
            paired = paired_rows(root, config, chosen, model, twin_of(model), horizon)
            if paired is None:
                continue
            strata_rows += [{"family": family_of(model), **r} for r in stratified(paired, info, model, twin_of(model), horizon, config, reps)]
            summary3, draws3 = level3(root, paired, model, horizon, int(study["null_draws"]),
                                      selected_sources(root, chosen, model, horizon))
            l3 += summary3
            l3_draws += draws3
            usage = level1(root, chosen, model, horizon)
            if usage:
                l1.append(usage)
    planned_h1 = len(H1_FAMILIES) * len(config.horizons)
    planned_h2 = len(H2_FAMILIES) * len(config.horizons)
    final = final and len(h1) == planned_h1 and len(h2) == planned_h2
    h1_frame = correct(pd.DataFrame(h1), planned_h1, alpha, final)
    h2_frame = correct(pd.DataFrame(h2), planned_h2, alpha, final)
    challengers = [m for m in present if m != REFERENCE]
    everything = paired_inference_best_by_horizon(root, config, chosen, challengers, baseline_model=REFERENCE, split="test", reps=reps)
    if not everything.empty:
        everything["p_two_sided"] = two_sided(everything["p_delta_lt_0"].to_numpy(float))
        everything["holm_reject"] = holm(everything["p_two_sided"].to_numpy(), alpha)
    pairs = [paired_inference_best_by_horizon(root, config, chosen, [m], baseline_model=twin_of(m), split="test", reps=reps)
             for m in present if twin_of(m) and twin_of(m) in present]
    graph_vs_twin = pd.concat([f for f in pairs if not f.empty], ignore_index=True) if any(not f.empty for f in pairs) else pd.DataFrame()
    if not graph_vs_twin.empty:
        graph_vs_twin["p_two_sided"] = two_sided(graph_vs_twin["p_delta_lt_0"].to_numpy(float))
        graph_vs_twin["holm_reject"] = holm(graph_vs_twin["p_two_sided"].to_numpy(), alpha)
    settings = sorted({(int(r.horizon), int(r.selected_lag_window)) for r in chosen.itertuples()})
    profile, _, _ = disaggregated_metrics(selected_predictions(root, chosen, present), settings)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tables = {"h1_accuracy": h1_frame, "h2_graph_utility": h2_frame, "all_vs_xgb_calendar": everything,
              "graph_vs_twin": graph_vs_twin, "graph_effect_strata": pd.DataFrame(strata_rows), "level1_usage": pd.DataFrame(l1),
              "level3_nulls": pd.DataFrame(l3), "level3_null_draws": pd.DataFrame(l3_draws),
              "sensitivity_excluded_dates": pd.DataFrame(sensitivity), "error_profile": profile,
              "validation_selection": chosen.merge(val, on=["model", "horizon"], how="left"), "split_summary": summary,
              "completeness": coverage}
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    write_json(out / "status.json", {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(), "families_requested": a.families,
        "models_present": present, "horizons": horizons, "seeds": list(config.seeds), "bootstrap_replicates": reps,
        "planned_replicates": int(config.bootstrap_replicates),
        "study_complete": final, "h1": {"planned": planned_h1, "compared": len(h1_frame)},
        "h2": {"planned": planned_h2, "compared": len(h2_frame)},
        "reference": "xgb_calendar (calendar pipeline xgb_tabular, equal budget)"})
    show = ["family", "horizon", "model", "baseline_model", "delta_mae", "ci_low", "ci_high", "relative_gain", "p_two_sided", "confirmed"]
    for name, frame in (("H1", h1_frame), ("H2", h2_frame)):
        print(f"\n{name}:\n" + (frame[show].to_string(index=False) if not frame.empty else "no comparisons yet"))


if __name__ == "__main__":
    main()
