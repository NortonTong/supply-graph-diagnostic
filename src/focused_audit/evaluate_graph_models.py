"""Audit the added graph models with the paper's three levels plus matched no-graph twins.

For each graph model:

* Graph effect (the estimand the paper could not assess for GNNs): paired test-row delta
  MAE of the model against its no-graph twin (same network, inputs, configuration, and
  seeds), with the 7-date circular block bootstrap. Reported overall and by product
  stratum: products with sub-group siblings, products without siblings (where the graph
  cannot help, a built-in negative control), and intermittent products with siblings.
  A scaled-error (MASE) delta is reported alongside.
* Level 3: the observed graph effect against null-graph draws, using the paper's
  empirical rank ``p = (1 + #{T_b <= T_real}) / (B + 1)`` and median advantage
  ``A = median(T_b) - T_real``.
* Level 1: learned relation gates or reconciliation weight, the MAE change when the graph
  is removed at inference, or (Chronos-2, TabPFN) the MAE change under within-origin
  permutation of the graph inputs, all without retraining.
* Level 2 against ``xgb_tabular`` and the paper's error profile, for comparability with
  the published tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.build_disaggregated_error_tables import disaggregated_metrics, load_predictions, markdown_table, selected_lags
from focused_audit.common import OUT, ROOT, Config, config_path, model_dir, prediction_path, refuse_overwrite, write_json
from focused_audit.graph_structures import group_assignment, memberships_for
from focused_audit.paired_inference import PAIR_KEYS, paired_errors, paired_inference_by_setting, summarize_pair

STUDIES = [
    {"model": "hier_subgroup_gnn", "twin": "hier_subgroup_gnn_nograph", "nulls": ["random_groups"]},
    {"model": "relational_stgnn", "twin": "relational_stgnn_nograph", "nulls": ["random", "degree_preserving", "permuted"]},
    {"model": "chronos2_subgroup", "twin": "chronos2_independent", "nulls": ["random_groups"], "unrestricted": "chronos2_all_products"},
    {"model": "chronos2_neighbor_graph", "twin": "chronos2_tabular", "nulls": ["random", "degree_preserving", "permuted"]},
    {"model": "tabpfn_static_graph", "twin": "tabpfn_tabular", "nulls": []},
    {"model": "tabpfn_neighbor_graph", "twin": "tabpfn_tabular", "nulls": ["random", "degree_preserving", "permuted"]},
]


def strata(settings: list[tuple[int, int]]) -> pd.DataFrame:
    """Per product: sibling status, intermittency, and MASE scale from training dates only."""
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    nodes = sorted(panel["node_id"].astype(str).unique())
    groups = group_assignment(memberships_for(nodes), nodes, "sub_group")
    sizes = np.bincount(groups)[groups]
    horizon, lag_window = settings[0]
    manifest = json.loads((OUT / "features" / f"features_h{horizon}_l{lag_window}.manifest.json").read_text(encoding="utf-8"))
    train = panel[panel["date"] <= pd.Timestamp(manifest["split_boundaries"]["train_end"])].sort_values(["node_id", "date"])
    stats = train.groupby("node_id").agg(zero_rate=("sales_order", lambda v: float((v == 0).mean())),
                                         mase_scale=("sales_order", lambda v: float(v.diff().abs().mean())))
    out = pd.DataFrame({"node_id": nodes, "siblings": sizes - 1}).merge(stats, left_on="node_id", right_index=True)
    out["mase_scale"] = out["mase_scale"].where(out["mase_scale"] > 0)
    return out


STRATA = {
    "all": lambda s: s["node_id"].notna(),
    "with_siblings": lambda s: s["siblings"] > 0,
    "without_siblings": lambda s: s["siblings"] == 0,
    "intermittent_with_siblings": lambda s: (s["siblings"] > 0) & (s["zero_rate"] >= 0.5),
}


def paired_over_seeds(candidate: str, baseline: str, horizon: int, lag_window: int, seeds: list[int]) -> pd.DataFrame | None:
    frames = []
    for seed in seeds:
        c, b = prediction_path(candidate, horizon, lag_window, seed), prediction_path(baseline, horizon, lag_window, seed)
        if not (c.exists() and b.exists()):
            return None
        frames.append(paired_errors(pd.read_parquet(c), pd.read_parquet(b), split="test"))
    return pd.concat(frames, ignore_index=True)


def stratified_effects(paired: pd.DataFrame, info: pd.DataFrame, model: str, baseline: str, horizon: int, lag_window: int,
                       config: Config, reps: int) -> list[dict]:
    rows = []
    merged = paired.merge(info[["node_id", "mase_scale"]], on="node_id", how="left")
    for name, rule in STRATA.items():
        keep = set(info.loc[rule(info), "node_id"])
        part = merged[merged["node_id"].isin(keep)]
        if part.empty:
            continue
        row = summarize_pair(part, baseline_model=baseline, candidate_model=model, split="test", reps=reps,
                             block=int(config.bootstrap_block_length), seed=20261126 + horizon * 100 + lag_window,
                             practical_improvement=float(config.practical_improvement))
        scaled = part.dropna(subset=["mase_scale"])
        row.update({"stratum": name, "products": len(keep), "horizon": horizon, "lag_window": lag_window,
                    "delta_mase": float(((scaled["candidate_abs_error"] - scaled["baseline_abs_error"]) / scaled["mase_scale"]).mean())})
        rows.append(row)
    return rows


def null_draws(model: str, family: str, horizon: int, lag_window: int) -> list[pd.DataFrame]:
    root = OUT / "graph_nulls" / model / family
    return [pd.read_parquet(p) for p in sorted(root.glob(f"h{horizon}_l{lag_window}_draw*.parquet"))]


def level3(paired: pd.DataFrame, study: dict, horizon: int, lag_window: int) -> tuple[list[dict], list[dict]]:
    """Observed graph effect versus null-graph effects, both against the seed-averaged twin."""
    twin = paired.groupby(PAIR_KEYS + ["y_true"], as_index=False).agg(twin_abs=("baseline_abs_error", "mean"),
                                                                       real_abs=("candidate_abs_error", "mean"))
    real = float((twin["real_abs"] - twin["twin_abs"]).mean())
    summary, draws = [], []
    for family in study["nulls"]:
        effects = []
        for k, frame in enumerate(null_draws(study["model"], family, horizon, lag_window)):
            test = frame[frame["split"].eq("test")]
            joined = twin.merge(test[PAIR_KEYS + ["y_pred"]], on=PAIR_KEYS, how="inner", validate="one_to_one")
            if len(joined) != len(twin):
                raise ValueError(f"{study['model']} {family} draw {k} does not cover the twin's test rows")
            effect = float(((joined["y_true"] - joined["y_pred"]).abs() - joined["twin_abs"]).mean())
            effects.append(effect)
            draws.append({"model": study["model"], "family": family, "horizon": horizon, "lag_window": lag_window,
                          "draw": k, "null_delta_mae_vs_twin": effect})
        if effects:
            values = np.array(effects)
            summary.append({"model": study["model"], "family": family, "horizon": horizon, "lag_window": lag_window,
                            "B": len(values), "real_delta_mae_vs_twin": real, "null_median": float(np.median(values)),
                            "p_emp": float((1 + (values <= real).sum()) / (len(values) + 1)),
                            "median_advantage": float(np.median(values) - real)})
    return summary, draws


def level1(model: str, horizon: int, lag_window: int, seeds: list[int]) -> dict | None:
    usage = []
    for seed in seeds:
        path = model_dir(model, horizon, lag_window, seed) / "run_manifest.json"
        if path.exists():
            usage.append(json.loads(path.read_text(encoding="utf-8")).get("level1_usage") or {})
    usage = [u for u in usage if u]
    if not usage:
        return None
    out = {"model": model, "horizon": horizon, "lag_window": lag_window, "seeds": len(usage)}
    for key, value in usage[0].items():
        if isinstance(value, (int, float)):
            out[key] = float(np.mean([u[key] for u in usage]))
    if "relation_gates" in usage[0]:
        for relation in usage[0]["relation_gates"]:
            out[f"gate_{relation}"] = float(np.mean([u["relation_gates"][relation] for u in usage]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "graph_models")
    p.add_argument("--bootstrap-reps", type=int)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config = Config.load(a.config)
    reps = int(a.bootstrap_reps or config.bootstrap_replicates)
    settings, seeds = selected_lags(), list(config.seeds)
    info = strata(settings)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    names = ("graph_effect_vs_twin", "graph_vs_unrestricted", "level3_nulls", "level3_null_draws", "level1_usage",
             "level2_vs_tabular", "error_profile")
    paths = {name: out / f"{name}.csv" for name in names}
    paths["report"] = out / "graph_models_report.md"
    for path in paths.values():
        refuse_overwrite(path, a.force)

    effects, unrestricted, l3, l3_draws, l1, evaluated = [], [], [], [], [], []
    for study in STUDIES:
        for horizon, lag_window in settings:
            paired = paired_over_seeds(study["model"], study["twin"], horizon, lag_window, seeds)
            if paired is None:
                continue
            evaluated += [study["model"], study["twin"]]
            effects += stratified_effects(paired, info, study["model"], study["twin"], horizon, lag_window, config, reps)
            summary, draws = level3(paired, study, horizon, lag_window)
            l3 += summary
            l3_draws += draws
            usage = level1(study["model"], horizon, lag_window, seeds)
            if usage:
                l1.append(usage)
            if study.get("unrestricted"):
                other = paired_over_seeds(study["model"], study["unrestricted"], horizon, lag_window, seeds)
                if other is not None:
                    evaluated.append(study["unrestricted"])
                    unrestricted += stratified_effects(other, info, study["model"], study["unrestricted"], horizon, lag_window, config, reps)
    if not effects:
        raise FileNotFoundError("No graph model has complete real and twin predictions for the selected settings and seeds")
    evaluated = list(dict.fromkeys(evaluated))
    comparable = evaluated + ["xgb_tabular"]
    level2 = paired_inference_by_setting(OUT, config, evaluated, split="test", reps=reps)
    if not level2.empty:
        level2 = level2[level2.apply(lambda r: (int(r.horizon), int(r.lag_window)) in set(settings), axis=1)]
    profile, _, _ = disaggregated_metrics(load_predictions(comparable, settings), settings)
    frames = {"graph_effect_vs_twin": pd.DataFrame(effects), "graph_vs_unrestricted": pd.DataFrame(unrestricted),
              "level3_nulls": pd.DataFrame(l3), "level3_null_draws": pd.DataFrame(l3_draws), "level1_usage": pd.DataFrame(l1),
              "level2_vs_tabular": level2, "error_profile": profile}
    for name, frame in frames.items():
        frame.to_csv(paths[name], index=False)
    effect_cols = ["model", "baseline_model", "horizon", "stratum", "products", "baseline_mae", "candidate_mae", "delta_mae",
                   "ci_low", "ci_high", "relative_gain", "delta_mase", "supported"]
    lines = ["# Added graph models: graph-effect audit", "",
             f"Settings {', '.join(f'{h}:{l}' for h, l in settings)}; seeds {seeds}; {reps} date-block replicates.",
             "Negative `delta_mae` favors the graph model. `without_siblings` is a negative control: the graph gives those "
             "products no sub-group neighbours, so a large effect there points to something other than graph information.", "",
             "## Graph effect against the matched no-graph twin", "", markdown_table(frames["graph_effect_vs_twin"][effect_cols]), "",
             "## Sub-group attention against attention over all products (Chronos-2)", "",
             markdown_table(frames["graph_vs_unrestricted"][effect_cols]) if unrestricted else "Not available.", "",
             "## Level 3: observed graph against null graphs", "", markdown_table(frames["level3_nulls"]) if l3 else "No null draws found.", "",
             "## Level 1: usage", "", markdown_table(frames["level1_usage"]) if l1 else "No usage diagnostics found.", ""]
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "run_manifest.json", {"settings": [{"horizon": h, "lag_window": l} for h, l in settings], "seeds": seeds,
                                           "models": evaluated, "bootstrap_replicates": reps, "studies": STUDIES,
                                           "outputs": {k: v.name for k, v in paths.items()}})
    print(frames["graph_effect_vs_twin"][effect_cols].to_string(index=False))


if __name__ == "__main__":
    main()
