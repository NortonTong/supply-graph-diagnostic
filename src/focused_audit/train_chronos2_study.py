"""Chronos-2 family of the calendar study: zero-shot and LoRA fine-tuned, with two graph routes.

Inputs per product: sales history; past-only production, delivery, and factory issue; and
the calendar features as known-future covariates (weekday name, public holiday, Eid holiday,
days from Eid). History stops at t-1; the forecast for horizon H is step H.

Variants ``chronos2_<mode>_<grouping>`` (all pre-registered and reported):

* mode ``zs`` (zero-shot ``amazon/chronos-2``) or ``ft`` (LoRA fine-tuned on SG-24 training
  dates, checkpoint with the best validation loss; the test period is never used);
* ``independent``: each product alone, no graph (the no-graph twin);
* attention groupings: ``all`` (40 products), ``group`` (5 product groups), ``subgroup``
  (19 sub-groups); a fine-tuned grouping uses the ``independent`` fine-tune;
* ``neighbor``: independent attention plus the paper's neighbor-graph block as past-only
  covariates (mean daily sales of the product's neighbours per relation, up to t-1); its
  fine-tune includes those covariates.

Every horizon x lag row set of the calendar pipeline is written (forecasts do not depend on
the lag; validation MAE still selects it, as for the other families).

Level 1 (``neighbor``): MAE change when neighbour series are shuffled across products at the
same origin. Level 3 (``--stage nulls``): random groupings with the same group sizes for
``group``/``subgroup``; neighbour covariates from random, degree-preserving, and relabelled
graphs for ``neighbor`` (fine-tuned again on each null graph when ``finetune_null_refit``).
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import calendar_frame, day_name, load_new_models_config
from focused_audit.common import OUT, RELATIONS, Config, config_path
from focused_audit.graph_structures import group_assignment, memberships_for, null_adjacency, random_groups, relation_adjacency
from focused_audit.modeling import load_data
from focused_audit.study_common import (CHRONOS_MODES, KNOWN_FUTURE_COVARIATES, PAST_ONLY_COVARIATES, attach, chronos_inputs,
                                        neighbor_series, null_done, null_path, null_sources, panel_wide, provenance,
                                        require_calendar_pipeline, run_done, source_of, study_root, study_settings, write_null,
                                        write_run)

CALENDAR_KEYS = ("day_name",) + KNOWN_FUTURE_COVARIATES
GROUPINGS = ("independent", "all", "group", "subgroup", "neighbor")
MODULES = ("train_chronos2_study", "study_common", "graph_structures")


def model_name(mode: str, grouping: str) -> str:
    return f"chronos2_{mode}_{grouping}"


def groupings(nodes: list[str]) -> dict[str, np.ndarray]:
    memberships = memberships_for(nodes)
    return {"independent": np.arange(len(nodes)), "all": np.zeros(len(nodes), dtype=np.int64),
            "group": group_assignment(memberships, nodes, "group"), "subgroup": group_assignment(memberships, nodes, "sub_group"),
            "neighbor": np.arange(len(nodes))}


def device(spec: dict) -> str:
    import torch

    if spec["device"] != "auto":
        return spec["device"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def with_neighbors(tasks: list[dict], wide, nodes, history: pd.DatetimeIndex, neighbors, permutation=None) -> list[dict]:
    if neighbors is None:
        return tasks
    for relation in RELATIONS:
        block = neighbors[relation].loc[history, nodes].to_numpy(np.float32)
        order = permutation[relation] if permutation is not None else np.arange(len(nodes))
        for k, task in enumerate(tasks):
            task["past_covariates"][f"neighbor_{relation}_sales_mean"] = block[:, order[k]]
    return tasks


def inference_tasks(wide, nodes, origin, max_horizon, new_config, neighbors=None, permutation=None) -> list[dict]:
    history = wide["sales_order"].index[wide["sales_order"].index < origin]
    return with_neighbors(chronos_inputs(wide, nodes, origin, max_horizon, new_config), wide, nodes, history, neighbors, permutation)


def training_inputs(wide: dict, nodes: list[str], end: pd.Timestamp, new_config: dict, neighbors=None) -> list[dict]:
    """Series up to ``end`` (inclusive); calendar keys are declared known-future for fine-tuning."""
    dates = wide["sales_order"].index[wide["sales_order"].index <= end]
    calendar = calendar_frame(dates, new_config)
    tasks = []
    for node in nodes:
        past = {op: wide[op].loc[dates, node].to_numpy(np.float32) for op in PAST_ONLY_COVARIATES}
        past["day_name"] = day_name(dates)
        for column in KNOWN_FUTURE_COVARIATES:
            past[column] = calendar[column].to_numpy(np.float32)
        tasks.append({"target": wide["sales_order"].loc[dates, node].to_numpy(np.float32), "past_covariates": past,
                      "future_covariates": {key: None for key in CALENDAR_KEYS}})
    return with_neighbors(tasks, wide, nodes, dates, neighbors)


def load_base(spec: dict):
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained(spec["model_id"], device_map=device(spec))


def fine_tune(spec, wide, nodes, new_config, boundaries, prediction_length, seed, folder: Path, force, num_steps, neighbors=None):
    """LoRA fine-tune on training dates; best checkpoint by validation loss; cached per folder."""
    import torch
    from chronos import Chronos2Pipeline

    checkpoint = folder / "finetuned-ckpt"
    if checkpoint.exists() and not force:
        return Chronos2Pipeline.from_pretrained(str(checkpoint), device_map=device(spec))
    if folder.exists():
        shutil.rmtree(folder)
    ft = spec["finetune"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return load_base(spec).fit(
        training_inputs(wide, nodes, boundaries["train_end"], new_config, neighbors), prediction_length=prediction_length,
        validation_inputs=training_inputs(wide, nodes, boundaries["validation_end"], new_config, neighbors),
        finetune_mode=ft["mode"], lora_config={"r": ft["lora_r"], "lora_alpha": ft["lora_alpha"],
                                               "target_modules": ["self_attention.q", "self_attention.v", "self_attention.k",
                                                                  "self_attention.o", "output_patch_embedding.output_layer"]},
        learning_rate=ft["learning_rate"], num_steps=int(num_steps or ft["num_steps"]), batch_size=int(ft["batch_size"]),
        output_dir=folder, remove_printer_callback=True, seed=seed, data_seed=seed)


def grouped_forecast(pipeline, tasks: list[dict], groups: np.ndarray, prediction_length: int, spec: dict) -> np.ndarray:
    """(N, prediction_length) median forecasts with Chronos-2 attention limited to ``groups``.

    Chronos-2 gives the k-th task of a batch group id k; all tasks of an origin are sent in one
    batch and those ids are remapped to ``groups`` before the forward pass.
    """
    import torch

    mapping = torch.as_tensor(np.asarray(groups), dtype=torch.long)
    original, calls = pipeline._predict_batch, []

    def remapped(*, group_ids, **kwargs):
        if int(group_ids.max()) >= len(mapping):
            raise RuntimeError("Tasks of one origin must share a single batch")
        calls.append(1)
        return original(group_ids=mapping.to(group_ids.device)[group_ids], **kwargs)

    pipeline._predict_batch = remapped
    try:
        quantiles, _ = pipeline.predict_quantiles(tasks, prediction_length=prediction_length, quantile_levels=[spec["quantile"]],
                                                  batch_size=int(spec["inference_batch_size"]), cross_learning=False)
    finally:
        del pipeline._predict_batch
    if len(calls) != 1:
        raise RuntimeError(f"Expected one Chronos-2 batch per origin, got {len(calls)}")
    return np.stack([q[0, :, 0].detach().float().cpu().numpy() for q in quantiles])


def forecast(pipeline, wide, nodes, origins, max_horizon, new_config, spec, groups, neighbors=None, permute_seed=None) -> pd.DataFrame:
    rng = np.random.default_rng(permute_seed) if permute_seed is not None else None
    records = []
    for origin in origins:
        permutation = {r: rng.permutation(len(nodes)) for r in RELATIONS} if rng is not None else None
        tasks = inference_tasks(wide, nodes, origin, max_horizon, new_config, neighbors, permutation)
        for node, row in zip(nodes, grouped_forecast(pipeline, tasks, groups, max_horizon + 1, spec)):
            records += [(node, origin, origin + pd.Timedelta(days=s), s, float(v)) for s, v in enumerate(row)]
    return pd.DataFrame(records, columns=["node_id", "forecast_origin", "target_date", "step", "y_pred"])


def forecast_scope(config: Config, mode: str, num_steps: int) -> tuple[list[tuple[int, int]], int, str]:
    """Settings, longest horizon, and cache tag shared by every call of the study.

    Deliberately ignores ``--horizons``: the fine-tune's prediction length and the cached
    forecasts cover the whole study, so running one horizon at a time gives the same model and
    forecasts as running them together.
    """
    settings = study_settings(config, mode)
    longest = max(h for h, _ in settings)
    return settings, longest, f"len{longest + 1}_steps{num_steps}"


def cached(path: Path, compute, force: bool) -> pd.DataFrame:
    if path.exists() and not force:
        return pd.read_parquet(path)
    frame = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--stage", choices=["fit", "nulls"], default="fit")
    p.add_argument("--modes", nargs="+", choices=CHRONOS_MODES, default=list(CHRONOS_MODES))
    p.add_argument("--groupings", nargs="+", choices=GROUPINGS)
    p.add_argument("--settings", choices=["full", "selected", "first"])
    p.add_argument("--horizons", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--draws", type=int)
    p.add_argument("--num-steps", type=int, help="Override fine-tuning steps (smoke tests only)")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    spec, study = new_config["chronos2"], new_config["study"]
    manifest = require_calendar_pipeline()
    selected_groupings = a.groupings or spec["groupings"]
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    settings = study_settings(config, a.settings or study["settings"], a.horizons)
    num_steps = int(a.num_steps or spec["finetune"]["num_steps"])
    scope, max_horizon, tag_scope = forecast_scope(config, a.settings or study["settings"], num_steps)
    all_rows = {}
    for horizon, lag_window in scope:
        frame, _ = load_data(horizon, lag_window)
        all_rows[(horizon, lag_window)] = frame[frame["split"].isin(["val", "test"])].copy()
    origins = sorted({pd.Timestamp(x) for frame in all_rows.values() for x in frame["forecast_origin"]})
    rows = {setting: all_rows[setting] for setting in settings}
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    nodes = sorted(panel["node_id"].astype(str).unique())
    wide = panel_wide(panel, nodes)
    groups = groupings(nodes)
    observed = relation_adjacency(memberships_for(nodes), nodes)
    real_neighbors = neighbor_series(wide["sales_order"], observed)
    boundaries = {k: pd.Timestamp(manifest["split_boundaries"][v]) for k, v in (("train_end", "train_end"), ("validation_end", "validation_end"))}
    cache = study_root() / "cache" / "chronos2" / tag_scope
    finetuned = study_root() / "chronos2_finetuned" / tag_scope
    meta = {**provenance(config, MODULES, ("chronos-forecasting", "peft", "torch", "transformers")), "model_id": spec["model_id"],
            "device": device(spec), "inputs": {"target": "sales_order", "past_only": list(PAST_ONLY_COVARIATES),
                                                "known_future": list(CALENDAR_KEYS)}}
    pipelines: dict[str, object] = {}

    def pipeline(mode: str, seed: int, kind: str):
        key = "zs" if mode == "zs" else f"ft_{kind}_seed{seed}"
        if key not in pipelines:
            pipelines[key] = load_base(spec) if mode == "zs" else fine_tune(
                spec, wide, nodes, new_config, boundaries, max_horizon + 1, seed, finetuned / f"{kind}_seed{seed}", a.force,
                num_steps, real_neighbors if kind == "neighbor" else None)
        return pipelines[key]

    def run(mode: str, seed: int, grouping: str, permute_seed=None) -> pd.DataFrame:
        kind = "neighbor" if grouping == "neighbor" else "base"
        tag = "zs" if mode == "zs" else f"ft_seed{seed}"
        suffix = f"_perm{permute_seed}" if permute_seed is not None else ""
        return cached(cache / f"{tag}_{grouping}{suffix}.parquet", lambda: forecast(
            pipeline(mode, seed, kind), wide, nodes, origins, max_horizon, new_config, spec, groups[grouping],
            real_neighbors if grouping == "neighbor" else None, permute_seed), a.force)

    if a.stage == "fit":
        for mode in a.modes:
            for seed in seeds:
                for grouping in selected_groupings:
                    name = model_name(mode, grouping)
                    if all(run_done(name, h, l, seed) for h, l in settings) and not a.force:
                        continue
                    forecasts = run(mode, seed, grouping)
                    permuted = run(mode, seed, grouping, permute_seed=20261125) if grouping == "neighbor" else None
                    for (horizon, lag_window), frame in rows.items():
                        prediction = np.maximum(attach(frame, forecasts), 0.0)
                        val = frame["split"].eq("val").to_numpy()
                        record = {"trial": 0, "validation_mae": float(np.abs(prediction[val] - frame["target"].to_numpy()[val]).mean())}
                        extra = {}
                        if permuted is not None:
                            shuffled = np.maximum(attach(frame, permuted), 0.0)
                            extra["level1_usage"] = {f"{split}_mae_increase_within_origin_permutation": float(
                                np.abs(shuffled[mask] - frame["target"].to_numpy()[mask]).mean()
                                - np.abs(prediction[mask] - frame["target"].to_numpy()[mask]).mean())
                                for split, mask in (("val", val), ("test", ~val))}
                        write_run(frame, prediction, name, horizon, lag_window, seed, record,
                                  {**meta, "mode": mode, "grouping": grouping, "twin": model_name(mode, "independent"),
                                   "num_steps": None if mode == "zs" else num_steps, "prediction_length": max_horizon + 1,
                                   "deterministic_seed_replicate": mode == "zs", **extra})
                    print(f"{name} seed={seed} written", flush=True)
        return

    draws = int(a.draws if a.draws is not None else study["null_draws"])
    horizons = sorted({h for h, _ in settings})
    refreshed: set[Path] = set()

    def redo(path: Path, wanted: bool) -> bool:
        """Recompute a cache shared by several horizons at most once per call."""
        fresh = wanted and path not in refreshed
        refreshed.add(path)
        return fresh

    for mode in a.modes:
        for grouping in [g for g in selected_groupings if g in ("group", "subgroup", "neighbor")]:
            name = model_name(mode, grouping)
            for horizon, records in null_sources(name, horizons, config, new_config).items():
                for draw in range(draws):
                    record = records[draw % len(records)]
                    seed, lag_window = int(record["seed"]), int(record["lag_window"])
                    frame = all_rows[(horizon, lag_window)]
                    rng = np.random.default_rng(20261125 + draw)
                    if grouping != "neighbor":
                        if null_done(name, "random_groups", horizon, draw, record) and not a.force:
                            continue
                        assignment = random_groups(groups[grouping], rng)
                        path = cache / f"null_{mode}_seed{seed}_{grouping}_draw{draw}.parquet"
                        stale = null_path(name, "random_groups", horizon, draw).exists()  # exists, but from another selected run
                        null = cached(path, lambda: forecast(pipeline(mode, seed, "base"), wide, nodes, origins, max_horizon,
                                                             new_config, spec, assignment), redo(path, a.force or stale))
                        write_null(frame, np.maximum(attach(frame, null), 0.0), name, "random_groups", horizon, draw,
                                   {"source": source_of(record), "assignment": assignment.tolist()})
                        continue
                    for kind in study["null_kinds"]:
                        if null_done(name, kind, horizon, draw, record) and not a.force:
                            continue
                        null_neighbors = neighbor_series(wide["sales_order"], null_adjacency(observed, kind, np.random.default_rng(20261125 + draw)))
                        refit = mode == "ft" and spec["finetune_null_refit"]
                        path = cache / f"null_{mode}_seed{seed}_neighbor_{kind}_draw{draw}.parquet"
                        again = redo(path, a.force or null_path(name, kind, horizon, draw).exists())
                        null = cached(path, lambda: forecast(
                            fine_tune(spec, wide, nodes, new_config, boundaries, max_horizon + 1, seed,
                                      finetuned / f"null_{kind}_draw{draw}_seed{seed}", again, num_steps, null_neighbors)
                            if refit else pipeline(mode, seed, "neighbor"),
                            wide, nodes, origins, max_horizon, new_config, spec, groups["neighbor"], null_neighbors), again)
                        write_null(frame, np.maximum(attach(frame, null), 0.0), name, kind, horizon, draw,
                                   {"source": source_of(record), "refit_on_null_graph": refit})
                    print(f"{name} nulls H={horizon} draw={draw} done", flush=True)


if __name__ == "__main__":
    main()
