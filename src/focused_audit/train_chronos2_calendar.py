"""Chronos-2 v2 in the calendar pipeline: zero-shot and LoRA fine-tuned, with graph-defined attention groups.

Runs in the calendar pipeline's folder (``FOCUSED_AUDIT_OUT``, default
``data/focused_audit_calendar``), so its rows, split, and selected lag windows are the
ones of ``xgb_calendar`` (the calendar pipeline's tabular XGBoost), its only comparator.

Inputs per product: sales history; past-only production, delivery, and factory issue; and
the calendar features as known-future covariates (weekday name, public holiday, Eid holiday,
days from Eid). For origin t, history stops at t-1 and the forecast for horizon H is step H.

Pre-registered variants (``new_models_config.json`` -> ``chronos2_calendar``), all reported:

* modes: ``zs`` (zero-shot) and ``ft`` (LoRA fine-tuned on SG-24);
* attention groupings at inference: ``independent`` (each product alone; the no-graph
  twin), ``all`` (all 40 products), ``group`` (same product group), ``subgroup`` (same
  sub-group); model names ``chronos2_<mode>_<grouping>``;
* Level-3 nulls for ``group`` and ``subgroup``: random groupings with the same group sizes.

Fine-tuning uses each product's series up to the training end date. Validation uses the
last ``max(H) + 1`` days up to the validation end date, and the checkpoint with the best
validation loss is kept, so the test period is never used. One fine-tune per seed is shared
by all groupings, so groupings differ only in which products attend to each other.
Zero-shot Chronos-2 is deterministic and its forecast is replicated for seeds 0-2.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import calendar_frame, day_name, load_new_models_config
from focused_audit.common import OUT, Config, config_path, feature_path, file_sha256, write_json
from focused_audit.graph_structures import group_assignment, memberships_for, random_groups
from focused_audit.new_models import (KNOWN_FUTURE_COVARIATES, PAST_ONLY_COVARIATES, PREDICTION_COLUMNS, chronos_inputs,
                                      code_sha256, holiday_calendar_sha256, package_versions, panel_wide, write_predictions)
from focused_audit.train_foundation_models import attach, scored_rows, selected_settings

MODES = ("zs", "ft")
GRAPH_GROUPINGS = ("group", "subgroup")
CALENDAR_KEYS = ("day_name",) + KNOWN_FUTURE_COVARIATES


def model_name(mode: str, grouping: str) -> str:
    return f"chronos2_{mode}_{grouping}"


def groupings(nodes: list[str]) -> dict[str, np.ndarray]:
    memberships = memberships_for(nodes)
    return {"independent": np.arange(len(nodes)), "all": np.zeros(len(nodes), dtype=np.int64),
            "group": group_assignment(memberships, nodes, "group"),
            "subgroup": group_assignment(memberships, nodes, "sub_group")}


def device(spec: dict) -> str:
    import torch

    if spec["device"] != "auto":
        return spec["device"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"


def require_calendar_pipeline() -> dict:
    """The comparator rows come from the calendar pipeline; refuse to run elsewhere."""
    path = OUT / "tuning" / "selected_lag_windows.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run experiments/run_calendar_audit_experiment.py --core-only first")
    selected = json.loads(path.read_text(encoding="utf-8"))
    horizon, item = next(iter(selected.items()))
    manifest = json.loads((OUT / "features" / f"features_h{horizon}_l{item['lag_window']}.manifest.json").read_text(encoding="utf-8"))
    if manifest.get("variant") != "calendar_augmented":
        raise RuntimeError(f"{OUT} is not the calendar pipeline: set FOCUSED_AUDIT_OUT to its folder "
                           "(experiments/run_chronos2_calendar_experiment.py does this)")
    return manifest


def training_inputs(wide: dict, nodes: list[str], end: pd.Timestamp, new_config: dict) -> list[dict]:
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
    return tasks


def load_base(spec: dict):
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained(spec["model_id"], device_map=device(spec))


def fine_tune(spec: dict, wide, nodes, new_config, boundaries: dict, prediction_length: int, seed: int, folder: Path,
              force: bool, num_steps: int | None):
    """LoRA fine-tune on training dates, best checkpoint by validation loss; cached per seed."""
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
    base = load_base(spec)
    tuned = base.fit(training_inputs(wide, nodes, boundaries["train_end"], new_config), prediction_length=prediction_length,
                     validation_inputs=training_inputs(wide, nodes, boundaries["validation_end"], new_config),
                     finetune_mode=ft["mode"], lora_config={"r": ft["lora_r"], "lora_alpha": ft["lora_alpha"],
                                                            "target_modules": ["self_attention.q", "self_attention.v",
                                                                               "self_attention.k", "self_attention.o",
                                                                               "output_patch_embedding.output_layer"]},
                     learning_rate=ft["learning_rate"], num_steps=int(num_steps or ft["num_steps"]),
                     batch_size=int(ft["batch_size"]), output_dir=folder, remove_printer_callback=True,
                     seed=seed, data_seed=seed)
    return tuned


def grouped_forecast(pipeline, tasks: list[dict], groups: np.ndarray, prediction_length: int, spec: dict) -> np.ndarray:
    """(N, prediction_length) median forecasts; Chronos-2 attention limited to ``groups``.

    Chronos-2 gives the k-th task of a batch group id k; all tasks of an origin are sent in one
    batch and those ids are remapped to ``groups`` before the forward pass.
    """
    import torch

    mapping = torch.as_tensor(np.asarray(groups), dtype=torch.long)
    original = pipeline._predict_batch
    calls = []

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


def forecast(pipeline, wide, nodes, origins, max_horizon, new_config, spec, groups: np.ndarray) -> pd.DataFrame:
    records = []
    for origin in origins:
        values = grouped_forecast(pipeline, chronos_inputs(wide, nodes, origin, max_horizon, new_config), groups, max_horizon + 1, spec)
        for node, row in zip(nodes, values):
            records += [(node, origin, origin + pd.Timedelta(days=s), s, float(v)) for s, v in enumerate(row)]
    return pd.DataFrame(records, columns=["node_id", "forecast_origin", "target_date", "step", "y_pred"])


def cached(path: Path, compute, force: bool) -> pd.DataFrame:
    if path.exists() and not force:
        return pd.read_parquet(path)
    frame = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame


def write_null(frame: pd.DataFrame, forecasts: pd.DataFrame, model: str, horizon: int, lag_window: int, draw: int,
               meta: dict) -> None:
    out = frame[["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]].copy()
    out["seed"], out["model"] = draw, f"{model}_null_random_groups"
    out["y_true"], out["y_pred"] = frame["target"].astype(float).to_numpy(), np.maximum(attach(frame, forecasts), 0.0)
    path = OUT / "graph_nulls" / model / "random_groups" / f"h{horizon}_l{lag_window}_draw{draw}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out[PREDICTION_COLUMNS].to_parquet(path, index=False)
    write_json(path.with_suffix(".manifest.json"), {**meta, "draw": draw})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--settings", help="Comma list of H:L pairs; defaults to the calendar pipeline's selected lag windows")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--draws", type=int, help="Random-group null draws (default from config)")
    p.add_argument("--num-steps", type=int, help="Override fine-tuning steps (smoke tests only)")
    p.add_argument("--force", action="store_true", help="Recompute cached forecasts and fine-tunes")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    spec = new_config["chronos2_calendar"]
    manifest = require_calendar_pipeline()
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    draws = a.draws if a.draws is not None else int(spec["null_draws"])
    settings = selected_settings(a.settings)
    rows = scored_rows(settings)
    origins = sorted({pd.Timestamp(x) for frame in rows.values() for x in frame["forecast_origin"]})
    max_horizon = max(h for h, _ in settings)
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    nodes = sorted(panel["node_id"].astype(str).unique())
    wide = panel_wide(panel, nodes)
    groups = groupings(nodes)
    boundaries = {k: pd.Timestamp(v) for k, v in {"train_end": manifest["split_boundaries"]["train_end"],
                                                  "validation_end": manifest["split_boundaries"]["validation_end"]}.items()}
    cache = OUT / "foundation_cache" / "chronos2_calendar"
    provenance = {"model_id": spec["model_id"], "configuration": spec, "device": device(spec), "origins": len(origins),
                  "inputs": {"target": "sales_order", "past_only": list(PAST_ONLY_COVARIATES), "known_future": list(CALENDAR_KEYS)},
                  "split_boundaries": {k: str(v.date()) for k, v in boundaries.items()},
                  "holiday_calendar_sha256": holiday_calendar_sha256(), "comparator": "xgb_calendar (calendar pipeline xgb_tabular)",
                  "code_sha256": code_sha256("new_models", "train_chronos2_calendar"),
                  "versions": package_versions("chronos-forecasting", "peft", "torch", "transformers")}

    def write_all(mode: str, seed_forecasts: dict[int, dict[str, pd.DataFrame]], extra: dict) -> None:
        for (horizon, lag_window), frame in rows.items():
            meta = {**provenance, **extra, "feature_store_sha256": file_sha256(feature_path(horizon, lag_window))}
            for seed in seeds:
                for grouping, forecasts in seed_forecasts[seed].items():
                    write_predictions(frame, attach(frame, forecasts), model_name(mode, grouping), horizon, lag_window, seed,
                                      {**meta, "mode": mode, "grouping": grouping, "twin": model_name(mode, "independent")})

    def write_nulls(mode: str, pipeline_for_draw) -> None:
        for grouping in GRAPH_GROUPINGS:
            for draw in range(draws):
                assignment = random_groups(groups[grouping], np.random.default_rng(20261126 + draw))
                pipeline = pipeline_for_draw(draw)
                null = cached(cache / f"{mode}_null_{grouping}_draw{draw}.parquet",
                              lambda: forecast(pipeline, wide, nodes, origins, max_horizon, new_config, spec, assignment), a.force)
                for (horizon, lag_window), frame in rows.items():
                    write_null(frame, null, model_name(mode, grouping), horizon, lag_window, draw,
                               {**provenance, "mode": mode, "grouping": grouping, "assignment": assignment.tolist()})

    if "zs" in a.modes:
        pipeline = load_base(spec)
        forecasts = {g: cached(cache / f"zs_{g}.parquet",
                               lambda g=g: forecast(pipeline, wide, nodes, origins, max_horizon, new_config, spec, groups[g]), a.force)
                     for g in spec["groupings"]}
        write_all("zs", {seed: forecasts for seed in seeds}, {"deterministic_seed_replicate": True})
        write_nulls("zs", lambda draw: pipeline)
        print("Chronos-2 zero-shot variants written", flush=True)
    if "ft" in a.modes:
        tuned = {seed: fine_tune(spec, wide, nodes, new_config, boundaries, max_horizon + 1, seed,
                                 OUT / "chronos2_calendar_finetuned" / f"seed{seed}", a.force, a.num_steps) for seed in seeds}
        per_seed = {seed: {g: cached(cache / f"ft_seed{seed}_{g}.parquet",
                                     lambda s=seed, g=g: forecast(tuned[s], wide, nodes, origins, max_horizon, new_config, spec, groups[g]),
                                     a.force) for g in spec["groupings"]} for seed in seeds}
        write_all("ft", per_seed, {"finetune": spec["finetune"], "num_steps_used": int(a.num_steps or spec["finetune"]["num_steps"])})
        write_nulls("ft", lambda draw: tuned[seeds[draw % len(seeds)]])
        print("Chronos-2 fine-tuned variants written", flush=True)


if __name__ == "__main__":
    main()
