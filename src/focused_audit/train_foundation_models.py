"""Zero-shot, covariate-aware foundation models: ``chronos2`` and ``tabpfn_ts``.

* ``chronos2``: Chronos-2 with past-only operations (production, delivery, factory issue)
  and known-future calendar covariates. Each origin is one call over all 40 products, so
  cross-learning (when selected) only mixes products at the same origin, matching the
  paper's GNN snapshot contract. Independent and cross-learning modes are chosen per
  horizon on validation MAE, as the paper selects GNN settings.
* ``tabpfn_ts``: TabPFN-TS (TabPFN-v2 backbone) per product with its default temporal
  features and the known-future calendar covariates. TabPFN-TS cannot use past-only
  covariates, so the three other operations are not inputs.

For origin t both models see history up to t-1 only and forecast t ... t+max(H); the
prediction for horizon H is step H. Nothing is fitted, so no training rows are used.
Chronos-2 is deterministic and its predictions are replicated for seeds 0-2; TabPFN-TS
is run once per seed with that seed as its random state.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import load_new_models_config
from focused_audit.common import OUT, Config, config_path, feature_path, file_sha256, write_json
from focused_audit.modeling import load_data
from focused_audit.new_models import (KNOWN_FUTURE_COVARIATES, PAST_ONLY_COVARIATES, chronos_inputs, code_sha256,
                                      foundation_cache_path, holiday_calendar_sha256, package_versions, panel_wide,
                                      tabpfn_frames, write_predictions)

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")


def selected_settings(value: str | None) -> list[tuple[int, int]]:
    if value:
        return [tuple(int(x) for x in item.split(":")) for item in value.split(",")]
    payload = json.loads((OUT / "tuning" / "selected_lag_windows.json").read_text(encoding="utf-8"))
    return sorted((int(h), int(item["lag_window"])) for h, item in payload.items())


def scored_rows(settings: list[tuple[int, int]]) -> dict[tuple[int, int], pd.DataFrame]:
    rows = {}
    for horizon, lag_window in settings:
        frame, _ = load_data(horizon, lag_window)
        rows[(horizon, lag_window)] = frame[frame["split"].isin(["val", "test"])].copy()
    return rows


def run_chronos2(wide, nodes, origins, max_horizon, new_config, mode: str) -> pd.DataFrame:
    import torch
    from chronos import Chronos2Pipeline

    spec = new_config["chronos2"]
    torch.manual_seed(0)
    pipeline = Chronos2Pipeline.from_pretrained(spec["model_id"], device_map=spec["device"])
    records = []
    for i, origin in enumerate(origins):
        tasks = chronos_inputs(wide, nodes, origin, max_horizon, new_config)
        quantiles, _ = pipeline.predict_quantiles(tasks, prediction_length=max_horizon + 1, quantile_levels=[spec["quantile"]],
                                                  batch_size=int(spec["batch_size"]), cross_learning=mode == "cross_learning")
        for node, forecast in zip(nodes, quantiles):
            values = forecast[0, :, 0].float().numpy()
            for step, value in enumerate(values):
                records.append((node, origin, origin + pd.Timedelta(days=step), step, float(value)))
        if i % 20 == 0:
            print(f"chronos2[{mode}] origin {i + 1}/{len(origins)} {origin.date()}", flush=True)
    return pd.DataFrame(records, columns=["node_id", "forecast_origin", "target_date", "step", "y_pred"])


def run_tabpfn_ts(wide, nodes, origins, max_horizon, new_config, seed: int, partial: Path | None = None) -> pd.DataFrame:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline

    spec = new_config["tabpfn_ts"]
    default = TabPFNRegressor.create_default_for_version(ModelVersion(spec["model_version"]))
    pipeline = TabPFNTSPipeline(max_context_length=int(spec["max_context_length"]), tabpfn_mode=TabPFNMode.LOCAL,
                                tabpfn_output_selection=spec["output_selection"],
                                tabpfn_model_config={"model_path": default.model_path, "n_estimators": default.n_estimators,
                                                     "random_state": seed})
    # Resumable: completed origins are checkpointed so an interrupted run continues where it stopped.
    frames = [pd.read_parquet(partial)] if partial is not None and partial.exists() else []
    done = set(pd.to_datetime(frames[0]["forecast_origin"])) if frames else set()
    for i, origin in enumerate(origins):
        if origin in done:
            continue
        context, future = tabpfn_frames(wide, nodes, origin, max_horizon, new_config)
        forecast = pipeline.predict_df(context, future_df=future, quantiles=[0.5]).reset_index()
        forecast = forecast.rename(columns={"timestamp": "target_date", "target": "y_pred"})
        forecast["forecast_origin"] = origin
        forecast["node_id"] = forecast["item_id"].astype(str)
        forecast["target_date"] = pd.to_datetime(forecast["target_date"])
        forecast["step"] = (forecast["target_date"] - origin).dt.days
        frames.append(forecast[["node_id", "forecast_origin", "target_date", "step", "y_pred"]])
        if partial is not None:
            frames = [pd.concat(frames, ignore_index=True)]
            partial.parent.mkdir(parents=True, exist_ok=True)
            frames[0].to_parquet(partial, index=False)
        if i % 10 == 0:
            print(f"tabpfn_ts[seed {seed}] origin {i + 1}/{len(origins)} {origin.date()}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    if set(pd.to_datetime(out["forecast_origin"])) != set(origins):
        raise RuntimeError("TabPFN-TS did not produce forecasts for every requested origin")
    return out


def cached(model: str, variant: str, compute, force: bool, provenance: dict) -> pd.DataFrame:
    path = foundation_cache_path(model, variant)
    if path.exists() and not force:
        return pd.read_parquet(path)
    started = time.time()
    forecasts = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(path, index=False)
    write_json(path.with_suffix(".manifest.json"), {**provenance, "variant": variant, "rows": len(forecasts),
                                                     "seconds": round(time.time() - started, 1)})
    return forecasts


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["node_id"] = out["node_id"].astype(str)
    for column in ("forecast_origin", "target_date"):
        out[column] = pd.to_datetime(out[column]).astype("datetime64[ns]")
    return out


def attach(rows: pd.DataFrame, forecasts: pd.DataFrame) -> np.ndarray:
    keyed = _keys(rows[["node_id", "forecast_origin", "target_date"]]).merge(
        _keys(forecasts[["node_id", "forecast_origin", "target_date", "y_pred"]]),
        on=["node_id", "forecast_origin", "target_date"], how="left", validate="one_to_one")
    if keyed["y_pred"].isna().any():
        raise ValueError(f"{int(keyed['y_pred'].isna().sum())} scored rows have no foundation-model forecast")
    return keyed["y_pred"].to_numpy(float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=config_path())
    p.add_argument("--new-models-config", type=Path)
    p.add_argument("--model", choices=["chronos2", "tabpfn_ts"], required=True)
    p.add_argument("--settings", help="Comma list of H:L pairs; defaults to the tabular-selected lag windows")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--force", action="store_true", help="Recompute cached forecasts")
    a = p.parse_args()
    config, new_config = Config.load(a.config), load_new_models_config(a.new_models_config)
    seeds = a.seeds if a.seeds is not None else list(config.seeds)
    settings = selected_settings(a.settings)
    rows = scored_rows(settings)
    origins = sorted({pd.Timestamp(x) for frame in rows.values() for x in frame["forecast_origin"]})
    max_horizon = max(h for h, _ in settings)
    panel = pd.read_parquet(OUT / "preprocessed" / "panel.parquet")
    nodes = sorted(panel["node_id"].astype(str).unique())
    wide = panel_wide(panel, nodes)
    provenance = {"model": a.model, "origins": len(origins), "first_origin": str(origins[0].date()),
                  "last_origin": str(origins[-1].date()), "max_horizon": max_horizon, "products": len(nodes),
                  "holiday_calendar_sha256": holiday_calendar_sha256(),
                  "panel_sha256": file_sha256(OUT / "preprocessed" / "panel.parquet"),
                  "code_sha256": code_sha256("calendar_features", "new_models", "train_foundation_models")}
    common = {"contract": "zero_shot", "history_stops_at": "origin - 1 day", "fitted_on_training_rows": False,
              "known_future_covariates": ["day_name"] + list(KNOWN_FUTURE_COVARIATES),
              "holiday_calendar_sha256": provenance["holiday_calendar_sha256"]}

    if a.model == "chronos2":
        spec = new_config["chronos2"]
        provenance["versions"] = package_versions("chronos-forecasting", "torch", "transformers")
        forecasts = {mode: cached("chronos2", mode, lambda m=mode: run_chronos2(wide, nodes, origins, max_horizon, new_config, m),
                                  a.force, {**provenance, "model_id": spec["model_id"]}) for mode in spec["modes"]}
        selection = {}
        for (horizon, lag_window), frame in rows.items():
            val = frame[frame["split"].eq(spec["selection_split"])]
            scores = {mode: float(np.abs(attach(val, f) - val["target"].to_numpy(float)).mean()) for mode, f in forecasts.items()}
            chosen = min(scores, key=scores.get)
            selection[str(horizon)] = {"lag_window": lag_window, "selected_mode": chosen, "validation_mae": scores}
            for seed in seeds:
                write_predictions(frame, attach(frame, forecasts[chosen]), "chronos2", horizon, lag_window, seed, {
                    **common, "model_id": spec["model_id"], "mode": chosen, "quantile": spec["quantile"],
                    "past_only_covariates": list(PAST_ONLY_COVARIATES), "mode_selection": scores,
                    "deterministic_seed_replicate": True, "versions": provenance["versions"],
                    "feature_store_sha256": file_sha256(feature_path(horizon, lag_window))})
        write_json(OUT / "tuning" / "chronos2_selected_mode.json", selection)
        print(json.dumps(selection, indent=2))
    else:
        spec = new_config["tabpfn_ts"]
        provenance["versions"] = package_versions("tabpfn", "tabpfn-time-series", "torch")
        for seed in seeds:
            partial = foundation_cache_path("tabpfn_ts", f"seed{seed}").with_suffix(".partial.parquet")
            if a.force and partial.exists():
                partial.unlink()
            forecasts = cached("tabpfn_ts", f"seed{seed}",
                               lambda s=seed, p=partial: run_tabpfn_ts(wide, nodes, origins, max_horizon, new_config, s, p),
                               a.force, {**provenance, "model_version": spec["model_version"], "seed": seed})
            partial.unlink(missing_ok=True)
            for (horizon, lag_window), frame in rows.items():
                write_predictions(frame, attach(frame, forecasts), "tabpfn_ts", horizon, lag_window, seed, {
                    **common, "model_version": spec["model_version"], "output_selection": spec["output_selection"],
                    "past_only_covariates": [], "versions": provenance["versions"],
                    "feature_store_sha256": file_sha256(feature_path(horizon, lag_window))})
        print(f"tabpfn_ts predictions written for seeds {seeds}")


if __name__ == "__main__":
    main()
