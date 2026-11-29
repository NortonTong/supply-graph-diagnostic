"""Shared conventions for the calendar study: every model family on the calendar pipeline.

All families write to one fair-tuning root, ``<calendar pipeline>/study``, using exactly the
layout of the paper's ``run_fair_tuning_sensitivity`` (which the XGBoost family uses
directly):

* ``predictions/<model>/h{H}_l{L}_seed{s}.parquet`` in the paper's prediction contract;
* ``models/<model>/h{H}_l{L}_seed{s}/metrics.csv`` and ``run_manifest.json``, whose
  ``best`` record holds the validation-selected trial (as the paper's XGBoost manifests);
* ``graph_nulls/<model>/<family>/h{H}_draw{k}.parquet`` for Level-3 nulls.

So the paper's own ``best_configs``, ``best_by_horizon``, and
``paired_inference_best_by_horizon`` select and compare every family the same way.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.calendar_features import calendar_frame, day_name, load_new_models_config
from focused_audit.common import OUT, RELATIONS, ROOT, Config, config_fingerprint, file_sha256, prediction_frame, write_json
from focused_audit.run_fair_tuning_sensitivity import completed_run, metric_rows_for, run_paths

PREDICTION_KEYS = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
PREDICTION_COLUMNS = PREDICTION_KEYS + ["seed", "model", "y_true", "y_pred"]
PAST_ONLY_COVARIATES = ("production", "delivery", "factory_issue")
KNOWN_FUTURE_COVARIATES = ("public_holiday", "eid_holiday", "days_from_eid")
REFERENCE = "xgb_tabular"  # xgb_calendar: the calendar pipeline's tabular XGBoost
GNN_ARCHS = ("graphsage", "gat", "rgcn")
CHRONOS_MODES = ("zs", "ft")
CHRONOS_GRAPH = ("all", "group", "subgroup", "neighbor")

FAMILIES: dict[str, dict] = {
    "xgboost": {"models": ["xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"],
                "graph": {"xgb_static_graph": "xgb_tabular", "xgb_neighbor_graph": "xgb_tabular"}},
    "gnn": {"models": [m for a in GNN_ARCHS for m in (a, f"{a}_nograph")],
            "graph": {a: f"{a}_nograph" for a in GNN_ARCHS}},
    "chronos2": {"models": [f"chronos2_{m}_{g}" for m in CHRONOS_MODES for g in ("independent",) + CHRONOS_GRAPH],
                 "graph": {f"chronos2_{m}_{g}": f"chronos2_{m}_independent" for m in CHRONOS_MODES for g in CHRONOS_GRAPH}},
}
BASELINES = ["persistence"]


def study_root() -> Path:
    return OUT / "study"


def family_of(model: str) -> str | None:
    return next((name for name, spec in FAMILIES.items() if model in spec["models"]), None)


def twin_of(model: str) -> str | None:
    family = family_of(model)
    return FAMILIES[family]["graph"].get(model) if family else None


def require_calendar_pipeline() -> dict:
    """Every family must run on the calendar pipeline's feature stores (refuses other folders)."""
    path = OUT / "tuning" / "selected_lag_windows.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python experiments/run_study.py --stage data` first")
    selected = json.loads(path.read_text(encoding="utf-8"))
    horizon, item = next(iter(selected.items()))
    manifest = json.loads((OUT / "features" / f"features_h{horizon}_l{item['lag_window']}.manifest.json").read_text(encoding="utf-8"))
    if manifest.get("variant") != "calendar_augmented":
        raise RuntimeError(f"{OUT} is not the calendar pipeline; run through experiments/run_study.py")
    return manifest


def study_settings(config: Config, mode: str, horizons: list[int] | None = None) -> list[tuple[int, int]]:
    """``full``: every horizon x lag (lag selected on validation, as the paper's equal budget);
    ``selected``: the calendar pipeline's tabular-selected lag; ``first``: first horizon and lag."""
    if mode == "full":
        settings = [(int(h), int(l)) for h in config.horizons for l in config.lag_windows]
    elif mode == "first":
        settings = [(int(config.horizons[0]), int(config.lag_windows[0]))]
    else:
        selected = json.loads((OUT / "tuning" / "selected_lag_windows.json").read_text(encoding="utf-8"))
        settings = sorted((int(h), int(item["lag_window"])) for h, item in selected.items())
    return [s for s in settings if horizons is None or s[0] in horizons]


def git_commit() -> str:
    """HEAD, with ``+dirty`` when tracked code or configuration differs from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "experiments", "*.json"],
                                 cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+dirty" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_versions(*names: str) -> dict[str, str]:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def code_sha256(*modules: str) -> str:
    digest = hashlib.sha256()
    for module in modules:
        digest.update((ROOT / "src" / "focused_audit" / f"{module}.py").read_bytes())
    return digest.hexdigest()


def holiday_calendar_sha256() -> str:
    return file_sha256(ROOT / load_new_models_config()["holiday_calendar"])


def provenance(config: Config, modules: tuple[str, ...], packages: tuple[str, ...]) -> dict:
    return {"git_commit": git_commit(), "config_sha256": config_fingerprint(config), "code_sha256": code_sha256(*modules),
            "holiday_calendar_sha256": holiday_calendar_sha256(), "versions": package_versions(*packages),
            "information_set": "I1 calendar pipeline", "comparator": "xgb_calendar (calendar pipeline xgb_tabular)"}


def run_done(model: str, horizon: int, lag_window: int, seed: int) -> bool:
    return completed_run(study_root(), model, horizon, lag_window, seed)


def write_run(rows: pd.DataFrame, prediction: np.ndarray, model: str, horizon: int, lag_window: int, seed: int,
              best: dict, manifest: dict) -> Path:
    """Predictions, metrics, and manifest in the paper's fair-tuning layout (``rows`` need ``target``)."""
    if len(rows) != len(prediction) or not np.isfinite(np.asarray(prediction, dtype=float)).all():
        raise ValueError(f"{model}: predictions must be finite and match the scored rows (H={horizon}, L={lag_window})")
    frame = prediction_frame(rows, np.asarray(prediction, dtype=float), model, seed)
    pred_path, metrics_path, manifest_path = run_paths(study_root(), model, horizon, lag_window, seed)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    frame[PREDICTION_COLUMNS].to_parquet(pred_path, index=False)
    metric_rows_for(frame, model, horizon, lag_window, seed).to_csv(metrics_path, index=False)
    write_json(manifest_path, {"model": model, "family": family_of(model), "horizon": horizon, "lag_window": lag_window,
                               "seed": seed, "best": {**best, "model": model, "horizon": horizon, "lag_window": lag_window,
                                                      "seed": seed}, **manifest})
    return pred_path


def null_path(model: str, kind: str, horizon: int, draw: int) -> Path:
    return study_root() / "graph_nulls" / model / kind / f"h{horizon}_draw{draw}.parquet"


def write_null(rows: pd.DataFrame, prediction: np.ndarray, model: str, kind: str, horizon: int, draw: int, meta: dict) -> Path:
    frame = prediction_frame(rows, np.asarray(prediction, dtype=float), f"{model}_null_{kind}", draw)
    path = null_path(model, kind, horizon, draw)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[PREDICTION_COLUMNS].to_parquet(path, index=False)
    write_json(path.with_suffix(".manifest.json"), {**meta, "model": model, "kind": kind, "horizon": horizon, "draw": draw})
    return path


def selected_runs(model: str, horizons: list[int], seeds: list[int]) -> dict[int, dict[int, dict]]:
    """Validation-selected (lag, best record) per horizon and seed among a model's completed runs."""
    out: dict[int, dict[int, dict]] = {}
    for horizon in horizons:
        for seed in seeds:
            best = None
            for manifest_path in (study_root() / "models" / model).glob(f"h{horizon}_l*_seed{seed}/run_manifest.json"):
                record = json.loads(manifest_path.read_text(encoding="utf-8"))["best"]
                if best is None or (record["validation_mae"], record["lag_window"]) < (best["validation_mae"], best["lag_window"]):
                    best = record
            if best is not None:
                out.setdefault(horizon, {})[seed] = best
    return out


def as_planned(manifest: dict, config: Config, new_config: dict) -> bool:
    """Whether a run used the pre-registered search (smoke and shortened runs do not count)."""
    model, family = manifest["model"], family_of(manifest["model"])
    if family in ("xgboost", "gnn") and manifest.get("fair_tuning_budget") != int(config.fair_tuning_budget):
        return False
    if family == "gnn" and any(manifest.get(k) != int(new_config["gnn"][k]) for k in ("epochs", "patience")):
        return False
    if model.startswith("chronos2_ft_") and manifest.get("num_steps") != int(new_config["chronos2"]["finetune"]["num_steps"]):
        return False
    return True


def completeness(root: Path, config: Config, new_config: dict) -> pd.DataFrame:
    """Per model and horizon: planned runs (every lag of the study settings x every seed) done as planned."""
    planned = study_settings(config, new_config["study"]["settings"])
    models = [m for spec in FAMILIES.values() for m in spec["models"]] + BASELINES
    rows = []
    for model in models:
        for horizon in [int(h) for h in config.horizons]:
            lags = [l for h, l in planned if h == horizon]
            done = 0
            for lag_window in lags:
                for seed in config.seeds:
                    if completed_run(root, model, horizon, lag_window, int(seed)):
                        manifest = json.loads(run_paths(root, model, horizon, lag_window, int(seed))[2].read_text(encoding="utf-8"))
                        done += as_planned({**manifest, "model": model}, config, new_config)
            rows.append({"family": family_of(model) or "baseline", "model": model, "horizon": horizon,
                         "planned": len(lags) * len(config.seeds), "done": int(done)})
    out = pd.DataFrame(rows)
    out["complete"] = out["planned"].gt(0) & out["done"].eq(out["planned"])
    return out


def null_sources(model: str, horizons: list[int], config: Config, new_config: dict) -> dict[int, list[dict]]:
    """Per horizon, the validation-selected record of each seed, which the null draws reuse in turn.

    Always the study's own seeds (never a ``--seeds`` subset), and only once every planned run of
    the model at that horizon is done: a null made earlier could copy a configuration or lag that
    validation does not select in the end.
    """
    status = completeness(study_root(), config, new_config)
    ready = set(status[status["model"].eq(model) & status["complete"]]["horizon"])
    out = {}
    for horizon in horizons:
        if horizon not in ready:
            print(f"{model} H={horizon}: nulls wait until every planned lag and seed is done", flush=True)
            continue
        by_seed = selected_runs(model, [horizon], [int(s) for s in config.seeds])[horizon]
        out[horizon] = [by_seed[int(s)] for s in config.seeds]
    return out


def source_of(record: dict) -> dict:
    return {k: record[k] for k in ("seed", "lag_window", "trial", "validation_mae")}


def null_done(model: str, kind: str, horizon: int, draw: int, record: dict) -> bool:
    """A null draw is reusable only if it was made from the currently selected run."""
    manifest = null_path(model, kind, horizon, draw).with_suffix(".manifest.json")
    return (null_path(model, kind, horizon, draw).exists() and manifest.exists()
            and json.loads(manifest.read_text(encoding="utf-8")).get("source") == source_of(record))


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["node_id"] = out["node_id"].astype(str)
    for column in ("forecast_origin", "target_date"):
        out[column] = pd.to_datetime(out[column]).astype("datetime64[ns]")
    return out


def attach(rows: pd.DataFrame, forecasts: pd.DataFrame) -> np.ndarray:
    """Forecasts (node, origin, target_date, y_pred) aligned to scored rows; every row must be covered."""
    keyed = _keys(rows[["node_id", "forecast_origin", "target_date"]]).merge(
        _keys(forecasts[["node_id", "forecast_origin", "target_date", "y_pred"]]),
        on=["node_id", "forecast_origin", "target_date"], how="left", validate="one_to_one")
    if keyed["y_pred"].isna().any():
        raise ValueError(f"{int(keyed['y_pred'].isna().sum())} scored rows have no forecast")
    return keyed["y_pred"].to_numpy(float)


def panel_wide(panel: pd.DataFrame, nodes: list[str]) -> dict[str, pd.DataFrame]:
    wide = {}
    for operation in ("sales_order",) + PAST_ONLY_COVARIATES:
        table = panel.pivot(index="date", columns="node_id", values=operation).sort_index()
        table.index = pd.DatetimeIndex(table.index)
        wide[operation] = table[nodes].astype(float)
    return wide


def future_dates(origin: pd.Timestamp, max_horizon: int) -> pd.DatetimeIndex:
    """Dates origin, origin+1, ..., origin+max_horizon; step H is the target origin+H."""
    return pd.date_range(origin, origin + pd.Timedelta(days=max_horizon), freq="D")


def chronos_inputs(wide: dict[str, pd.DataFrame], nodes: list[str], origin: pd.Timestamp, max_horizon: int,
                   config: dict) -> list[dict]:
    """One Chronos-2 task per product with history strictly before the origin."""
    history = wide["sales_order"].index[wide["sales_order"].index < origin]
    if len(history) == 0:
        raise ValueError(f"No history before origin {origin.date()}")
    future = future_dates(origin, max_horizon)
    past_calendar, next_calendar = calendar_frame(history, config), calendar_frame(future, config)
    tasks = []
    for node in nodes:
        past = {op: wide[op].loc[history, node].to_numpy(np.float32) for op in PAST_ONLY_COVARIATES}
        past["day_name"] = day_name(history)
        future_cov = {"day_name": day_name(future)}
        for column in KNOWN_FUTURE_COVARIATES:
            past[column] = past_calendar[column].to_numpy(np.float32)
            future_cov[column] = next_calendar[column].to_numpy(np.float32)
        tasks.append({"target": wide["sales_order"].loc[history, node].to_numpy(np.float32),
                      "past_covariates": past, "future_covariates": future_cov})
    return tasks


def neighbor_series(sales: pd.DataFrame, adjacency: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    """The paper's neighbor block as series: per relation, date x product mean sales of neighbours
    (NaN when a product has none). Row t holds day t; inputs at origin t only use rows < t."""
    values = sales.to_numpy(float)
    out = {}
    for relation in RELATIONS:
        matrix = adjacency[relation]
        counts = matrix.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = (values @ matrix.T) / counts[None, :]
        mean[:, counts == 0] = np.nan
        out[relation] = pd.DataFrame(mean, index=sales.index, columns=sales.columns)
    return out
