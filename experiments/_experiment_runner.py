from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CONFIG = ROOT / "focused_audit_config.json"
DEFAULT_SETTINGS = [(7, 30), (14, 30), (30, 7)]
DEFAULT_SEEDS = [0, 1, 2]


def env() -> dict[str, str]:
    values = os.environ.copy()
    values["PYTHONPATH"] = str(SRC) + os.pathsep + values.get("PYTHONPATH", "")
    return values


def run_module(module: str, *arguments: str) -> None:
    command = [sys.executable, "-m", f"focused_audit.{module}", *arguments]
    print(" ".join(command))
    subprocess.run(command, cwd=ROOT, env=env(), check=True)


def force_args(force: bool) -> tuple[str, ...]:
    return ("--force",) if force else ()


def settings_arg(settings: list[tuple[int, int]] | None = None) -> str:
    pairs = settings if settings is not None else selected_settings()
    return ",".join(f"{horizon}:{lag_window}" for horizon, lag_window in pairs)


def seeds_arg(seeds: list[int] | None = None) -> str:
    values = seeds if seeds is not None else DEFAULT_SEEDS
    return ",".join(str(seed) for seed in values)


def selected_settings() -> list[tuple[int, int]]:
    selected_path = ROOT / "data" / "focused_audit" / "tuning" / "selected_lag_windows.json"
    if not selected_path.exists():
        return list(DEFAULT_SETTINGS)
    payload = json.loads(selected_path.read_text(encoding="utf-8"))
    return sorted((int(horizon), int(item["lag_window"])) for horizon, item in payload.items())


def ensure_main_benchmark(force: bool = False, controls: bool = False, xai: bool = False) -> None:
    summary = ROOT / "data" / "focused_audit" / "paper_outputs" / "main_results_summary.csv"
    if summary.exists() and not force:
        return
    args = ["--config", str(CONFIG), *force_args(force)]
    if controls:
        args.append("--controls")
    if xai:
        args.append("--xai")
    run_module("run_focused_audit", *args)


def run_final_analysis(
    *tasks: str,
    bootstrap_reps: int = 10000,
    bootstrap_block: int = 7,
    shap_sample: int = 2000,
    seeds: list[int] | None = None,
) -> None:
    run_module(
        "final_paper_analysis",
        "--tasks",
        *tasks,
        "--settings",
        settings_arg(),
        "--seeds",
        seeds_arg(seeds),
        "--bootstrap-reps",
        str(bootstrap_reps),
        "--bootstrap-block",
        str(bootstrap_block),
        "--shap-sample",
        str(shap_sample),
    )


def ensure_selected_feature_stores(force: bool = False) -> None:
    common = ("--config", str(CONFIG))
    run_module("validate_raw_data", *common)
    run_module("build_panel", *common, *force_args(force))
    run_module("build_projected_graph", *common, *force_args(force))
    for horizon, lag_window in DEFAULT_SETTINGS:
        run_module("build_feature_store", *common, "--horizon", str(horizon), "--lag-window", str(lag_window), *force_args(force))
        run_module("validate_feature_store", *common, "--horizon", str(horizon), "--lag-window", str(lag_window))
