from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "focused_audit"
RELATIONS = ("group", "sub_group", "plant", "storage_location")
OPERATIONS = ("sales_order", "production", "delivery", "factory_issue")
KEY_COLUMNS = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split", "seed"]


@dataclass(frozen=True)
class Config:
    horizons: tuple[int, ...]
    lag_windows: tuple[int, ...]
    temporal_type: str
    train_ratio: float
    validation_ratio: float
    test_ratio: float
    neighbor_lags: tuple[int, ...]
    seeds: tuple[int, ...]
    tuning_seed: int
    bootstrap_replicates: int
    bootstrap_block_length: int
    practical_improvement: float
    xgb_search: dict[str, list[Any]]

    @classmethod
    def load(cls, path: Path) -> "Config":
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key in ("horizons", "lag_windows", "neighbor_lags", "seeds"):
            raw[key] = tuple(raw[key])
        if not np.isclose(raw["train_ratio"] + raw["validation_ratio"] + raw["test_ratio"], 1.0):
            raise ValueError("train/validation/test ratios must sum to 1")
        if raw["temporal_type"] != "unit":
            raise ValueError("The focused audit supports temporal_type='unit' only")
        return cls(**raw)


def config_path(value: str | Path | None = None) -> Path:
    return Path(value) if value else ROOT / "focused_audit_config.json"


def ensure_requested(config: Config, horizon: int, lag_window: int) -> None:
    if horizon not in config.horizons or lag_window not in config.lag_windows:
        raise ValueError(f"Unsupported (H,L)=({horizon},{lag_window})")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str), encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def config_fingerprint(config: Config) -> str:
    payload=json.dumps(asdict(config),sort_keys=True,separators=(",",":"),default=list).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def frame_fingerprint(frame: pd.DataFrame, columns: list[str]) -> str:
    ordered = frame.sort_values(columns).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(ordered[columns], index=False).values.tobytes()).hexdigest()


def refuse_overwrite(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to replace it")


def feature_path(horizon: int, lag_window: int) -> Path:
    return OUT / "features" / f"features_h{horizon}_l{lag_window}.parquet"


def manifest_path(horizon: int, lag_window: int) -> Path:
    return OUT / "features" / f"features_h{horizon}_l{lag_window}.manifest.json"


def prediction_path(model: str, horizon: int, lag_window: int, seed: int) -> Path:
    return OUT / "predictions" / model / f"h{horizon}_l{lag_window}_seed{seed}.parquet"


def model_dir(model: str, horizon: int, lag_window: int, seed: int) -> Path:
    return OUT / "models" / model / f"h{horizon}_l{lag_window}_seed{seed}"


def load_manifest(horizon: int, lag_window: int) -> dict[str, Any]:
    path = manifest_path(horizon, lag_window)
    if not path.exists():
        raise FileNotFoundError(f"Missing feature manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_frame(source: pd.DataFrame, predictions: np.ndarray, model: str, seed: int) -> pd.DataFrame:
    out = source[["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split", "target"]].copy()
    out["seed"] = seed
    out["model"] = model
    out["y_true"] = out.pop("target").astype(float)
    out["y_pred"] = np.maximum(np.asarray(predictions, dtype=float), 0.0)
    return out
