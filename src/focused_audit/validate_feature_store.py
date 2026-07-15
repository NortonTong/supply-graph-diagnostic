from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from focused_audit.common import Config, config_path, ensure_requested, feature_path, frame_fingerprint, load_manifest

def validate(horizon: int, lag_window: int) -> dict:
    path = feature_path(horizon, lag_window); frame = pd.read_parquet(path); manifest = load_manifest(horizon, lag_window)
    keys = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
    if frame.duplicated(keys).any(): raise ValueError("Duplicate feature-store row keys")
    if not np.isfinite(frame.target).all(): raise ValueError("Non-finite targets")
    groups = manifest["feature_groups"]; flattened = [c for cols in groups.values() for c in cols]
    if len(flattened) != len(set(flattened)): raise ValueError("Feature groups overlap")
    missing = sorted(set(flattened) - set(frame.columns))
    if missing: raise ValueError(f"Manifest columns missing: {missing}")
    train_end = pd.Timestamp(manifest["split_boundaries"]["train_end"]); val_end = pd.Timestamp(manifest["split_boundaries"]["validation_end"])
    expected = np.select([frame.target_date <= train_end, frame.target_date <= val_end], ["train", "val"], default="test")
    if not np.array_equal(expected, frame.split.to_numpy()): raise ValueError("Target-date split invariant failed")
    fingerprint = frame_fingerprint(frame, keys)
    if fingerprint != manifest["row_fingerprint"]: raise ValueError("Row fingerprint mismatch")
    if not all("lag0" not in c for c in flattened): raise ValueError("A time-t temporal feature was found")
    return {"rows": len(frame), "features": len(flattened), "fingerprint": fingerprint, "status": "ok"}

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=config_path()); parser.add_argument("--horizon", type=int, required=True); parser.add_argument("--lag-window", type=int, required=True); parser.add_argument("--force", action="store_true")
    args = parser.parse_args(); config = Config.load(args.config); ensure_requested(config, args.horizon, args.lag_window); print(json.dumps(validate(args.horizon, args.lag_window), indent=2))
if __name__ == "__main__": main()
