from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from focused_audit.common import Config, OUT, config_fingerprint, config_path, ensure_requested, file_sha256, refuse_overwrite, write_json
from focused_audit.modeling import columns_for, load_data, matrix, parameter_grid, require_xgboost


def make_expanding_folds(
    dates: list[pd.Timestamp],
    folds: int,
    validation_size: int,
    test_size: int,
) -> list[dict]:
    if folds < 1:
        raise ValueError("--folds must be >= 1")
    if validation_size < 1 or test_size < 1:
        raise ValueError("--validation-size and --test-size must be positive")
    n = len(dates)
    required = validation_size + folds * test_size
    if n <= required:
        raise ValueError(
            f"Not enough target dates ({n}) for {folds} folds, validation_size={validation_size}, test_size={test_size}"
        )
    out = []
    first_test_start = n - folds * test_size
    for fold in range(folds):
        test_start = first_test_start + fold * test_size
        test_end = test_start + test_size
        val_start = test_start - validation_size
        train_dates = dates[:val_start]
        val_dates = dates[val_start:test_start]
        test_dates = dates[test_start:test_end]
        if not train_dates or not val_dates or not test_dates:
            raise ValueError(f"Invalid fold {fold}: empty train/val/test block")
        out.append(
            {
                "fold": fold,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "val_start": val_dates[0],
                "val_end": val_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
            }
        )
    return out


def assign_fold_split(frame: pd.DataFrame, fold: dict) -> pd.DataFrame:
    out = frame.copy()
    target_date = pd.to_datetime(out["target_date"])
    out["split"] = np.select(
        [
            target_date <= fold["train_end"],
            (target_date >= fold["val_start"]) & (target_date <= fold["val_end"]),
            (target_date >= fold["test_start"]) & (target_date <= fold["test_end"]),
        ],
        ["train", "val", "test"],
        default="unused",
    )
    return out[out["split"] != "unused"].copy()


def tune_tabular_for_fold(
    config: Config,
    frame: pd.DataFrame,
    manifest: dict,
    seed: int,
) -> tuple[dict, list[dict]]:
    XGBRegressor = require_xgboost()
    columns = columns_for(manifest, "xgb_tabular")
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "val"]
    records = []
    best_record: dict | None = None
    best_score = np.inf
    for trial, params in enumerate(parameter_grid(config)):
        model = XGBRegressor(
            n_estimators=3000,
            objective="reg:absoluteerror",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            eval_metric="mae",
            early_stopping_rounds=75,
            **params,
        )
        model.fit(matrix(train, columns), train["target"], eval_set=[(matrix(val, columns), val["target"])], verbose=False)
        pred = np.maximum(model.predict(matrix(val, columns)), 0.0)
        score = mean_absolute_error(val["target"], pred)
        record = {
            "trial": trial,
            "validation_mae": float(score),
            "best_iteration": int(model.best_iteration),
            **params,
        }
        records.append(record)
        if score < best_score:
            best_score = score
            best_record = record
    if best_record is None:
        raise RuntimeError("No XGBoost tuning record was produced")
    return best_record, records


def train_and_predict_fold_model(
    config: Config,
    frame: pd.DataFrame,
    manifest: dict,
    variant: str,
    seed: int,
    best: dict,
) -> tuple[pd.DataFrame, dict]:
    XGBRegressor = require_xgboost()
    columns = columns_for(manifest, variant)
    params = {key: best[key] for key in config.xgb_search}
    params["n_estimators"] = int(best["best_iteration"]) + 1
    model = XGBRegressor(
        objective="reg:absoluteerror",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        eval_metric="mae",
        **params,
    )
    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"].copy()
    model.fit(matrix(train, columns), train["target"], verbose=False)
    pred = np.maximum(model.predict(matrix(test, columns)), 0.0)
    predictions = test[["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split", "target"]].copy()
    predictions["seed"] = seed
    predictions["model"] = variant
    predictions["y_true"] = predictions.pop("target").astype(float)
    predictions["y_pred"] = pred
    metrics = {
        "model": variant,
        "seed": seed,
        "mae": float(mean_absolute_error(predictions["y_true"], predictions["y_pred"])),
        "rmse": float(root_mean_squared_error(predictions["y_true"], predictions["y_pred"])),
        "observations": int(len(predictions)),
        "features": len(columns),
        "parameters": params,
    }
    return predictions, metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run expanding-window time-series CV for the main XGBoost audit variants. "
            "Each fold tunes tabular XGBoost on that fold's validation block and freezes the same configuration for graph variants."
        )
    )
    parser.add_argument("--config", type=Path, default=config_path())
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--lag-window", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--validation-size", type=int, default=28, help="Number of target dates in each validation block")
    parser.add_argument("--test-size", type=int, default=28, help="Number of target dates in each test block")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"],
        default=["xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"],
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = Config.load(args.config)
    ensure_requested(config, args.horizon, args.lag_window)
    frame, manifest = load_data(args.horizon, args.lag_window)
    frame["target_date"] = pd.to_datetime(frame["target_date"])
    dates = sorted(frame["target_date"].drop_duplicates())
    folds = make_expanding_folds(dates, args.folds, args.validation_size, args.test_size)

    root = OUT / "time_series_cv" / f"h{args.horizon}_l{args.lag_window}_seed{args.seed}"
    prediction_path = root / "predictions.parquet"
    metrics_path = root / "metrics.csv"
    tuning_path = root / "tuning_records.csv"
    manifest_path = root / "run_manifest.json"
    for path in (prediction_path, metrics_path, tuning_path, manifest_path):
        refuse_overwrite(path, args.force)
    root.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    all_metrics = []
    all_tuning = []
    for fold in folds:
        fold_frame = assign_fold_split(frame, fold)
        best, records = tune_tabular_for_fold(config, fold_frame, manifest, args.seed)
        for record in records:
            all_tuning.append({"fold": fold["fold"], **record})
        for model in args.models:
            predictions, metrics = train_and_predict_fold_model(config, fold_frame, manifest, model, args.seed, best)
            predictions["fold"] = fold["fold"]
            metrics.update(
                {
                    "fold": fold["fold"],
                    "horizon": args.horizon,
                    "lag_window": args.lag_window,
                    "train_start": str(pd.Timestamp(fold["train_start"]).date()),
                    "train_end": str(pd.Timestamp(fold["train_end"]).date()),
                    "val_start": str(pd.Timestamp(fold["val_start"]).date()),
                    "val_end": str(pd.Timestamp(fold["val_end"]).date()),
                    "test_start": str(pd.Timestamp(fold["test_start"]).date()),
                    "test_end": str(pd.Timestamp(fold["test_end"]).date()),
                    "frozen_tabular_validation_mae": best["validation_mae"],
                }
            )
            all_predictions.append(predictions)
            all_metrics.append(metrics)

    pd.concat(all_predictions, ignore_index=True).to_parquet(prediction_path, index=False)
    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)
    pd.DataFrame(all_tuning).to_csv(tuning_path, index=False)
    write_json(
        manifest_path,
        {
            "config_path": str(args.config),
            "config_sha256": config_fingerprint(config),
            "feature_store_sha256": file_sha256(OUT / "features" / f"features_h{args.horizon}_l{args.lag_window}.parquet"),
            "horizon": args.horizon,
            "lag_window": args.lag_window,
            "seed": args.seed,
            "folds": [
                {key: (str(pd.Timestamp(value).date()) if key != "fold" else value) for key, value in fold.items()}
                for fold in folds
            ],
            "models": args.models,
            "output_prediction_path": str(prediction_path),
            "output_metrics_path": str(metrics_path),
        },
    )
    print(root)


if __name__ == "__main__":
    main()
