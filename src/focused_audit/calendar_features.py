"""Known-future calendar and weekday-aligned history for the added SG-24 models.

Both feature families keep the audit's availability contract. Calendar fields are
deterministic functions of the target date and a holiday calendar published before
the forecast origin. Weekday-aligned history only reads sales observed at or before
``origin - 1 day``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from focused_audit.common import ROOT

NEW_MODELS_CONFIG = ROOT / "new_models_config.json"
WEEKS = 4
CALENDAR_COLUMNS = [
    "cal_target_day_of_week",
    "cal_target_month",
    "cal_target_public_holiday",
    "cal_target_eid_holiday",
    "cal_target_days_from_eid",
]
WEEKDAY_COLUMNS = [
    "wd_sales_last",
    "wd_sales_mean2",
    "wd_sales_mean4",
    "wd_sales_median4",
    "wd_sales_ratio_recent",
]
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def load_new_models_config(path: Path | None = None) -> dict:
    return json.loads((path or NEW_MODELS_CONFIG).read_text(encoding="utf-8"))


def load_holidays(config: dict) -> pd.DataFrame:
    frame = pd.read_csv(ROOT / config["holiday_calendar"])
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].duplicated().any():
        raise ValueError("Holiday calendar contains duplicate dates")
    if not set(frame["kind"]) <= {"public", "eid"}:
        raise ValueError("Holiday kind must be 'public' or 'eid'")
    return frame.sort_values("date").reset_index(drop=True)


def holiday_sets(config: dict) -> tuple[frozenset, tuple[pd.Timestamp, ...]]:
    holidays = load_holidays(config)
    return frozenset(holidays["date"]), tuple(holidays.loc[holidays["kind"].eq("eid"), "date"])


def calendar_frame(dates: pd.DatetimeIndex | list, config: dict) -> pd.DataFrame:
    """Known-future calendar covariates indexed by date (any date, past or future)."""
    all_holidays, eid = holiday_sets(config)
    index = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    clip = int(config["eid_distance_clip_days"])
    # Day numbers via datetime64[D] so the arithmetic does not depend on the index's time unit.
    eid_days = np.array([np.datetime64(d.date(), "D") for d in eid], dtype="datetime64[D]").astype(np.int64)
    day_numbers = index.to_numpy().astype("datetime64[D]").astype(np.int64)
    signed = day_numbers[:, None] - eid_days[None, :]
    nearest = signed[np.arange(len(index)), np.abs(signed).argmin(axis=1)] if len(eid_days) else np.full(len(index), clip)
    return pd.DataFrame(
        {
            "day_of_week": index.dayofweek.astype(int),
            "month": index.month.astype(int),
            "public_holiday": index.isin(list(all_holidays)).astype(float),
            "eid_holiday": index.isin(list(eid)).astype(float),
            "days_from_eid": np.clip(nearest, -clip, clip).astype(float),
        },
        index=index,
    )


def add_target_calendar(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    out = frame.copy()
    calendar = calendar_frame(pd.to_datetime(out["target_date"]).unique(), config)
    target = pd.to_datetime(out["target_date"])
    for source, column in zip(calendar.columns, CALENDAR_COLUMNS):
        out[column] = target.map(calendar[source]).to_numpy(float)
    return out


def _sales_wide(panel: pd.DataFrame) -> pd.DataFrame:
    wide = panel.pivot(index="date", columns="node_id", values="sales_order").sort_index()
    wide.index = pd.DatetimeIndex(wide.index)
    expected = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    if not wide.index.equals(expected):
        raise ValueError("Panel dates must be contiguous daily observations")
    return wide


def same_weekday_values(series: pd.Series, origin: pd.Timestamp, target: pd.Timestamp, holidays: frozenset,
                        weeks: int = WEEKS) -> list[float]:
    """Sales on the target's weekday, newest first, observed no later than origin - 1 day.

    Public holidays are skipped so a closure does not stand in for a normal weekday.
    """
    values: list[float] = []
    candidate = target - pd.Timedelta(days=7)
    last_observed = origin - pd.Timedelta(days=1)
    first = series.index[0]
    while len(values) < weeks and candidate >= first:
        if candidate <= last_observed and candidate not in holidays:
            values.append(float(series.at[candidate]))
        candidate -= pd.Timedelta(days=7)
    return values


def add_weekday_history(frame: pd.DataFrame, panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    holidays, _ = holiday_sets(config)
    sales = _sales_wide(panel)
    window = int(config["recent_window_days"])
    recent = sales.shift(1).rolling(window, min_periods=1).mean()
    rows = np.full((len(frame), len(WEEKDAY_COLUMNS)), np.nan)
    origins = pd.to_datetime(frame["forecast_origin"]).to_numpy()
    targets = pd.to_datetime(frame["target_date"]).to_numpy()
    nodes = frame["node_id"].astype(str).to_numpy()
    for i, (node, origin, target) in enumerate(zip(nodes, origins, targets)):
        origin, target = pd.Timestamp(origin), pd.Timestamp(target)
        values = same_weekday_values(sales[node], origin, target, holidays)
        level = recent.at[origin, node] if origin in recent.index else np.nan
        if values:
            mean4 = float(np.mean(values))
            rows[i] = [values[0], float(np.mean(values[:2])), mean4, float(np.median(values)),
                       mean4 / (level + 1.0) if np.isfinite(level) else np.nan]
    out = frame.copy()
    out[WEEKDAY_COLUMNS] = rows
    out["recent_sales_mean"] = [recent.at[pd.Timestamp(o), n] if pd.Timestamp(o) in recent.index else np.nan
                                for o, n in zip(origins, nodes)]
    return out


def weekday_baseline(frame: pd.DataFrame, config: dict) -> np.ndarray:
    """Holiday-aware seasonal baseline: mean of the last four same-weekday non-holiday sales.

    Eid holiday targets are forecast as zero because the published calendar marks them
    as closures; missing weekday history falls back to the recent 28-day mean.
    """
    _, eid = holiday_sets(config)
    if not set(WEEKDAY_COLUMNS) <= set(frame.columns):
        raise KeyError("Call add_weekday_history before weekday_baseline")
    prediction = frame["wd_sales_mean4"].to_numpy(float)
    fallback = frame["recent_sales_mean"].to_numpy(float)
    prediction = np.where(np.isfinite(prediction), prediction, fallback)
    prediction = np.where(np.isfinite(prediction), prediction, 0.0)
    is_eid = pd.to_datetime(frame["target_date"]).isin(list(eid)).to_numpy()
    return np.where(is_eid, 0.0, np.maximum(prediction, 0.0))


def day_name(index: pd.DatetimeIndex) -> np.ndarray:
    return np.array([DAY_NAMES[d] for d in index.dayofweek], dtype=str)
