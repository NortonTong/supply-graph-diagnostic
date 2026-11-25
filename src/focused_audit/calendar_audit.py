"""Calendar-augmented variant of the paper's audit, without changing the paper's code.

The variant adds the ``xgb_calendar`` inputs to the paper's existing feature groups:

* target-date calendar (target weekday, month, public holiday, Eid holiday, days from
  Eid) -> ``calendar``, next to the origin weekday and month;
* weekday-aligned own-sales history (last, mean-of-2, mean-of-4, median-of-4, ratio to
  the recent level) -> ``own_history``.

Because every paper step reads its columns from the manifest's ``feature_groups``, the
tabular, static-graph, and neighbor-graph XGBoost treatments all receive the added
inputs (feature parity), and Level 1 attributes them to the calendar and own-history
groups. Rows, splits, and graph features are unchanged.

Usage: ``python -m focused_audit.calendar_audit <paper_module> [its arguments]`` runs any
paper module with ``make_features`` replaced by the augmented version. Null graphs built
by the paper's controls therefore carry the same added inputs as the observed graph. The
variant must write to its own output folder (``FOCUSED_AUDIT_OUT``); it refuses to run
against the paper's default ``data/focused_audit``.
"""
from __future__ import annotations

import importlib
import sys

import pandas as pd

from focused_audit import preprocessing
from focused_audit.calendar_features import (CALENDAR_COLUMNS, WEEKDAY_COLUMNS, add_target_calendar, add_weekday_history,
                                             load_new_models_config)
from focused_audit.common import OUT, ROOT
from focused_audit.new_models import holiday_calendar_sha256

PAPER_MAKE_FEATURES = preprocessing.make_features
VARIANT = "calendar_augmented"
DEFAULT_VARIANT_ROOT = ROOT / "data" / "focused_audit_calendar"


def augment(frame: pd.DataFrame, manifest: dict, panel: pd.DataFrame, new_config: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Add target-calendar and weekday-history columns and extend the paper's groups."""
    new_config = new_config or load_new_models_config()
    augmented = add_weekday_history(add_target_calendar(frame, new_config), panel, new_config)
    augmented = augmented.drop(columns=["recent_sales_mean"])
    if not augmented.index.equals(frame.index):
        raise ValueError("Augmentation must keep the feature-store rows and their order")
    groups = {name: list(columns) for name, columns in manifest["feature_groups"].items()}
    groups["calendar"] = groups["calendar"] + CALENDAR_COLUMNS
    groups["own_history"] = groups["own_history"] + WEEKDAY_COLUMNS
    flat = [c for columns in groups.values() for c in columns]
    if len(flat) != len(set(flat)):
        raise ValueError("Augmented feature groups overlap")
    out = {**manifest, "feature_groups": groups, "variant": VARIANT,
           "variant_added_columns": {"calendar": CALENDAR_COLUMNS, "own_history": WEEKDAY_COLUMNS},
           "holiday_calendar_sha256": holiday_calendar_sha256()}
    return augmented, out


def augmented_make_features(panel, metadata, graph, config, horizon: int, lag_window: int) -> tuple[pd.DataFrame, dict]:
    frame, manifest = PAPER_MAKE_FEATURES(panel, metadata, graph, config, horizon, lag_window)
    return augment(frame, manifest, panel)


def require_variant_root() -> None:
    if OUT.resolve() == (ROOT / "data" / "focused_audit").resolve():
        raise RuntimeError("The calendar variant must not write to the paper's data/focused_audit; set FOCUSED_AUDIT_OUT "
                           f"(for example {DEFAULT_VARIANT_ROOT})")


def patch_paper_modules() -> list[str]:
    """Point every loaded paper module's ``make_features`` at the augmented version."""
    patched = []
    for key, loaded in list(sys.modules.items()):
        if key.startswith("focused_audit.") and getattr(loaded, "make_features", None) is PAPER_MAKE_FEATURES:
            loaded.make_features = augmented_make_features
            patched.append(key)
    return patched


def run_paper_module(name: str, arguments: list[str]) -> None:
    """Run a paper module's ``main`` with every ``make_features`` reference replaced."""
    require_variant_root()
    module = importlib.import_module(f"focused_audit.{name}")
    patch_paper_modules()
    sys.argv = [f"focused_audit.{name}", *arguments]
    module.main()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(__doc__)
        return
    run_paper_module(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    main()
