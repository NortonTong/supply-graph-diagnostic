"""Equivalence check run in a fresh interpreter by test_new_models.

On macOS, PyTorch and XGBoost each bundle an OpenMP runtime; training multithreaded
XGBoost after PyTorch is loaded in the same process can segfault. The unit-test process
may already hold PyTorch from the graph-model tests, so this check runs on its own.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focused_audit import run_fair_tuning_sensitivity as paper  # noqa: E402
from focused_audit.common import Config  # noqa: E402
from focused_audit.modeling import columns_for  # noqa: E402
from focused_audit.preprocessing import make_features, make_graph, make_panel  # noqa: E402
from focused_audit.run_fair_tuning_calendar import fit_best, search_space  # noqa: E402


def main() -> None:
    config = Config.load(ROOT / "focused_audit_config.json")
    panel, metadata, memberships = make_panel()
    graph, _ = make_graph(metadata, memberships)
    frame, manifest = make_features(panel, metadata, graph, config, horizon=7, lag_window=7)
    frame = frame[frame["node_id"].isin(sorted(frame["node_id"].unique())[:6])].reset_index(drop=True)
    columns = columns_for(manifest, "xgb_tabular")
    assert search_space(config, 24) == list(paper.limited(paper.parameter_grid(config), 24)), "trial grid differs"
    with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right, \
            mock.patch.object(paper, "load_data", return_value=(frame, manifest)), \
            mock.patch.object(paper, "file_sha256", return_value="test"):
        theirs, _, their_trials = paper.train_xgb_best(config, "xgb_tabular", 7, 7, 0, 2, Path(left), True)
        ours, _, our_trials = fit_best(config, frame, columns, "xgb_tabular", 7, 7, 0, 2, Path(right), True, {})
    pd.testing.assert_frame_equal(theirs, ours)
    assert their_trials == our_trials, "trial records differ"
    print("OK")


if __name__ == "__main__":
    main()
