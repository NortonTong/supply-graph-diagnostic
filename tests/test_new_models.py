from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focused_audit.calendar_features import (WEEKDAY_COLUMNS, add_target_calendar, add_weekday_history, calendar_frame,
                                             holiday_sets, load_new_models_config, weekday_baseline)
from focused_audit.common import Config
from focused_audit.new_models import (KNOWN_FUTURE_COVARIATES, PREDICTION_KEYS, chronos_inputs, combine_predictions,
                                      ensemble_spec, panel_wide, tabpfn_frames)
from focused_audit.preprocessing import make_features, make_graph, make_panel


class AddedModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = Config.load(ROOT / "focused_audit_config.json")
        cls.new_config = load_new_models_config()
        cls.panel, cls.metadata, cls.memberships = make_panel()
        cls.graph, _ = make_graph(cls.metadata, cls.memberships)
        cls.features, _ = make_features(cls.panel, cls.metadata, cls.graph, cls.config, horizon=7, lag_window=7)
        cls.nodes = sorted(cls.panel["node_id"].astype(str).unique())

    def test_holiday_calendar_is_published_2023_list(self) -> None:
        holidays, eid = holiday_sets(self.new_config)
        self.assertEqual(len(eid), 6)
        self.assertEqual({d.month for d in eid}, {4, 6})
        self.assertTrue(all(d.year == 2023 for d in holidays))
        calendar = calendar_frame(pd.to_datetime(["2023-06-29", "2023-07-05", "2023-06-20"]), self.new_config)
        self.assertEqual(calendar["eid_holiday"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(calendar["days_from_eid"].tolist(), [0.0, 5.0, -8.0])

    def test_ensembles_are_pre_registered_equal_weights(self) -> None:
        for name, size in (("calendar_ensemble", 2), ("fm_calendar_ensemble", 4)):
            components, weights = ensemble_spec(self.new_config, name)
            self.assertEqual(len(components), size)
            np.testing.assert_allclose(weights, np.full(size, 1.0 / size))
        self.assertEqual(ensemble_spec(self.new_config, "fm_calendar_ensemble")[0][:2],
                         ensemble_spec(self.new_config, "calendar_ensemble")[0])

    def test_weekday_history_is_shifted_before_origin(self) -> None:
        for position in (200, 2500, 5000):
            row = self.features.iloc[[position]]
            base = add_weekday_history(row, self.panel, self.new_config)
            changed = self.panel.copy()
            mask = changed["node_id"].eq(row["node_id"].iloc[0]) & (changed["date"] >= row["forecast_origin"].iloc[0])
            changed.loc[mask, "sales_order"] += 999999
            rebuilt = add_weekday_history(row, changed, self.new_config)
            np.testing.assert_allclose(base[WEEKDAY_COLUMNS + ["recent_sales_mean"]].to_numpy(float),
                                       rebuilt[WEEKDAY_COLUMNS + ["recent_sales_mean"]].to_numpy(float), equal_nan=True)
            # The perturbation must be visible to a later origin, proving the test can fail.
            later = self.features[(self.features["node_id"] == row["node_id"].iloc[0])
                                  & (self.features["forecast_origin"] > row["forecast_origin"].iloc[0] + pd.Timedelta(days=7))].head(1)
            if not later.empty:
                self.assertFalse(np.allclose(add_weekday_history(later, self.panel, self.new_config)["recent_sales_mean"],
                                             add_weekday_history(later, changed, self.new_config)["recent_sales_mean"]))

    def test_weekday_baseline_matches_definition(self) -> None:
        holidays, eid = holiday_sets(self.new_config)
        rows = self.features[self.features["target_date"].isin([pd.Timestamp("2023-07-05"), pd.Timestamp("2023-06-29")])].head(80)
        frame = add_weekday_history(add_target_calendar(rows, self.new_config), self.panel, self.new_config)
        prediction = weekday_baseline(frame, self.new_config)
        sales = self.panel.set_index(["node_id", "date"])["sales_order"]
        for value, (_, row) in zip(prediction, frame.iterrows()):
            if row["target_date"] in eid:
                self.assertEqual(value, 0.0)
                continue
            past, candidate = [], row["target_date"] - pd.Timedelta(days=7)
            while len(past) < 4:
                if candidate < row["forecast_origin"] and candidate not in holidays:
                    past.append(sales[(row["node_id"], candidate)])
                candidate -= pd.Timedelta(days=7)
            self.assertAlmostEqual(value, float(np.mean(past)))

    def test_foundation_inputs_stop_before_origin(self) -> None:
        origin = pd.Timestamp("2023-06-26")
        wide = panel_wide(self.panel, self.nodes)
        tasks = chronos_inputs(wide, self.nodes, origin, 30, self.new_config)
        context, future = tabpfn_frames(wide, self.nodes, origin, 30, self.new_config)
        changed = self.panel.copy()
        changed.loc[changed["date"] >= origin, ["sales_order", "production", "delivery", "factory_issue"]] += 999999
        wide_changed = panel_wide(changed, self.nodes)
        tasks_changed = chronos_inputs(wide_changed, self.nodes, origin, 30, self.new_config)
        context_changed, future_changed = tabpfn_frames(wide_changed, self.nodes, origin, 30, self.new_config)
        for before, after in zip(tasks, tasks_changed):
            np.testing.assert_array_equal(before["target"], after["target"])
            for key, values in before["past_covariates"].items():
                np.testing.assert_array_equal(values, after["past_covariates"][key])
            self.assertEqual(set(before["future_covariates"]), {"day_name", *KNOWN_FUTURE_COVARIATES})
            self.assertEqual(len(before["future_covariates"]["day_name"]), 31)
        pd.testing.assert_frame_equal(context, context_changed)
        pd.testing.assert_frame_equal(future, future_changed)
        self.assertLess(context["timestamp"].max(), origin)
        self.assertNotIn("target", future.columns)

    def test_combination_requires_identical_rows(self) -> None:
        rows = self.features.head(6)[PREDICTION_KEYS].copy()
        first = rows.assign(seed=0, model="a", y_true=1.0, y_pred=[1, 2, 3, 4, 5, 6])
        second = rows.assign(seed=0, model="b", y_true=1.0, y_pred=[3, 4, 5, 6, 7, 8])
        combined = combine_predictions([first, second.iloc[::-1]], np.array([0.5, 0.5]))
        np.testing.assert_allclose(np.sort(combined["y_pred"].to_numpy()), [2, 3, 4, 5, 6, 7])
        with self.assertRaises(ValueError):
            combine_predictions([first, second.iloc[:-1]], np.array([0.5, 0.5]))
        with self.assertRaises(ValueError):
            combine_predictions([first, second.assign(y_true=2.0)], np.array([0.5, 0.5]))


class EqualBudgetContractTests(unittest.TestCase):
    def test_calendar_tuning_reproduces_the_papers_trial_loop(self) -> None:
        """Same trials, selection, and predictions as the paper's train_xgb_best (run in a fresh interpreter)."""
        import subprocess

        result = subprocess.run([sys.executable, str(ROOT / "tests" / "_equal_budget_check.py")], cwd=ROOT,
                                capture_output=True, text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-2000:])
        self.assertIn("OK", result.stdout)


class CalendarVariantTests(unittest.TestCase):
    def test_augmented_store_extends_calendar_and_own_history_groups(self) -> None:
        from focused_audit import calendar_audit
        from focused_audit.calendar_features import CALENDAR_COLUMNS, WEEKDAY_COLUMNS
        from focused_audit.common import frame_fingerprint
        from focused_audit.modeling import columns_for

        config = Config.load(ROOT / "focused_audit_config.json")
        panel, metadata, memberships = make_panel()
        graph, _ = make_graph(metadata, memberships)
        paper, paper_manifest = make_features(panel, metadata, graph, config, horizon=7, lag_window=30)
        frame, manifest = calendar_audit.augmented_make_features(panel, metadata, graph, config, 7, 30)
        keys = ["node_id", "forecast_origin", "target_date", "horizon", "lag_window", "split"]
        self.assertEqual(frame_fingerprint(frame, keys), paper_manifest["row_fingerprint"])
        pd.testing.assert_frame_equal(frame[paper.columns], paper)
        groups, before = manifest["feature_groups"], paper_manifest["feature_groups"]
        self.assertEqual(groups["calendar"], before["calendar"] + CALENDAR_COLUMNS)
        self.assertEqual(groups["own_history"], before["own_history"] + WEEKDAY_COLUMNS)
        for name in ("metadata", "static_graph", "neighbor_graph"):
            self.assertEqual(groups[name], before[name])
        for variant in ("xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph", "xgb_control_random"):
            self.assertTrue(set(CALENDAR_COLUMNS + WEEKDAY_COLUMNS) <= set(columns_for(manifest, variant)), variant)
        self.assertNotIn("recent_sales_mean", frame.columns)

    def test_variant_patches_null_controls_and_refuses_paper_folder(self) -> None:
        import importlib

        from focused_audit import calendar_audit

        nulls = importlib.import_module("focused_audit.run_structural_specificity_controls")
        store = importlib.import_module("focused_audit.build_feature_store")
        try:
            calendar_audit.patch_paper_modules()
            self.assertIs(nulls.make_features, calendar_audit.augmented_make_features)
            self.assertIs(store.make_features, calendar_audit.augmented_make_features)
        finally:
            for module in (nulls, store, importlib.import_module("focused_audit.preprocessing")):
                module.make_features = calendar_audit.PAPER_MAKE_FEATURES
        with self.assertRaises(RuntimeError):
            calendar_audit.require_variant_root()


if __name__ == "__main__":
    unittest.main()
