"""Contract tests for the calendar study (no model fitting; GNN tests need PyTorch Geometric)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focused_audit.calendar_features import (CALENDAR_COLUMNS, WEEKDAY_COLUMNS, add_weekday_history, calendar_frame,
                                             holiday_sets, load_new_models_config)
from focused_audit.common import Config
from focused_audit.graph_structures import (group_assignment, memberships_for, null_adjacency, random_groups,
                                            relation_adjacency, singleton_groups)
from focused_audit.preprocessing import make_features, make_graph, make_panel
from focused_audit.run_fair_tuning_sensitivity import run_paths
from focused_audit.study_common import (FAMILIES, KNOWN_FUTURE_COVARIATES, REFERENCE, chronos_inputs, completeness, family_of,
                                        neighbor_series, panel_wide, study_settings, twin_of)

HAS_PYG = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torch_geometric") is not None


class Data:
    """The paper's panel, graph, and the H=7, L=7 feature store, built once."""

    _cache: dict = {}

    @classmethod
    def get(cls) -> dict:
        if not cls._cache:
            config = Config.load(ROOT / "focused_audit_config.json")
            panel, metadata, memberships = make_panel()
            graph, _ = make_graph(metadata, memberships)
            features, manifest = make_features(panel, metadata, graph, config, horizon=7, lag_window=7)
            nodes = sorted(panel["node_id"].astype(str).unique())
            cls._cache.update(config=config, new_config=load_new_models_config(), panel=panel, metadata=metadata, graph=graph,
                              features=features, manifest=manifest, nodes=nodes)
        return cls._cache


class CalendarFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.d = Data.get()

    def test_holiday_calendar_is_published_2023_list(self) -> None:
        holidays, eid = holiday_sets(self.d["new_config"])
        self.assertEqual(len(eid), 6)
        self.assertEqual({d.month for d in eid}, {4, 6})
        self.assertTrue(all(d.year == 2023 for d in holidays))
        calendar = calendar_frame(pd.to_datetime(["2023-06-29", "2023-07-05", "2023-06-20"]), self.d["new_config"])
        self.assertEqual(calendar["eid_holiday"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(calendar["days_from_eid"].tolist(), [0.0, 5.0, -8.0])

    def test_weekday_history_is_shifted_before_origin(self) -> None:
        features, panel, config = self.d["features"], self.d["panel"], self.d["new_config"]
        columns = WEEKDAY_COLUMNS + ["recent_sales_mean"]
        for position in (200, 2500, 5000):
            row = features.iloc[[position]]
            changed = panel.copy()
            mask = changed["node_id"].eq(row["node_id"].iloc[0]) & (changed["date"] >= row["forecast_origin"].iloc[0])
            changed.loc[mask, "sales_order"] += 999999
            np.testing.assert_allclose(add_weekday_history(row, panel, config)[columns].to_numpy(float),
                                       add_weekday_history(row, changed, config)[columns].to_numpy(float), equal_nan=True)
            later = features[(features["node_id"] == row["node_id"].iloc[0])
                             & (features["forecast_origin"] > row["forecast_origin"].iloc[0] + pd.Timedelta(days=7))].head(1)
            if not later.empty:  # the perturbation is visible to a later origin, so the test can fail
                self.assertFalse(np.allclose(add_weekday_history(later, panel, config)["recent_sales_mean"],
                                             add_weekday_history(later, changed, config)["recent_sales_mean"]))


class CalendarVariantTests(unittest.TestCase):
    def test_augmented_store_extends_calendar_and_own_history_groups(self) -> None:
        from focused_audit import calendar_audit
        from focused_audit.common import frame_fingerprint
        from focused_audit.modeling import columns_for

        d = Data.get()
        paper, paper_manifest = make_features(d["panel"], d["metadata"], d["graph"], d["config"], horizon=7, lag_window=30)
        frame, manifest = calendar_audit.augmented_make_features(d["panel"], d["metadata"], d["graph"], d["config"], 7, 30)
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
        from focused_audit import calendar_audit
        from focused_audit.study_common import require_calendar_pipeline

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
        with self.assertRaises((FileNotFoundError, RuntimeError)):
            require_calendar_pipeline()  # the paper's default folder is not the calendar pipeline


class StudyDesignTests(unittest.TestCase):
    def test_every_graph_model_has_a_no_graph_twin_in_its_family(self) -> None:
        self.assertEqual(REFERENCE, "xgb_tabular")
        for family, spec in FAMILIES.items():
            twins = set(spec["graph"].values())
            self.assertTrue(twins <= set(spec["models"]), family)
            self.assertFalse(twins & set(spec["graph"]), family)  # a twin is never a graph model
            for model in spec["models"]:
                self.assertEqual(family_of(model), family)
                self.assertEqual(twin_of(model), spec["graph"].get(model))
        models = [m for spec in FAMILIES.values() for m in spec["models"]]
        self.assertEqual(len(models), len(set(models)))
        self.assertEqual(sorted(FAMILIES["gnn"]["graph"]), ["gat", "graphsage", "rgcn"])
        self.assertEqual(len(FAMILIES["chronos2"]["models"]), 10)

    def test_settings_and_planned_tests(self) -> None:
        from focused_audit.evaluate_study import H1_FAMILIES, H2_FAMILIES

        config = Data.get()["config"]
        self.assertEqual(len(study_settings(config, "full")), 9)
        self.assertEqual(study_settings(config, "first"), [(7, 7)])
        self.assertEqual(study_settings(config, "full", [30]), [(30, 7), (30, 14), (30, 30)])
        self.assertEqual(sorted(FAMILIES), ["chronos2", "gnn", "xgboost"])
        self.assertEqual(len(H1_FAMILIES) * len(config.horizons), 6)
        self.assertEqual(len(H2_FAMILIES) * len(config.horizons), 9)
        study = load_new_models_config()["study"]
        self.assertEqual(study["null_draws"], 10)
        self.assertEqual(study["null_kinds"], ["random", "degree_preserving", "permuted"])

    def test_holm_and_two_sided_p_values(self) -> None:
        from focused_audit.evaluate_study import correct, holm, two_sided

        np.testing.assert_array_equal(holm(np.array([0.01, 0.04, 0.03, 0.5]), 0.05), [True, False, False, False])
        np.testing.assert_array_equal(holm(np.array([0.001, 0.01, 0.02]), 0.05), [True, True, True])
        np.testing.assert_allclose(two_sided(np.array([0.001, 0.5, 0.999])), [0.002, 1.0, 0.002])
        frame = pd.DataFrame({"p_delta_lt_0": [0.998, 0.996, 0.98], "supported": [True, True, False]})
        final = correct(frame, planned=3, alpha=0.05, study_complete=True)
        self.assertTrue((final["correction"] == "holm").all())
        self.assertEqual(final["confirmed"].tolist(), ["yes", "yes", "no"])
        with self.assertRaises(ValueError):  # a complete study cannot be missing tests
            correct(frame.iloc[:2], planned=3, alpha=0.05, study_complete=True)

    def test_level3_empirical_rank_ignores_draws_from_another_selected_run(self) -> None:
        from focused_audit import evaluate_study

        keys = {"node_id": ["a", "b"], "forecast_origin": pd.to_datetime(["2023-07-01"] * 2),
                "target_date": pd.to_datetime(["2023-07-08"] * 2), "horizon": [7, 7], "split": ["test", "test"]}
        paired = pd.DataFrame({**keys, "y_true": [10.0, 20.0], "baseline_abs_error": [4.0, 4.0], "candidate_abs_error": [2.0, 2.0]})
        current, old = {"seed": 0, "lag_window": 7}, {"seed": 0, "lag_window": 30}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "graph_nulls" / "m" / "random"
            folder.mkdir(parents=True)
            for draw, error in enumerate([1.0, 3.0, 5.0, 6.0, 0.0]):  # null effects -3, -1, 1, 2; the stale draw would add -4
                pd.DataFrame({**keys, "y_pred": [10.0 + error, 20.0 - error]}).to_parquet(folder / f"h7_draw{draw}.parquet")
                (folder / f"h7_draw{draw}.manifest.json").write_text(json.dumps({"source": old if draw == 4 else current}), encoding="utf-8")
            summary, draws = evaluate_study.level3(Path(tmp), paired, "m", 7, 10, [current])
        self.assertEqual(len(draws), 4)
        row = summary[0]
        self.assertEqual((row["B"], row["planned_B"], row["status"], row["stale_draws_ignored"]), (4, 10, "provisional", 1))
        self.assertAlmostEqual(row["real_delta_mae_vs_twin"], -2.0)
        self.assertAlmostEqual(row["p_emp"], (1 + 1) / (4 + 1))
        self.assertAlmostEqual(row["median_advantage"], 0.0 - (-2.0))


class PartialStudyTests(unittest.TestCase):
    """Results from a partly run study must never be labelled final (runs are faked; nothing is fitted)."""

    def setUp(self) -> None:
        self.config, self.new_config = Data.get()["config"], load_new_models_config()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def fake(self, model: str, horizon: int, lag_window: int, seed: int, **changes) -> None:
        prediction, metrics, manifest = run_paths(self.root, model, horizon, lag_window, seed)
        for path in (prediction, metrics, manifest):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        payload = {"model": model, "horizon": horizon, "lag_window": lag_window, "seed": seed, "fair_tuning_budget": 24,
                   "epochs": self.new_config["gnn"]["epochs"], "patience": self.new_config["gnn"]["patience"],
                   "num_steps": self.new_config["chronos2"]["finetune"]["num_steps"],
                   "best": {"trial": 0, "seed": seed, "lag_window": lag_window, "validation_mae": float(lag_window + seed)}}
        manifest.write_text(json.dumps({**payload, **changes}), encoding="utf-8")

    def fake_all(self, skip=lambda model, h, l, s: False) -> None:
        for spec in FAMILIES.values():
            for model in spec["models"]:
                for h, l in study_settings(self.config, "full"):
                    for s in self.config.seeds:
                        if not skip(model, h, l, s):
                            self.fake(model, h, l, s)

    def final(self, reps: int = 10000) -> bool:
        from focused_audit.evaluate_study import is_final

        return is_final(completeness(self.root, self.config, self.new_config), reps, self.config)

    def test_only_a_complete_study_is_final(self) -> None:
        self.fake_all()
        self.assertTrue(self.final())
        self.assertFalse(self.final(reps=200))  # shortened bootstrap

    def test_partly_run_family_is_not_final_even_with_a_row_for_every_test(self) -> None:
        from focused_audit.evaluate_study import correct

        # GraphSAGE and zero-shot Chronos-2 alone already give all 6 H1 rows
        self.fake_all(skip=lambda m, h, l, s: m.startswith(("gat", "rgcn", "chronos2_ft")))
        self.assertFalse(self.final())
        rows = pd.DataFrame({"p_delta_lt_0": [1.0] * 6, "supported": [True] * 6})
        shown = correct(rows, planned=6, alpha=0.05, study_complete=self.final())
        self.assertEqual(set(shown["confirmed"]), {"provisional"})
        self.assertFalse(shown["correction"].str.contains("holm|bonferroni").any())

    def test_one_missing_seed_or_lag_or_wrong_budget_blocks_the_study(self) -> None:
        def drop(model, h, l, s):
            return (model, h, l, s) == ("rgcn", 30, 14, 2)

        self.fake_all(skip=drop)
        status = completeness(self.root, self.config, self.new_config).set_index(["model", "horizon"])
        self.assertEqual(int(status.loc[("rgcn", 30), "done"]), 8)
        self.assertFalse(status.loc[("rgcn", 30), "complete"])
        self.assertTrue(status.loc[("rgcn", 7), "complete"])
        self.assertFalse(self.final())
        self.fake("rgcn", 30, 14, 2)
        self.assertTrue(self.final())
        for model, change in (("xgb_tabular", {"fair_tuning_budget": 1}), ("gat", {"epochs": 3}),
                              ("chronos2_ft_group", {"num_steps": 2})):
            self.fake(model, 7, 7, 0, **change)
            self.assertFalse(self.final(), model)
            self.fake(model, 7, 7, 0)
        self.assertTrue(self.final())

    def test_unfinished_models_are_left_out_of_comparisons(self) -> None:
        from focused_audit.evaluate_study import load_runs

        for seed in self.config.seeds:
            self.fake("gat", 7, 7, seed)
            run_paths(self.root, "gat", 7, 7, seed)[1].write_text("model,split,mae\ngat,val,1\n", encoding="utf-8")
        status = completeness(self.root, self.config, self.new_config)
        usable = status[status["complete"]]
        metrics, records = load_runs(self.root, set(zip(usable["model"], usable["horizon"])))
        self.assertTrue(metrics.empty and records.empty)  # 3 of 9 runs: validation has not chosen among all lags

    def test_null_draws_wait_for_complete_runs_and_use_the_study_seeds(self) -> None:
        from unittest import mock

        from focused_audit import study_common

        with mock.patch.object(study_common, "study_root", lambda: self.root), mock.patch("builtins.print"):
            for h, l in study_settings(self.config, "full", [7]):
                self.fake("gat", h, l, 0)
            self.assertEqual(study_common.null_sources("gat", [7], self.config, self.new_config), {})
            for h, l in study_settings(self.config, "full", [7]):
                for s in self.config.seeds:
                    self.fake("gat", h, l, s)
            records = study_common.null_sources("gat", [7], self.config, self.new_config)[7]
            self.assertEqual([r["seed"] for r in records], [0, 1, 2])
            path = study_common.null_path("gat", "random", 7, 0)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
            manifest = path.with_suffix(".manifest.json")
            manifest.write_text(json.dumps({"source": study_common.source_of(records[0])}), encoding="utf-8")
            self.assertTrue(study_common.null_done("gat", "random", 7, 0, records[0]))
            self.assertFalse(study_common.null_done("gat", "random", 7, 0, {**records[0], "validation_mae": 1.0}))


class ChronosInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.d = Data.get()

    def test_inputs_stop_before_origin_and_declare_calendar_known(self) -> None:
        from focused_audit.train_chronos2_study import inference_tasks

        panel, nodes, config = self.d["panel"], self.d["nodes"], self.d["new_config"]
        origin = pd.Timestamp("2023-06-26")
        adjacency = relation_adjacency(memberships_for(nodes), nodes)
        wide = panel_wide(panel, nodes)
        tasks = inference_tasks(wide, nodes, origin, 30, config, neighbor_series(wide["sales_order"], adjacency))
        changed = panel.copy()
        changed.loc[changed["date"] >= origin, ["sales_order", "production", "delivery", "factory_issue"]] += 999999
        wide2 = panel_wide(changed, nodes)
        again = inference_tasks(wide2, nodes, origin, 30, config, neighbor_series(wide2["sales_order"], adjacency))
        for before, after in zip(tasks, again):
            np.testing.assert_array_equal(before["target"], after["target"])
            for key, values in before["past_covariates"].items():
                np.testing.assert_array_equal(values, after["past_covariates"][key], err_msg=key)
            self.assertEqual(set(before["future_covariates"]), {"day_name", *KNOWN_FUTURE_COVARIATES})
            self.assertEqual(len(before["future_covariates"]["day_name"]), 31)
            self.assertIn("neighbor_sub_group_sales_mean", before["past_covariates"])
        self.assertNotIn("neighbor_sub_group_sales_mean", chronos_inputs(wide, nodes, origin, 30, config)[0]["past_covariates"])
        roll = {r: np.roll(np.arange(len(nodes)), 1) for r in adjacency}
        shuffled = inference_tasks(wide, nodes, origin, 30, config, neighbor_series(wide["sales_order"], adjacency), roll)
        np.testing.assert_array_equal(shuffled[1]["past_covariates"]["neighbor_plant_sales_mean"],
                                      tasks[0]["past_covariates"]["neighbor_plant_sales_mean"])

    def test_finetune_inputs_stop_at_split_end(self) -> None:
        from focused_audit.train_chronos2_study import CALENDAR_KEYS, training_inputs

        panel, nodes = self.d["panel"], self.d["nodes"]
        end = pd.Timestamp("2023-05-12")
        tasks = training_inputs(panel_wide(panel, nodes), nodes, end, self.d["new_config"])
        days = int((panel["date"] <= end).sum() / len(nodes))
        self.assertEqual(len(tasks), 40)
        changed = panel.copy()
        changed.loc[changed["date"] > end, ["sales_order", "production", "delivery", "factory_issue"]] += 999999
        again = training_inputs(panel_wide(changed, nodes), nodes, end, self.d["new_config"])
        for before, after in zip(tasks, again):
            self.assertEqual(len(before["target"]), days)
            self.assertTrue(all(len(v) == days for v in before["past_covariates"].values()))
            self.assertEqual(before["future_covariates"], {key: None for key in CALENDAR_KEYS})
            np.testing.assert_array_equal(before["target"], after["target"])

    def test_neighbor_series_equal_the_papers_neighbor_features(self) -> None:
        panel, nodes, features = self.d["panel"], self.d["nodes"], self.d["features"]
        series = neighbor_series(panel_wide(panel, nodes)["sales_order"], relation_adjacency(memberships_for(nodes), nodes))
        sample = features.sample(300, random_state=0)
        for relation in ("group", "sub_group", "plant", "storage_location"):
            ours = [series[relation].at[pd.Timestamp(o) - pd.Timedelta(days=1), n]
                    for o, n in zip(sample["forecast_origin"], sample["node_id"])]
            np.testing.assert_allclose(ours, sample[f"neighbor_{relation}_sales_mean_lag1"].to_numpy(float), equal_nan=True)

    def test_forecast_scope_does_not_depend_on_the_horizons_of_one_call(self) -> None:
        import inspect

        from focused_audit import train_chronos2_study as chronos

        config = self.d["config"]
        settings, longest, tag = chronos.forecast_scope(config, "full", 500)
        self.assertEqual((len(settings), longest, tag), (9, 30, "len31_steps500"))
        self.assertNotEqual(tag, chronos.forecast_scope(config, "full", 2)[2])  # a 2-step fine-tune is never reused as the real one
        source = inspect.getsource(chronos.main)
        self.assertNotIn("max(h for h, _ in settings)", source)
        self.assertEqual(source.count("/ tag_scope"), 2)  # forecasts and fine-tuned checkpoints

    def test_groupings_are_partitions(self) -> None:
        from focused_audit.train_chronos2_study import groupings

        groups = groupings(self.d["nodes"])
        self.assertEqual(len(set(groups["independent"])), 40)
        self.assertEqual(set(groups["all"]), {0})
        self.assertEqual(sorted(np.bincount(groups["group"]).tolist()), [2, 7, 7, 10, 14])
        self.assertEqual(len(set(groups["subgroup"])), 19)
        np.testing.assert_array_equal(groups["neighbor"], groups["independent"])


class GraphStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = Data.get()["nodes"]
        cls.memberships = memberships_for(cls.nodes)
        cls.adjacency = relation_adjacency(cls.memberships, cls.nodes)

    def test_relation_graphs_match_the_paper_projection(self) -> None:
        edges = {r: int(np.triu(a, 1).sum()) for r, a in self.adjacency.items()}
        self.assertEqual(edges, {"group": 179, "sub_group": 48, "plant": 360, "storage_location": 665})
        self.assertEqual(sum(edges.values()), 1252)
        self.assertEqual(int(np.triu(np.clip(sum(self.adjacency.values()), 0, 1), 1).sum()), 684)

    def test_sub_groups(self) -> None:
        groups = group_assignment(self.memberships, self.nodes)
        sizes = np.bincount(groups)
        self.assertEqual(len(sizes), 19)
        self.assertEqual(int((sizes[groups] > 1).sum()), 30)
        np.testing.assert_array_equal(np.sort(np.bincount(random_groups(groups, np.random.default_rng(1)))), np.sort(sizes))
        self.assertEqual(len(set(singleton_groups(len(self.nodes)))), len(self.nodes))

    def test_null_graphs_keep_what_they_should(self) -> None:
        rng = np.random.default_rng(7)
        for family in ("random", "degree_preserving", "permuted"):
            null = null_adjacency(self.adjacency, family, rng)
            for relation, observed in self.adjacency.items():
                self.assertEqual(int(null[relation].sum()), int(observed.sum()), (family, relation))
                np.testing.assert_array_equal(null[relation], null[relation].T)
                self.assertEqual(float(np.trace(null[relation])), 0.0)
                if family in ("degree_preserving", "permuted"):
                    np.testing.assert_array_equal(np.sort(null[relation].sum(1)), np.sort(observed.sum(1)))
            self.assertFalse(np.array_equal(null["sub_group"], self.adjacency["sub_group"]), family)


@unittest.skipUnless(HAS_PYG, "PyTorch Geometric not installed")
class GNNStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch

        from focused_audit import calendar_audit
        from focused_audit.modeling import columns_for
        from focused_audit.train_gnn_study import graph_tensors, scaled_batches

        d = Data.get()
        cls.nodes = d["nodes"]
        frame, manifest = calendar_audit.augmented_make_features(d["panel"], d["metadata"], d["graph"], d["config"], 7, 7)
        cls.columns, cls.manifest = columns_for(manifest, "xgb_tabular"), manifest
        cls.device = torch.device("cpu")
        cls.frame = frame
        cls.batches = scaled_batches(frame, cls.columns, 7, cls.nodes, cls.device)
        cls.adjacency = relation_adjacency(memberships_for(cls.nodes), cls.nodes)
        cls.graph = graph_tensors(cls.adjacency, len(cls.nodes), cls.device)
        cls.empty = graph_tensors(None, len(cls.nodes), cls.device)

    def test_inputs_are_the_tabular_reference_columns_with_recent_level_scale(self) -> None:
        groups = self.manifest["feature_groups"]
        self.assertFalse(set(self.columns) & set(groups["static_graph"] + groups["neighbor_graph"]))
        self.assertTrue(set(CALENDAR_COLUMNS + WEEKDAY_COLUMNS) <= set(self.columns))
        x, y, s, meta = self.batches["train"][0]
        self.assertEqual(tuple(x.shape), (40, len(self.columns)))
        np.testing.assert_allclose(s.numpy(), meta["own_sales_order_roll7_mean"].fillna(0.0).to_numpy(np.float32) + 1.0)
        np.testing.assert_allclose(y.numpy(), meta["target"].to_numpy(np.float32))
        self.assertEqual(self.empty["edge_index"].shape[1], 0)
        self.assertEqual(self.graph["edge_index"].shape[1], 2 * 684)
        self.assertEqual(self.graph["typed_index"].shape[1], 2 * 1252)

    def test_twin_receives_no_messages_and_graph_does(self) -> None:
        import torch

        from focused_audit.train_gnn_study import build_model, set_seed

        x = self.batches["val"][0][0]
        neighbour = int(self.graph["edge_index"][0, 0])
        target = int(self.graph["edge_index"][1, 0])
        bumped = x.clone()
        bumped[neighbour] += 5.0
        for arch, params in (("graphsage", {}), ("gat", {"heads": 2}), ("rgcn", {})):
            set_seed(0)
            model = build_model(arch, x.shape[1], {"hidden_channels": 16, "dropout": 0.0, **params}, self.device).eval()
            with torch.no_grad():
                twin = model(x, self.empty), model(bumped, self.empty)
                full = model(x, self.graph), model(bumped, self.graph)
            others = [i for i in range(len(self.nodes)) if i != neighbour]
            torch.testing.assert_close(twin[0][others], twin[1][others], msg=arch)
            self.assertNotAlmostEqual(float(full[0][target]), float(full[1][target]), places=6, msg=arch)

    def test_same_seed_reproduces_training_and_drop_relation(self) -> None:
        from focused_audit.train_gnn_study import drop_relation, predict, train

        small = {split: batches[:3] for split, batches in self.batches.items()}
        params = {"hidden_channels": 8, "dropout": 0.1, "learning_rate": 0.01, "weight_decay": 0.0}
        runs = []
        for _ in range(2):
            model, info = train("graphsage", params, small, self.graph, 0, 3, 3, self.device)
            runs.append(predict(model, small["val"], self.graph)[0])
            self.assertTrue(np.isfinite(info["validation_mae"]))
        np.testing.assert_array_equal(runs[0], runs[1])
        dropped = drop_relation(self.graph, 1)
        self.assertFalse((dropped["edge_type"] == 1).any())
        self.assertEqual(dropped["typed_index"].shape[1], 2 * (1252 - 48))


if __name__ == "__main__":
    unittest.main()
