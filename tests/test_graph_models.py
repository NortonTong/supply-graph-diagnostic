from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focused_audit.graph_structures import (group_assignment, memberships_for, null_adjacency, random_groups,
                                            relation_adjacency, singleton_groups)
from focused_audit.preprocessing import make_panel

HAS_TORCH = importlib.util.find_spec("torch") is not None


class GraphStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        panel, _, _ = make_panel()
        cls.nodes = sorted(panel["node_id"].astype(str).unique())
        cls.memberships = memberships_for(cls.nodes)
        cls.adjacency = relation_adjacency(cls.memberships, cls.nodes)

    def test_relation_graphs_match_the_paper_projection(self) -> None:
        edges = {r: int(np.triu(a, 1).sum()) for r, a in self.adjacency.items()}
        self.assertEqual(edges, {"group": 179, "sub_group": 48, "plant": 360, "storage_location": 665})
        self.assertEqual(sum(edges.values()), 1252)
        union = np.clip(sum(self.adjacency.values()), 0, 1)
        self.assertEqual(int(np.triu(union, 1).sum()), 684)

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


class FoundationGraphVariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from focused_audit.common import Config
        from focused_audit.preprocessing import make_features, make_graph

        cls.config = Config.load(ROOT / "focused_audit_config.json")
        cls.panel, metadata, memberships = make_panel()
        graph, _ = make_graph(metadata, memberships)
        cls.features, cls.manifest = make_features(cls.panel, metadata, graph, cls.config, horizon=7, lag_window=7)
        cls.nodes = sorted(cls.panel["node_id"].astype(str).unique())

    def test_chronos_neighbor_series_equal_the_papers_neighbor_features(self) -> None:
        import pandas as pd
        from focused_audit.new_models import panel_wide
        from focused_audit.train_chronos2_graph import neighbor_series

        wide = panel_wide(self.panel, self.nodes)
        series = neighbor_series(wide["sales_order"], relation_adjacency(memberships_for(self.nodes), self.nodes))
        sample = self.features.sample(300, random_state=0)
        for relation in ("group", "sub_group", "plant", "storage_location"):
            ours = [series[relation].at[pd.Timestamp(o) - pd.Timedelta(days=1), n] for o, n in zip(sample["forecast_origin"], sample["node_id"])]
            np.testing.assert_allclose(ours, sample[f"neighbor_{relation}_sales_mean_lag1"].to_numpy(float), equal_nan=True)

    def test_chronos_graph_covariates_stop_before_origin_and_can_be_permuted(self) -> None:
        import pandas as pd
        from focused_audit.calendar_features import load_new_models_config
        from focused_audit.new_models import panel_wide
        from focused_audit.train_chronos2_graph import graph_tasks, neighbor_series

        config, origin = load_new_models_config(), pd.Timestamp("2023-06-26")
        adjacency = relation_adjacency(memberships_for(self.nodes), self.nodes)
        wide = panel_wide(self.panel, self.nodes)
        tasks = graph_tasks(wide, self.nodes, origin, 30, config, neighbor_series(wide["sales_order"], adjacency))
        changed = self.panel.copy()
        changed.loc[changed["date"] >= origin, "sales_order"] += 999999
        wide2 = panel_wide(changed, self.nodes)
        tasks2 = graph_tasks(wide2, self.nodes, origin, 30, config, neighbor_series(wide2["sales_order"], adjacency))
        key = "neighbor_sub_group_sales_mean"
        for a, b in zip(tasks, tasks2):
            np.testing.assert_array_equal(a["past_covariates"][key], b["past_covariates"][key])
            self.assertNotIn(key, a["future_covariates"])
        perm = {r: np.roll(np.arange(len(self.nodes)), 1) for r in adjacency}
        shuffled = graph_tasks(wide, self.nodes, origin, 30, config, neighbor_series(wide["sales_order"], adjacency), perm)
        np.testing.assert_array_equal(shuffled[1]["past_covariates"]["neighbor_plant_sales_mean"],
                                      tasks[0]["past_covariates"]["neighbor_plant_sales_mean"])
        no_graph = graph_tasks(wide, self.nodes, origin, 30, config, None)
        self.assertNotIn(key, no_graph[0]["past_covariates"])

    def test_tabpfn_variants_use_xgboost_columns_and_permutation_stays_within_origin(self) -> None:
        from focused_audit.modeling import columns_for
        from focused_audit.train_tabpfn_graph import VARIANTS, within_origin_permutation

        self.assertEqual(list(VARIANTS.values()), ["xgb_tabular", "xgb_static_graph", "xgb_neighbor_graph"])
        cols = {name: columns_for(self.manifest, xgb) for name, xgb in VARIANTS.items()}
        self.assertTrue(set(cols["tabpfn_tabular"]) < set(cols["tabpfn_static_graph"]) < set(cols["tabpfn_neighbor_graph"]))
        features = self.manifest["feature_groups"]["neighbor_graph"]
        permuted = within_origin_permutation(self.features, features, np.random.default_rng(0))
        for origin, part in self.features.groupby("forecast_origin"):
            mine = permuted.loc[part.index, features[0]].to_numpy(float)
            np.testing.assert_array_equal(np.sort(mine[~np.isnan(mine)]), np.sort(part[features[0]].dropna().to_numpy(float)))
        self.assertFalse(permuted[features[0]].equals(self.features[features[0]]))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class PaperGNNInputTests(unittest.TestCase):
    def test_snapshots_use_the_papers_gnn_inputs_and_preprocessing(self) -> None:
        from focused_audit.common import Config
        from focused_audit.graph_models import build_snapshots
        from focused_audit.modeling import columns_for
        from focused_audit.preprocessing import make_features, make_graph

        config = Config.load(ROOT / "focused_audit_config.json")
        panel, metadata, memberships = make_panel()
        graph, _ = make_graph(metadata, memberships)
        frame, manifest = make_features(panel, metadata, graph, config, horizon=7, lag_window=7)
        columns = columns_for(manifest, "xgb_tabular")
        snaps = build_snapshots(frame, columns, 7)
        self.assertEqual(snaps.columns, columns)
        groups = manifest["feature_groups"]
        self.assertFalse(set(columns) & set(groups["static_graph"] + groups["neighbor_graph"]))
        self.assertFalse([c for c in columns if c.startswith(("cal_target_", "wd_sales_"))])
        rows = snaps.rows
        train = rows["split"].eq("train").to_numpy()
        expected = ((rows[columns] - rows.loc[train, columns].mean()) / rows.loc[train, columns].std().replace(0, 1.0)).fillna(0.0)
        np.testing.assert_allclose(snaps.x.numpy().reshape(len(rows), -1), expected.to_numpy(np.float32), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(snaps.y.numpy().reshape(-1), rows["target"].to_numpy(np.float32))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class GraphNetworkTests(unittest.TestCase):
    def batch(self, o: int = 3, n: int = 6, f: int = 5, lags: int = 7):
        import torch

        torch.manual_seed(0)
        return {"x": torch.randn(o, n, f), "seq": torch.randn(o, n, 4, lags), "y": torch.rand(o, n) * 100}

    def test_full_reconciliation_makes_products_add_up_to_their_group(self) -> None:
        import torch
        from focused_audit.graph_models import HierSubgroupGNN

        model = HierSubgroupGNN(5, 16, 0.0).eval()
        with torch.no_grad():
            model.reconcile_logit.fill_(50.0)
            membership = torch.tensor(np.eye(3, dtype=np.float32)[[0, 0, 1, 1, 1, 2]])
            out = model(self.batch(), membership)
        torch.testing.assert_close(out["forecast"] @ membership, out["group"], rtol=1e-4, atol=1e-3)

    def test_twin_receives_no_messages(self) -> None:
        import torch
        from focused_audit.graph_models import RelationalSTGNN

        relations = ["sub_group", "plant"]
        model = RelationalSTGNN(5, 4, 16, 0.0, relations).eval()
        full = {r: (torch.rand(6, 6) > 0.5).float().triu(1) for r in relations}
        full = {r: a + a.T for r, a in full.items()}
        empty = {r: torch.zeros(6, 6) for r in relations}
        batch = self.batch()
        with torch.no_grad():
            twin = model(batch, empty)["forecast"]
            model.gate_logits.fill_(-1e4)
            gated_off = model(batch, full)["forecast"]
        torch.testing.assert_close(twin, gated_off)

    def test_same_seed_reproduces_forecasts(self) -> None:
        import pandas as pd
        import torch
        from focused_audit.graph_models import Snapshots, fit, predict, tensors
        from focused_audit.train_graph_models import build_model

        batch = self.batch(o=6, n=4)
        snaps = Snapshots(origins=list(pd.date_range("2023-01-01", periods=6)), nodes=list("abcd"),
                          split=np.array(["train"] * 4 + ["val"] * 2), x=batch["x"], seq=batch["seq"], y=batch["y"],
                          rows=pd.DataFrame(), columns=[f"c{i}" for i in range(5)])
        spec = {"hidden_channels": 8, "dropout": 0.1, "learning_rate": 0.01, "weight_decay": 0.0, "epochs": 4, "patience": 4,
                "group_loss_weight": 0.5, "occurrence_loss_weight": 0.1, "relations": ["sub_group"]}
        structures = {"hier_subgroup_gnn": torch.tensor(np.eye(2, dtype=np.float32)[[0, 0, 1, 1]]),
                      "relational_stgnn": {"sub_group": torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                                                                     dtype=torch.float32)}}
        for name, structure in structures.items():
            runs = []
            for _ in range(2):
                torch.manual_seed(123)  # disturb the global RNG; build_model must reseed
                net, _ = fit(build_model(name, snaps, spec, seed=0), snaps, structure, spec, seed=0)
                runs.append(predict(net, tensors(snaps, "val"), structure))
            np.testing.assert_array_equal(runs[0], runs[1], err_msg=name)

    def test_isolated_products_keep_gradients_finite(self) -> None:
        import torch
        from focused_audit.graph_models import RelationalSTGNN

        model = RelationalSTGNN(5, 4, 16, 0.0, ["sub_group"])
        adjacency = torch.zeros(6, 6)
        adjacency[0, 1] = adjacency[1, 0] = 1.0
        batch = self.batch()
        loss = (model(batch, {"sub_group": adjacency})["forecast"] - batch["y"]).abs().mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


if __name__ == "__main__":
    unittest.main()
