from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focused_audit.common import Config
from focused_audit.preprocessing import make_features, make_graph, make_panel, validate_raw
from focused_audit.run_fair_tuning_sensitivity import ALL_MODELS, gnn_grid


class PublicReleaseContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = Config.load(ROOT / "focused_audit_config.json")
        cls.panel, cls.metadata, cls.memberships = make_panel()
        cls.graph, cls.edges = make_graph(cls.metadata, cls.memberships)

    def test_dataset_reconciliation_and_graph_counts(self) -> None:
        report = validate_raw()
        self.assertEqual(report["temporal_products"], 41)
        self.assertEqual(report["clean_products"], 40)
        self.assertEqual(report["excluded_temporal_only"], ["POP001L12P.1"])
        self.assertEqual(self.graph.number_of_nodes(), 40)
        self.assertEqual(self.graph.number_of_edges(), 684)
        self.assertEqual(int(self.edges["weight"].sum()), 1252)

    def test_feature_store_is_shifted_before_origin(self) -> None:
        features, manifest = make_features(
            self.panel, self.metadata, self.graph, self.config, horizon=7, lag_window=7
        )
        row = features.iloc[200]
        changed = self.panel.copy()
        changed.loc[
            (changed["node_id"] == row["node_id"])
            & (changed["date"] >= row["forecast_origin"]),
            "sales_order",
        ] += 999999
        rebuilt, _ = make_features(
            changed, self.metadata, self.graph, self.config, horizon=7, lag_window=7
        )
        match = rebuilt[
            (rebuilt["node_id"] == row["node_id"])
            & (rebuilt["forecast_origin"] == row["forecast_origin"])
        ].iloc[0]
        columns = sum(manifest["feature_groups"].values(), [])
        np.testing.assert_allclose(
            row[columns].astype(float), match[columns].astype(float), equal_nan=True
        )

    def test_final_gnn_search_contract(self) -> None:
        self.assertEqual(
            ALL_MODELS,
            [
                "persistence",
                "xgb_tabular",
                "xgb_static_graph",
                "xgb_neighbor_graph",
                "graphsage",
                "gat",
            ],
        )
        sage = gnn_grid(self.config, "graphsage", 24)
        gat = gnn_grid(self.config, "gat", 24)
        self.assertEqual(len(sage), 24)
        self.assertEqual(len(gat), 24)
        self.assertEqual({item["hidden_channels"] for item in sage}, {32, 64})
        self.assertEqual({item["hidden_channels"] for item in gat}, {32})
        self.assertTrue(all("heads" not in item for item in sage))
        self.assertTrue(all("heads" in item for item in gat))

    def test_archived_manifest_uses_300_epoch_contract(self) -> None:
        path = ROOT / "paper" / "evidence" / "inputs" / "gnn_manifests" / "graphsage" / "h7_l30_seed0.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["parameters"]["epochs"], 300)
        self.assertEqual(manifest["parameters"]["patience"], 40)


if __name__ == "__main__":
    unittest.main()
