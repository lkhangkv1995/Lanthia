import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from lanthia import AnalysisConfig, LANTHIA, DemoBackend
from lanthia.receiver import ReceiverResult
from lanthia.schemas import AnalysisPlan


class TinyAnnData:
    def __init__(self, names):
        self.obs = pd.DataFrame(index=pd.Index(names))
        self.var_names = pd.Index(["G1", "G2", "G3", "G4", "G5"])
        self.layers = {"lanthia_counts": np.ones((len(names), 5), dtype=int)}
        self.X = np.ones((len(names), 5), dtype=float)
        self.obsp = {}
        self.obsm = {}
        self.uns = {}

    @property
    def obs_names(self):
        return self.obs.index

    @property
    def n_obs(self):
        return len(self.obs)

    def copy(self):
        new = TinyAnnData(list(self.obs.index))
        new.obs = self.obs.copy()
        new.X = self.X.copy()
        new.obsp = dict(self.obsp)
        new.obsm = dict(self.obsm)
        new.uns = dict(self.uns)
        return new


class WorkflowTests(unittest.TestCase):
    def test_supported_local_split_reannotates_new_cluster_ids(self):
        original = TinyAnnData(["c1", "c2", "c3", "c4"])
        processed = original.copy()
        processed.obs["lanthia_cluster"] = ["0", "0", "1", "1"]
        mixed = [{"cluster_id": "0", "n_cells": 2, "markers": [{"gene": "G1"}],
                  "heterogeneity_evidence": {"supported": True, "silhouette": 0.15,
                                             "module_a_genes": ["G1", "G2"],
                                             "module_b_genes": ["G3", "G4"]}},
                 {"cluster_id": "1", "n_cells": 2, "markers": [{"gene": "G2"}]}]
        first = ReceiverResult(processed, mixed, {"n_clusters": 2}, None, 0.6, False)
        refined = original.copy()
        refined.obs["lanthia_cluster"] = ["0_a", "0_b", "1", "1"]
        second = ReceiverResult(refined, [{"cluster_id": "0_a", "markers": [{"gene": "G1"}]},
                                         {"cluster_id": "0_b", "markers": [{"gene": "G2"}]},
                                         {"cluster_id": "1", "markers": [{"gene": "G3"}]}],
                                {"n_clusters": 3}, None, 0.6, False)
        loop = LANTHIA(DemoBackend(), AnalysisConfig(max_rounds=2, max_local_splits=1))
        with patch.object(loop.receiver, "interpret", return_value=AnalysisPlan(
            allowed_labels=["CAF", "Immune"])), \
             patch.object(loop.receiver, "process", return_value=first), \
             patch.object(loop.receiver, "split_local", return_value=second) as split:
            result = loop.run(original, "test")
        split.assert_called_once_with(first, "0")
        self.assertEqual(result.history[0]["evaluation"]["action"], "local_split")
        self.assertEqual(result.history[0]["local_splits"], ["0"])
        self.assertEqual(len(result.history), 2)
        self.assertEqual(result.history[1]["preserved_after_split"], ["1"])
        self.assertEqual(set(result.history[1]["newly_annotated_clusters"]), {"0_a", "0_b"})
        self.assertEqual(result.history[1]["annotations"][-1]["label"],
                         result.history[0]["annotations"][-1]["label"])
        self.assertEqual(set(result.adata.obs["lanthia_cluster"]), {"0_a", "0_b", "1"})

    def test_evaluator_cannot_erase_supported_label_on_reannotation(self):
        class ReversingBackend:
            demo_mode = False
            calls = 0

            def respond(self, role, instructions, payload):
                if role == "evaluator_blind":
                    return {"annotations": [{"cluster_id": "0", "label": "NK cell",
                                              "supporting_genes": ["G1"], "confidence": "high"}]}
                if role == "annotator":
                    self.calls += 1
                    label = "NK cell" if self.calls == 1 else "Unassigned"
                    return {"annotations": [{"cluster_id": "0", "label": label,
                                              "supporting_genes": ["G1"], "confidence": "high"}]}
                if role == "evaluator":
                    return {"action": "reannotate", "reason": "Model claims incorrect identity"}
                raise AssertionError(role)

        original = TinyAnnData(["c1", "c2", "c3"])
        original.obs["lanthia_cluster"] = "0"
        processed = original.copy()
        evidence = [{"cluster_id": "0", "n_cells": 3,
                     "markers": [{"gene": "G1", "pct_in": 1.0, "pct_out": 0.0}]}]
        receiver_result = ReceiverResult(processed, evidence, {"n_clusters": 1}, None,
                                         0.6, False)
        loop = LANTHIA(ReversingBackend(), AnalysisConfig(max_rounds=3))
        with patch.object(loop.receiver, "interpret", return_value=AnalysisPlan()), \
             patch.object(loop.receiver, "process", return_value=receiver_result):
            result = loop.run(original, "synthetic")
        self.assertEqual(len(result.history), 2)
        self.assertEqual(result.annotations[0].label, "NK cell")
        self.assertEqual(result.history[1]["proposed_annotations"][0]["label"], "Unassigned")
        self.assertEqual(result.history[1]["protected_clusters"], ["0"])
        self.assertTrue((result.adata.obs["lanthia_celltype"] == "NK cell").all())

    def test_preserves_qc_filtered_cells(self):
        original = TinyAnnData(["c1", "c2", "c3"])
        processed = TinyAnnData(["c1", "c2"])
        processed.obs["lanthia_cluster"] = ["0", "1"]
        evidence = [{"cluster_id": "0", "n_cells": 1, "markers": [{"gene": "G1"}]},
                    {"cluster_id": "1", "n_cells": 1, "markers": [{"gene": "G2"}]}]
        receiver_result = ReceiverResult(processed, evidence, {"n_clusters": 2}, None, 0.6, False)
        loop = LANTHIA(DemoBackend(), AnalysisConfig(max_rounds=3))
        with patch.object(loop.receiver, "interpret", return_value=AnalysisPlan(
            allowed_labels=["CAF", "Immune"])), patch.object(loop.receiver, "process",
            return_value=receiver_result):
            result = loop.run(original, "allowed_labels: CAF, Immune")
        self.assertEqual(result.adata.n_obs, 3)
        self.assertEqual(result.adata.obs.loc["c3", "lanthia_celltype"], "Unassigned_QC")
        self.assertEqual(result.adata.obs.loc["c1", "lanthia_celltype"], "CAF")
        self.assertEqual(result.adata.obs.loc["c1", "lanthia_cluster_celltype"], "CAF")
        self.assertEqual(result.adata.obs.loc["c3", "lanthia_calibration_action"], "QC_filtered")
        self.assertIn("calibration", result.history[0])
        self.assertEqual(len(result.history), 2)
        self.assertTrue(result.demo_mode)


if __name__ == "__main__":
    unittest.main()

