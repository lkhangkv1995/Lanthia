"""Cell-level refinement must be demonstrable without Scanpy or an LLM."""

import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from lanthia.calibrator import CalibratorAgent
from lanthia.schemas import AnalysisConfig, Annotation


class Cells:
    def __init__(self, x, clusters, graph=None):
        self.X = np.asarray(x, dtype=float)
        self.obs = pd.DataFrame({"lanthia_cluster": clusters})
        self.var_names = pd.Index(["A_GENE", "B_GENE"])
        self.obsp = {"connectivities": sparse.csr_matrix(graph)} if graph is not None else {}
        self.obsm = {}
        self.n_obs = len(clusters)


class CalibratorTests(unittest.TestCase):
    def setUp(self):
        self.annotations = [
            Annotation("0", "Type A", supporting_genes=["A_GENE"]),
            Annotation("1", "Type B", supporting_genes=["B_GENE"]),
        ]

    def example(self):
        # Cell 0 sits in cluster 0 but expresses Type B and connects to Type B cells.
        x = [[0, 11], [11, 0], [12, 0], [11, 0],
             [0, 12], [0, 11], [0, 12], [0, 11]]
        graph = np.zeros((8, 8))
        for i in (1, 2, 3):
            for j in (1, 2, 3):
                if i != j:
                    graph[i, j] = 1
        for i in (0, 4, 5, 6, 7):
            for j in (0, 4, 5, 6, 7):
                if i != j:
                    graph[i, j] = 1
        return Cells(x, ["0"] * 4 + ["1"] * 4, graph)

    def test_reassigns_misclustered_cell(self):
        receiver = type("Receiver", (), {"adata": self.example()})()
        result = CalibratorAgent().calibrate(receiver, self.annotations, AnalysisConfig())
        self.assertEqual(result.seed_labels[0], "Type A")
        self.assertEqual(result.labels[0], "Type B")
        self.assertEqual(result.actions[0], "reassigned")
        self.assertEqual(result.summary["n_reassigned"], 1)
        self.assertEqual(result.summary["n_abstained"], 0)
        self.assertIn("NOT calibrated", result.summary["score_warning"])
        self.assertEqual(set(result.labels[1:]), {"Type A", "Type B"})

    def test_can_disable_reassignment(self):
        receiver = type("Receiver", (), {"adata": self.example()})()
        result = CalibratorAgent().calibrate(
            receiver, self.annotations, AnalysisConfig(calibrate_cells=False))
        self.assertTrue(np.array_equal(result.labels, result.seed_labels))
        self.assertEqual(result.summary["n_reassigned"], 0)

    def test_without_neighbor_graph_keeps_cluster_labels(self):
        data = self.example()
        data.obsp = {}
        receiver = type("Receiver", (), {"adata": data})()
        result = CalibratorAgent().calibrate(receiver, self.annotations, AnalysisConfig())
        self.assertEqual(result.labels[0], "Type A")
        self.assertTrue(any("neighbor graph" in text for text in result.summary["issues"]))

    def test_no_invented_labels_with_missing_marker(self):
        receiver = type("Receiver", (), {"adata": self.example()})()
        annotations = [Annotation("0", "Type A", supporting_genes=["MISSING"]),
                       Annotation("1", "Type B", supporting_genes=["B_GENE"])]
        result = CalibratorAgent().calibrate(receiver, annotations, AnalysisConfig())
        self.assertTrue(np.array_equal(result.labels, result.seed_labels))
        self.assertEqual(result.summary["n_reassigned"], 0)

    def test_sparse_expression_supported(self):
        data = self.example()
        data.X = sparse.csr_matrix(data.X)
        receiver = type("Receiver", (), {"adata": data})()
        result = CalibratorAgent().calibrate(receiver, self.annotations, AnalysisConfig())
        self.assertEqual(result.labels[0], "Type B")

    def test_heterogeneous_cluster_rescues_strong_expression_despite_graph(self):
        data = self.example()
        graph = np.zeros((8, 8))
        for i in range(4):
            for j in range(4):
                if i != j:
                    graph[i, j] = 1.0
        for i in range(4, 8):
            for j in range(4, 8):
                if i != j:
                    graph[i, j] = 1.0
        data.obsp["connectivities"] = sparse.csr_matrix(graph)
        receiver = type("Receiver", (), {"adata": data, "clusters": [
            {"cluster_id": "0", "heterogeneity_evidence": {"supported": True}},
            {"cluster_id": "1", "heterogeneity_evidence": {"supported": False}},
        ]})()
        result = CalibratorAgent().calibrate(receiver, self.annotations, AnalysisConfig())
        self.assertEqual(result.labels[0], "Type B")
        self.assertGreaterEqual(result.summary["n_expression_rescued"], 1)


if __name__ == "__main__":
    unittest.main()
