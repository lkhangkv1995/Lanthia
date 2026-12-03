import importlib.util
import tempfile
import unittest

import numpy as np

from lanthia import KITS, DemoBackend, simulate_kit
from lanthia.benchmark import annotation_metrics, offline_separability_diagnostic, run_lanthia_benchmark
from lanthia.simulation import CELL_PROGRAMS


class SimulationTests(unittest.TestCase):
    def test_exact_shapes_and_truth_separation(self):
        for name, spec in KITS.items():
            with self.subTest(kit=name):
                kit = simulate_kit(name, seed=42)
                self.assertEqual(kit.counts.shape, (spec.n_cells, spec.n_genes))
                self.assertEqual(len(kit.genes), spec.n_genes)
                self.assertEqual(len(set(kit.genes)), spec.n_genes)
                self.assertEqual(len(set(kit.truth)), spec.n_types)
                if name == "hard":
                    self.assertEqual(spec.n_cells, 6000)
                    self.assertGreaterEqual(min(np.unique(kit.truth, return_counts=True)[1]), 75)
                self.assertTrue(np.issubdtype(kit.counts.dtype, np.integer))
                self.assertTrue((kit.counts >= 0).all())
                self.assertIn("allowed_labels:", kit.note(constrained=True))
                self.assertNotIn("allowed_labels:", kit.note(constrained=False))
                for marker in CELL_PROGRAMS[0][1]:
                    self.assertNotIn(marker, kit.note())

    def test_reproducible_counts(self):
        a, b = simulate_kit("easy", 99), simulate_kit("easy", 99)
        self.assertTrue(np.array_equal(a.counts, b.counts))
        self.assertTrue(np.array_equal(a.truth, b.truth))

    def test_expanded_panels_use_additional_real_symbols_and_hide_truth(self):
        baseline = simulate_kit("easy")
        expanded = simulate_kit("easy_300")
        rich = simulate_kit("easy_1000")
        self.assertEqual(expanded.counts.shape, (600, 300))
        self.assertEqual(rich.counts.shape, (600, 1000))
        self.assertIn("CD3G", expanded.genes)
        self.assertIn("CD19", expanded.genes)
        self.assertIn("NCR1", expanded.genes)
        self.assertGreater(len([g for g in expanded.genes if not g.startswith("GENE_")]),
                           len([g for g in baseline.genes if not g.startswith("GENE_")]))
        self.assertNotIn("CD3G", expanded.note())
        self.assertEqual(len(set(rich.genes)), rich.spec.n_genes)

    def test_npz_has_no_ground_truth(self):
        kit = simulate_kit("easy")
        with tempfile.TemporaryDirectory() as temp:
            directory = kit.save(temp, write_h5ad=False)
            with np.load(directory / "simulation_data.npz") as payload:
                self.assertEqual(set(payload.files), {"counts", "genes", "cell_ids", "batches"})
            self.assertTrue((directory / "ground_truth.csv").exists())

    def test_demo_backend_cannot_score_annotations(self):
        with self.assertRaisesRegex(ValueError, "DemoBackend"):
            run_lanthia_benchmark(simulate_kit("easy"), DemoBackend())

    def test_annotation_scoring(self):
        truth = ["A", "A", "B", "B"]
        metrics = annotation_metrics(truth, ["A", "Unassigned", "B", "B"], [0, 0, 1, 1])
        self.assertEqual(metrics["annotation_accuracy_all_cells"], 0.75)
        self.assertEqual(metrics["annotation_coverage"], 0.75)
        self.assertEqual(metrics["clustering"]["adjusted_rand_index"], 1.0)

    def test_difficulty_order_at_fixed_seed(self):
        easy = offline_separability_diagnostic(simulate_kit("easy"))
        medium = offline_separability_diagnostic(simulate_kit("medium"))
        hard = offline_separability_diagnostic(simulate_kit("hard"))
        e, m, h = [r["metrics"]["adjusted_rand_index"] for r in (easy, medium, hard)]
        self.assertGreater(e, 0.9)
        self.assertGreater(m, h)
        self.assertGreater(h, 0.02)
        self.assertIsNone(easy["annotation_accuracy"])


@unittest.skipUnless(importlib.util.find_spec("anndata"), "anndata not installed")
class AnnDataLeakageTests(unittest.TestCase):
    def test_agents_receive_no_true_labels(self):
        adata = simulate_kit("medium").input_adata()
        self.assertNotIn("true_celltype", adata.obs.columns)
        self.assertNotIn("marker_programs", adata.uns)
        self.assertEqual(adata.n_vars, 500)

