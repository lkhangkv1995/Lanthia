"""End-to-end test in CI; automatically skipped in environments lacking Scanpy."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from lanthia import AnalysisConfig, LANTHIA, DemoBackend


@unittest.skipUnless(importlib.util.find_spec("scanpy") and
                     importlib.util.find_spec("anndata"), "Scanpy not installed")
class ScanpySmokeTests(unittest.TestCase):
    def test_synthetic_end_to_end_with_output(self):
        import anndata as ad
        import scanpy as sc

        rng = np.random.default_rng(42)
        n_cells, n_genes = 180, 100
        x = rng.poisson(0.3, size=(n_cells, n_genes)).astype(np.int32)
        for start, g0 in ((0, 0), (60, 5), (120, 10)):
            x[start:start + 60, g0:g0 + 5] += 12
        names = [f"gene_{i:03d}" for i in range(n_genes)]
        adata = ad.AnnData(
            X=x, obs=pd.DataFrame(index=[f"cell_{i:03d}" for i in range(n_cells)]),
            var=pd.DataFrame(index=names),
        )
        adata.obs["batch"] = ["a", "b"] * (n_cells // 2)
        adata.layers["counts"] = adata.X.copy()
        config = AnalysisConfig(min_genes=0, min_cells=1, max_rounds=3,
                                n_hvg=60, n_top_markers=12, counts_layer="counts")
        result = LANTHIA(DemoBackend(), config).run(
            adata, "allowed_labels: X, Y, Z\nConsider batch effects in adata.obs.batch"
        )
        self.assertEqual(result.adata.n_obs, n_cells)
        self.assertGreaterEqual(len(result.annotations), 2)
        self.assertTrue(result.demo_mode)
        with tempfile.TemporaryDirectory() as temp:
            directory = result.save(temp)
            self.assertTrue((directory / "run_report.json").is_file())
            output = sc.read_h5ad(Path(directory) / "annotated_all_cells.h5ad")
            self.assertEqual(output.n_obs, n_cells)
            self.assertIn(config.label_key, output.obs)

