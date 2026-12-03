import unittest

import numpy as np
import pandas as pd

from lanthia.receiver import spatial_coherence


class MiniSpatial:
    def __init__(self, coords, labels, batch):
        self.obsm = {"spatial": np.asarray(coords, dtype=float)}
        self.obs = pd.DataFrame({"cluster": labels, "batch": batch})
        self.n_obs = len(labels)


class SpatialTests(unittest.TestCase):
    def test_coherent_clusters_have_high_local_agreement(self):
        adata = MiniSpatial(
            [[0, 0], [0, 1], [0, 2], [100, 100], [100, 101], [100, 102]],
            ["A", "A", "A", "B", "B", "B"],
            ["patient1"] * 6,
        )
        result = spatial_coherence(adata, "cluster", "batch", k=2)
        self.assertAlmostEqual(result["A"], 1.0)
        self.assertAlmostEqual(result["B"], 1.0)

    def test_missing_spatial_is_empty(self):
        adata = MiniSpatial([[0, 0], [1, 1], [2, 2]], ["A"] * 3, ["x"] * 3)
        adata.obsm = {}
        self.assertEqual(spatial_coherence(adata, "cluster"), {})


if __name__ == "__main__":
    unittest.main()

