import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from lanthia.heterogeneity import assess_heterogeneity


class HeterogeneityTests(unittest.TestCase):
    def test_two_opposing_measured_programs_are_flagged(self):
        rng = np.random.default_rng(44)
        x = np.zeros((100, 6), dtype=float)
        x[:50, :3] = rng.uniform(4, 8, size=(50, 3))
        x[50:, 3:] = rng.uniform(4, 8, size=(50, 3))
        obj = SimpleNamespace(X=x, var_names=pd.Index([f"G{i}" for i in range(6)]),
                              obs=pd.DataFrame({"cluster": ["0"] * 100}))
        clusters = [{"cluster_id": "0", "markers": [{"gene": f"G{i}"}
                                                        for i in range(6)]}]
        assess_heterogeneity(obj, "cluster", clusters)
        evidence = clusters[0]["heterogeneity_evidence"]
        self.assertTrue(evidence["supported"])
        self.assertGreaterEqual(len(evidence["module_a_genes"]), 2)
        self.assertGreaterEqual(len(evidence["module_b_genes"]), 2)

    def test_small_cluster_not_flagged(self):
        obj = SimpleNamespace(X=np.ones((12, 6)),
                              var_names=pd.Index([f"G{i}" for i in range(6)]),
                              obs=pd.DataFrame({"cluster": ["0"] * 12}))
        clusters = [{"cluster_id": "0", "markers": [{"gene": f"G{i}"}
                                                        for i in range(6)]}]
        assess_heterogeneity(obj, "cluster", clusters)
        self.assertFalse(clusters[0]["heterogeneity_evidence"]["supported"])


if __name__ == "__main__":
    unittest.main()
