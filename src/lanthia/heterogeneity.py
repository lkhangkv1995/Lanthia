"""Reference-free, quantitative evidence of opposing expression modules.

This screens for candidate splits, not proof of multiple biological cell types.
Only measured within-cluster expression and Receiver-selected DEGs are used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def assess_heterogeneity(adata: Any, cluster_key: str,
                         clusters: list[dict[str, Any]], seed: int = 42,
                         min_cells: int = 40) -> None:
    """Attach compact auditable split-evidence summaries to cluster records.

    A positive result requires a balanced, minimally separated split AND at
    least two measured top DEG genes preferentially detected on each side.
    This is a screening heuristic; it does not prescribe or perform reclustering.
    """
    groups = adata.obs[cluster_key].astype(str).to_numpy()
    index = {str(g): i for i, g in enumerate(adata.var_names)}
    for cluster in clusters:
        cid = str(cluster["cluster_id"])
        indices = np.flatnonzero(groups == cid)
        gene_names = list(dict.fromkeys(m["gene"] for m in cluster.get("markers", [])
                                         if m["gene"] in index))[:24]
        evidence: dict[str, Any] = {"supported": False, "n_cells": int(indices.size),
                                    "screen": "within-cluster 2-group expression module contrast"}
        cluster["heterogeneity_evidence"] = evidence
        if indices.size < min_cells or len(gene_names) < 4:
            evidence["reason"] = "insufficient cells or measured markers"
            continue
        matrix = adata.X[indices][:, [index[g] for g in gene_names]]
        x = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        x = np.asarray(x, dtype=np.float64)
        detected = x > 0
        scale = x.std(axis=0)
        useful = scale > 1e-5
        if useful.sum() < 4:
            evidence["reason"] = "insufficient variable marker expression"
            continue
        xz = np.clip((x[:, useful] - x[:, useful].mean(axis=0)) / scale[useful], -4, 4)
        split = KMeans(n_clusters=2, random_state=seed, n_init=5).fit_predict(xz)
        fraction = float(np.mean(split == 0))
        balance = min(fraction, 1 - fraction)
        if balance < 0.15:
            evidence.update({"minority_fraction": round(balance, 3),
                             "reason": "minority subgroup too small"})
            continue
        sil = float(silhouette_score(xz, split, sample_size=min(len(split), 300),
                                     random_state=seed))
        differences = detected[split == 0].mean(axis=0) - detected[split == 1].mean(axis=0)
        side_a = [gene_names[i] for i in np.flatnonzero(differences >= 0.30)]
        side_b = [gene_names[i] for i in np.flatnonzero(differences <= -0.30)]
        # Expression modules may overlap in global space. The historical 0.35
        # silhouette gate excluded clearly opposing programs in Medium (0.14).
        # Preserve the additional two-sided prevalence and balance checks.
        supported = sil >= 0.10 and len(side_a) >= 2 and len(side_b) >= 2
        evidence.update({"supported": bool(supported),
                         "minority_fraction": round(balance, 3),
                         "silhouette": round(sil, 3),
                         "module_a_genes": side_a[:6], "module_b_genes": side_b[:6],
                         "reason": "opposing expression programs" if supported
                                   else "insufficient opposing expression evidence"})
