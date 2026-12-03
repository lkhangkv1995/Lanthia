"""Conservative, auditable cell-wise refinement of tentative cluster labels.

This agent consumes only the Receiver's measured expression and neighborhood
graph plus the Annotator's *proposed* labels/genes. No truth labels, external
reference atlas, fixed gene-signature library or per-cell LLM call is used.
Its support scores are heuristic evidence, NOT calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .schemas import AnalysisConfig, Annotation


@dataclass
class CalibrationResult:
    labels: np.ndarray
    seed_labels: np.ndarray
    support: np.ndarray
    margin: np.ndarray
    actions: np.ndarray
    class_order: list[str]
    scores: np.ndarray
    summary: dict[str, Any]


def _neighbor_votes(adata: Any, seeds: np.ndarray, labels: list[str],
                    config: AnalysisConfig) -> tuple[np.ndarray, bool]:
    """Graph-weighted votes, always excluding self-votes."""
    graph = getattr(adata, "obsp", {}).get("connectivities")
    if graph is None:
        embeddings = getattr(adata, "obsm", {})
        basis = ("X_pca_harmony" if "X_pca_harmony" in embeddings else "X_pca")
        if basis not in embeddings or len(seeds) < 3:
            return np.zeros((len(seeds), len(labels))), False
        from sklearn.neighbors import NearestNeighbors

        coords = np.asarray(embeddings[basis])
        distances, indices = NearestNeighbors(
            n_neighbors=min(config.n_neighbors + 1, len(seeds))
        ).fit(coords).kneighbors(coords)
        rows = np.repeat(np.arange(len(seeds)), indices.shape[1])
        cols = indices.ravel()
        weights = 1.0 / (1.0 + distances.ravel())
        graph = sparse.csr_matrix((weights, (rows, cols)),
                                  shape=(len(seeds), len(seeds)))
    graph = sparse.csr_matrix(graph, dtype=np.float64).copy()
    if graph.shape != (len(seeds), len(seeds)):
        raise ValueError("Receiver neighborhood graph does not match its cells")
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    # Keep only nonnegative finite edges; these are similarities, not distances.
    graph.data = np.where(np.isfinite(graph.data), np.maximum(graph.data, 0.0), 0.0)
    graph.eliminate_zeros()
    has_edges = np.asarray(graph.sum(axis=1)).ravel() > 0
    if not has_edges.any():
        return np.zeros((len(seeds), len(labels))), False
    graph = sparse.diags(1.0 / np.maximum(np.asarray(graph.sum(axis=1)).ravel(), 1e-12)) @ graph
    one_hot = np.column_stack([seeds == label for label in labels]).astype(np.float64)
    # Votes are zero for neighbors belonging to Unassigned clusters. We do NOT
    # renormalize these, so missing votes cannot masquerade as full agreement.
    return np.asarray(graph @ one_hot), True


def _marker_evidence(adata: Any, annotations: list[Annotation],
                     labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Relative per-cell expression evidence from the Annotator's measured genes.

    Gene-wise z-scoring controls for different expression levels, and the mean
    per label controls for different marker-list lengths. All computation is
    deterministic, performed in one batch and independent of truth labels.
    """
    index = {str(g): i for i, g in enumerate(adata.var_names)}
    by_label: dict[str, set[str]] = {label: set() for label in labels}
    for annotation in annotations:
        if annotation.label in by_label:
            by_label[annotation.label].update(g for g in annotation.supporting_genes
                                              if g in index)
    present = np.asarray([bool(by_label[label]) for label in labels], dtype=bool)
    values = np.zeros((adata.n_obs, len(labels)), dtype=np.float64)
    if present.sum() < 2:
        return values, present
    all_genes = sorted(set().union(*by_label.values()))
    subset = adata.X[:, [index[g] for g in all_genes]]
    x = subset.toarray() if sparse.issparse(subset) else np.asarray(subset)
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    z = np.clip((x - mean) / np.maximum(std, 1e-6), -3.0, 3.0)
    col_index = {g: i for i, g in enumerate(all_genes)}
    for j, label in enumerate(labels):
        if by_label[label]:
            values[:, j] = z[:, [col_index[g] for g in sorted(by_label[label])]].mean(axis=1)
    # Missing marker sets are not candidate-specific evidence; mark them as
    # ineligible for a new assignment and exclude from normalization.
    values[:, ~present] = -np.inf
    values -= np.max(values, axis=1, keepdims=True)
    exp = np.exp(np.clip(values / 0.75, -30, 0))
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12), present


class CalibratorAgent:
    """Refine cluster proposals per cell with evidence and abstention gates."""

    def calibrate(self, receiver: Any, annotations: list[Annotation],
                  config: AnalysisConfig) -> CalibrationResult:
        adata = receiver.adata
        clusters = adata.obs[config.cluster_key].astype(str).to_numpy()
        lookup = {a.cluster_id: a.label for a in annotations}
        seeds = np.asarray([lookup.get(group, "Unassigned") for group in clusters], dtype=str)
        labels = sorted({a.label for a in annotations if a.label != "Unassigned"})
        # The sentinel Unassigned may be longer than every seeded label.
        result = seeds.astype(object)
        actions = np.full(adata.n_obs, "retained", dtype="U16")
        support = np.zeros(adata.n_obs, dtype=float)
        margin = np.zeros(adata.n_obs, dtype=float)
        scores = np.zeros((adata.n_obs, len(labels)), dtype=np.float32)
        issues: list[str] = []
        rescued_by_expression = np.zeros(adata.n_obs, dtype=bool)

        if config.calibrate_cells and len(labels) >= 2:
            neighbors, graph_ok = _neighbor_votes(adata, seeds, labels, config)
            expression, marker_present = (_marker_evidence(adata, annotations, labels)
                                          if graph_ok else (scores, np.zeros(len(labels), dtype=bool)))
            if not graph_ok:
                issues.append("No usable neighbor graph/embedding; preserving cluster labels")
            if marker_present.sum() < 2:
                issues.append("Insufficient distinct measured marker sets for cell-wise changes")
            if graph_ok and marker_present.sum() >= 2:
                # Do not let graph agreement alone override contradicting
                # expression. Require the candidate to have measured markers.
                votes = 0.55 * neighbors + 0.45 * expression
                votes[:, ~marker_present] = 0
                scores = votes.astype(np.float32)
                best = np.argmax(votes, axis=1)
                second = np.partition(votes, -2, axis=1)[:, -2]
                support = votes[np.arange(adata.n_obs), best]
                margin = support - second
                candidate = np.asarray(labels, dtype=str)[best]
                seed_index = {label: i for i, label in enumerate(labels)}
                seed_scores = np.asarray([votes[i, seed_index[s]] if s in seed_index else 0.0
                                          for i, s in enumerate(seeds)])
                change = ((candidate != seeds)
                          & (support >= config.calibrator_min_support)
                          & (margin >= config.calibrator_min_margin)
                          & (support - seed_scores >= config.calibrator_min_switch_gain)
                          & (neighbors[np.arange(adata.n_obs), best]
                             >= config.calibrator_neighbor_support))
                # A graph can be dominated by the incorrect cluster label.
                # Within independently screened heterogeneous clusters only,
                # permit particularly strong cell-specific marker evidence
                # to override that neighborhood vote. No unseen label can be
                # invented: the candidate must be seeded by another cluster.
                hetero_ids = {str(c["cluster_id"]) for c in getattr(receiver, "clusters", [])
                              if c.get("heterogeneity_evidence", {}).get("supported") is True}
                hetero = np.isin(clusters, list(hetero_ids))
                expression_best = np.argmax(expression, axis=1)
                expression_candidate = np.asarray(labels, dtype=str)[expression_best]
                seed_expression = np.asarray([
                    expression[i, seed_index[s]] if s in seed_index else 0.0
                    for i, s in enumerate(seeds)
                ])
                rescued_by_expression = (hetero & (expression_candidate != seeds)
                    & marker_present[expression_best]
                    & (expression[np.arange(adata.n_obs), expression_best] >= 0.85)
                    & (expression[np.arange(adata.n_obs), expression_best] - seed_expression >= 0.60))
                result[change] = candidate[change]
                actions[change] = "reassigned"
                # For cells whose original cluster label is contradicted by
                # both channels but no safe alternative emerges, abstain.
                conflicts = ((~change) & (seeds != "Unassigned")
                             & (seed_scores < 0.22)
                             & (support < config.calibrator_min_support)
                             & (neighbors[np.arange(adata.n_obs), best] > 0.4))
                result[conflicts] = "Unassigned"
                actions[conflicts] = "abstained"
                result[rescued_by_expression] = expression_candidate[rescued_by_expression]
                actions[rescued_by_expression] = "reassigned"
        elif not config.calibrate_cells:
            issues.append("Per-cell calibration disabled by configuration")
        else:
            issues.append("Fewer than two candidate labels; no cross-label refinement possible")

        by_cluster = {}
        for cluster in sorted(set(clusters)):
            mask = clusters == cluster
            by_cluster[cluster] = {
                "n_cells": int(mask.sum()),
                "n_reassigned": int(np.count_nonzero(actions[mask] == "reassigned")),
                "n_abstained": int(np.count_nonzero(actions[mask] == "abstained")),
                "reassignment_fraction": round(float(np.mean(actions[mask] == "reassigned")), 4),
                "n_expression_rescued": int(np.count_nonzero(rescued_by_expression[mask])),
            }
        changed = int(np.count_nonzero(actions == "reassigned"))
        abstained = int(np.count_nonzero(actions == "abstained"))
        summary = {
            "enabled": bool(config.calibrate_cells), "n_cells": int(adata.n_obs),
            "n_reassigned": changed, "n_abstained": abstained,
            "n_expression_rescued": int(rescued_by_expression.sum()),
            "fraction_reassigned": round(changed / max(adata.n_obs, 1), 4),
            "fraction_abstained": round(abstained / max(adata.n_obs, 1), 4),
            "by_cluster": by_cluster, "issues": issues,
            "score_warning": "Heuristic support scores are NOT calibrated probabilities",
        }
        return CalibrationResult(result.astype(str), seeds, support, margin, actions,
                                 labels, scores, summary)
