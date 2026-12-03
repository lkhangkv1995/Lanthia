"""Benchmark utilities with strict separation of unsupervised and typing metrics.

Offline metrics assess synthetic cluster separability, NOT LANTHIA accuracy.
LLM mode runs the actual Receiver→Annotator→Calibrator→Evaluator pipeline.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
from typing import Any

import numpy as np

from .simulation import SyntheticKit


def cluster_metrics(truth: Any, clusters: Any) -> dict[str, float]:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    import pandas as pd

    a = np.asarray(truth).astype(str)
    b = np.asarray(clusters).astype(str)
    if len(a) != len(b):
        raise ValueError("truth and clusters must have the same number of cells")
    tab = pd.crosstab(pd.Series(b), pd.Series(a))
    purity = float(tab.max(axis=1).sum() / len(a))
    return {
        "adjusted_rand_index": round(float(adjusted_rand_score(a, b)), 5),
        "normalized_mutual_information": round(float(normalized_mutual_info_score(a, b)), 5),
        "cluster_purity": round(purity, 5),
    }


def offline_separability_diagnostic(kit: SyntheticKit) -> dict[str, Any]:
    """Oracle-K KMeans/PCA check of DATASET recoverability, NOT cell typing.

    The baseline knows the true number of types, not their biological identity.
    Never present its ARI/purity as an automated annotation accuracy result.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import normalized_mutual_info_score

    x = kit.counts.astype(np.float32)
    library_size = np.maximum(1.0, x.sum(axis=1, keepdims=True))
    x = np.log1p(x / library_size * 10000.0)
    variances = x.var(axis=0)
    selected = np.argsort(variances)[-min(400, x.shape[1]):]
    x = x[:, selected]
    n_components = min(25, x.shape[1] - 1, x.shape[0] - 1)
    embedding = PCA(n_components=n_components, svd_solver="randomized",
                    random_state=kit.seed).fit_transform(x)
    labels = KMeans(n_clusters=kit.spec.n_types, n_init=5,
                    max_iter=120, random_state=kit.seed).fit_predict(embedding)
    metrics = cluster_metrics(kit.truth, labels)
    metrics["cluster_batch_nmi"] = round(float(normalized_mutual_info_score(
        labels, kit.batches)), 5) if kit.spec.n_batches > 1 else 0.0
    return {
        "kit": kit.spec.name, "mode": "offline_oracle_k_separability_only",
        "n_cells": kit.spec.n_cells, "n_genes": kit.spec.n_genes,
        "n_true_types": kit.spec.n_types, "n_batches": kit.spec.n_batches,
        "seed": kit.seed, "metrics": metrics,
        "annotation_accuracy": None,
        "warning": "Not a LANTHIA run. KMeans knows K, and has no cell-type semantics.",
    }


def annotation_metrics(truth: Any, predicted: Any, clusters: Any) -> dict[str, Any]:
    """Score actual LANTHIA labels against previously hidden per-cell truth."""
    from sklearn.metrics import accuracy_score, f1_score

    truth = np.asarray(truth).astype(str)
    predicted = np.asarray(predicted).astype(str)
    if truth.shape != predicted.shape:
        raise ValueError("Truth/prediction shapes differ")
    known = ~np.isin(predicted, ["Unassigned", "Unassigned_QC"])
    possible_labels = sorted(set(truth))
    metrics = cluster_metrics(truth, clusters)
    return {
        "annotation_accuracy_all_cells": round(float(accuracy_score(truth, predicted)), 5),
        "annotation_macro_f1": round(float(f1_score(
            truth, predicted, labels=possible_labels, average="macro", zero_division=0
        )), 5),
        "annotation_coverage": round(float(np.mean(known)), 5),
        "annotation_accuracy_assigned_cells": (
            round(float(accuracy_score(truth[known], predicted[known])), 5)
            if known.any() else None
        ),
        "clustering": metrics,
    }


def benchmark_config(kit, max_rounds=2, constrained=True, n_prompt_markers=20):
    from .schemas import AnalysisConfig
    return AnalysisConfig(
        min_genes=5, min_cells=2, max_rounds=max_rounds,
        n_hvg=min(2000, kit.spec.n_genes), n_top_markers=40,
        n_prompt_markers=n_prompt_markers,
        counts_layer="counts", resolution=0.6,
        batch_key="batch" if kit.spec.n_batches > 1 else None,
        batch_mode="review" if kit.spec.n_batches > 1 else "none",
        allowed_labels=kit.allowed_labels if constrained else None,
    )


def run_lanthia_benchmark(kit: SyntheticKit, backend: Any,
                          output_dir: str | Path | None = None,
                          max_rounds: int = 3, constrained: bool = True,
                          n_prompt_markers: int = 20) -> dict[str, Any]:
    """Real LANTHIA inference. Explicitly rejects synthetic/fake backends."""
    if backend.demo_mode:
        raise ValueError("DemoBackend cannot be used to measure annotation accuracy")
    from . import AnalysisConfig, LANTHIA

    config = benchmark_config(kit, max_rounds, constrained, n_prompt_markers)
    # `input_adata()` deliberately omits truth and all simulator gene programs.
    result = LANTHIA(backend, config).run(kit.input_adata(), kit.note(constrained))
    predictions = result.adata.obs.loc[kit.cell_ids, config.label_key].astype(str)
    seed_predictions = result.adata.obs.loc[kit.cell_ids, "lanthia_cluster_celltype"].astype(str)
    clusters = result.adata.obs.loc[kit.cell_ids, config.cluster_key].astype(str)
    metrics = annotation_metrics(kit.truth, predictions.to_numpy(), clusters.to_numpy())
    initial_groups = (result.processed.obs["lanthia_initial_cluster"].astype(str)
                      .reindex(kit.cell_ids).fillna("QC_filtered")
                      if "lanthia_initial_cluster" in result.processed.obs
                      else clusters)
    initial_clustering = cluster_metrics(kit.truth, initial_groups.to_numpy())
    metrics["clustering_before_local_splitting"] = initial_clustering
    metrics["cluster_purity_delta"] = round(
        metrics["clustering"]["cluster_purity"] - initial_clustering["cluster_purity"], 5)
    metrics["cluster_ARI_delta"] = round(
        metrics["clustering"]["adjusted_rand_index"] - initial_clustering["adjusted_rand_index"], 5)
    seed_metrics = annotation_metrics(kit.truth, seed_predictions.to_numpy(), clusters.to_numpy())
    metrics["cluster_annotation_accuracy_before_calibration"] = seed_metrics[
        "annotation_accuracy_all_cells"]
    metrics["cluster_annotation_macro_f1_before_calibration"] = seed_metrics[
        "annotation_macro_f1"]
    metrics["cluster_annotation_coverage_before_calibration"] = seed_metrics[
        "annotation_coverage"]
    metrics["per_cell_accuracy_delta"] = round(
        metrics["annotation_accuracy_all_cells"] - seed_metrics["annotation_accuracy_all_cells"], 5)
    report = {
        "kit": kit.spec.name, "mode": "lanthia_llm_annotation",
        "seed": kit.seed, "n_cells": kit.spec.n_cells,
        "n_genes": kit.spec.n_genes, "n_true_types": kit.spec.n_types,
        "constrained_vocabulary": bool(constrained),
        "n_prompt_markers": n_prompt_markers,
        "n_rounds": len(result.history), "metrics": metrics,
        "calibration": result.calibration.summary,
        "caution": "Synthetic evaluation, not generalization to real tissue data",
    }
    if output_dir:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        result.save(path / "lanthia_run")
        import pandas as pd

        pd.DataFrame({"cell_id": kit.cell_ids, "truth": kit.truth,
                      "cluster_label": seed_predictions.to_numpy(),
                      "prediction": predictions.to_numpy(),
                      "cluster": clusters.to_numpy()}).to_csv(
            path / "benchmark_predictions_vs_truth.csv", index=False
        )
        (path / "annotation_metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
    return report

