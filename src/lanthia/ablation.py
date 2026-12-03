"""Fixed-partition, shared-prediction agent ablation (v0.3.9).

No simulated truth or known K enters the Receiver, Annotator, or reviewers.
The 2x2 comparison isolates biological review and calibration on the same
partition; it is deliberately not an ablation of the entire adaptive loop.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .agents import AnnotatorAgent, EvaluatorAgent, check_gene_evidence
from .benchmark import annotation_metrics, benchmark_config, cluster_metrics
from .calibrator import CalibratorAgent
from .receiver import ReceiverAgent


def prepare_fixed_partition(receiver_agent, source, plan, config):
    """Use the unchanged v0.3.6 Receiver and its deterministic split ranking."""
    receiver = receiver_agent.process(source, plan)
    initial = receiver.adata.obs[config.cluster_key].astype(str).copy()
    events = []
    candidates = [c for c in receiver.clusters
                  if c.get("heterogeneity_evidence", {}).get("supported") is True]
    candidates.sort(key=lambda c: (
        min(len(c["heterogeneity_evidence"].get("module_a_genes", [])),
            len(c["heterogeneity_evidence"].get("module_b_genes", []))),
        c["heterogeneity_evidence"].get("silhouette", 0)), reverse=True)
    if config.enable_local_splitting:
        for item in candidates[:config.max_local_splits]:
            cid = str(item["cluster_id"])
            try:
                receiver = receiver_agent.split_local(receiver, cid)
                events.append({"parent": cid, "accepted": True})
            except ValueError as exc:
                events.append({"parent": cid, "accepted": False, "reason": str(exc)})
    return receiver, initial, events


def fixed_partition_predictions(receiver: Any, plan: Any, config: Any,
                                backend: Any) -> dict[str, Any]:
    """Run A/B/C/D with ONE initial annotation, without receiving truth."""
    if backend.demo_mode:
        raise ValueError("Ablation accuracy requires a genuine LLM backend")
    annotator = AnnotatorAgent(backend, n_prompt_markers=config.n_prompt_markers)
    evaluator = EvaluatorAgent(backend, n_prompt_markers=config.n_prompt_markers)
    calibrator = CalibratorAgent()
    initial, structure_issues = annotator.annotate(receiver.clusters, plan)
    initial_stats = check_gene_evidence(initial, receiver, config.cluster_key)
    # Blind calls are isolated from the initial responses and labels.
    blind_issues = evaluator.review_independently(receiver.clusters, plan)
    reviewed = evaluator.adjudicate(receiver, deepcopy(initial), config.cluster_key)
    reviewed_stats = check_gene_evidence(reviewed, receiver, config.cluster_key)
    off = replace(config, calibrate_cells=False)
    on = replace(config, calibrate_cells=True)
    branches = {
        "A": calibrator.calibrate(receiver, initial, off),
        "B": calibrator.calibrate(receiver, reviewed, off),
        "C": calibrator.calibrate(receiver, initial, on),
        "D": calibrator.calibrate(receiver, reviewed, on),
    }
    return {"branches": branches, "initial": initial, "reviewed": reviewed,
            "audit": {"annotator": annotator.audit, "blind_reviewer": evaluator.blind_audit,
                      "adjudication": evaluator.adjudication,
                      "initial_structure_issues": structure_issues,
                      "initial_statistical_issues": initial_stats,
                      "blind_structure_issues": blind_issues,
                      "reviewed_statistical_issues": reviewed_stats}}


def run_agent_ablation(kit, backend, output_dir=None, constrained=True,
                       n_prompt_markers=20, max_local_splits=2):
    """Run all four branches, then score once against withheld synthetic labels."""
    if backend.demo_mode:
        raise ValueError("DemoBackend cannot be used for annotation accuracy")
    config = benchmark_config(kit, max_rounds=2, constrained=constrained,
                              n_prompt_markers=n_prompt_markers)
    config = replace(config, max_local_splits=max_local_splits)
    source = kit.input_adata()
    agent = ReceiverAgent(backend, config)
    plan = agent.interpret(source, kit.note(constrained))
    receiver, initial_groups, splits = prepare_fixed_partition(agent, source, plan, config)
    try:
        result = fixed_partition_predictions(receiver, plan, config, backend)
    finally:
        if output_dir is not None:
            diagnostics = Path(output_dir)
            diagnostics.mkdir(parents=True, exist_ok=True)
            (diagnostics / "llm_transport_failures.json").write_text(json.dumps(getattr(backend, "failures", []), indent=2), encoding="utf-8")
    # Inference is finished before truth is accessed for scoring.
    ids = pd.Index(kit.cell_ids)
    processed_ids = receiver.adata.obs_names
    groups = receiver.adata.obs[config.cluster_key].astype(str).reindex(ids).fillna("QC_filtered")
    before = initial_groups.reindex(ids).fillna("QC_filtered")
    truth = np.asarray(kit.truth).astype(str)
    cells = pd.DataFrame({"cell_id": ids, "truth": truth, "cluster": groups.to_numpy(),
                          "initial_cluster": before.to_numpy()})
    rows, type_rows = [], []
    from sklearn.metrics import classification_report
    labels = sorted(set(truth))
    for branch, pred in result["branches"].items():
        cells[branch] = pd.Series(pred.labels, index=processed_ids).reindex(ids).fillna("Unassigned_QC").to_numpy()
        metrics = annotation_metrics(truth, cells[branch], groups.to_numpy())
        rows.append({"branch": branch, "evaluator": branch in {"B", "D"},
                     "calibrator": branch in {"C", "D"},
                     "accuracy": metrics["annotation_accuracy_all_cells"],
                     "macro_f1": metrics["annotation_macro_f1"],
                     "coverage": metrics["annotation_coverage"],
                     "assigned_accuracy": metrics["annotation_accuracy_assigned_cells"],
                     "cells_reassigned": pred.summary["n_reassigned"],
                     "cells_abstained": pred.summary["n_abstained"]})
        class_report = classification_report(truth, cells[branch], labels=labels,
                                             output_dict=True, zero_division=0)
        type_rows.extend({"branch": branch, "cell_type": name,
                          "n_true": int(class_report[name]["support"]),
                          "f1": class_report[name]["f1-score"]} for name in labels)
    comparisons = []
    for left, right, purpose in [("A", "B", "Evaluator without calibration"),
                                 ("A", "C", "Calibrator without evaluation"),
                                 ("B", "D", "Calibrator after evaluation"),
                                 ("C", "D", "Evaluator with calibration"),
                                 ("A", "D", "Combined agents")]:
        changed = cells[left] != cells[right]
        fixed = (cells[left] != cells.truth) & (cells[right] == cells.truth)
        harmed = (cells[left] == cells.truth) & (cells[right] != cells.truth)
        comparisons.append({"comparison": f"{left} → {right}", "purpose": purpose,
                            "changed_cells": int(changed.sum()), "errors_fixed": int(fixed.sum()),
                            "errors_introduced": int(harmed.sum()),
                            "accuracy_delta_pp": float((fixed.sum() - harmed.sum()) * 100 / len(cells))})
    cluster_rows = []
    a_by = {a.cluster_id: a for a in result["initial"]}
    b_by = {a.cluster_id: a for a in result["reviewed"]}
    for cid, sub in cells.groupby("cluster", sort=False):
        counts = sub.truth.value_counts()
        a, b = a_by.get(cid), b_by.get(cid)
        cluster_rows.append({"cluster": cid, "n_cells": len(sub),
                             "oracle_majority_type": counts.index[0],
                             "oracle_purity": float(counts.iloc[0] / len(sub)),
                             "A_label": a.label if a else "Unassigned_QC",
                             "B_label": b.label if b else "Unassigned_QC",
                             "A_lineage": a.lineage if a else None,
                             "B_lineage": b.lineage if b else None,
                             "A_genes": ", ".join(a.supporting_genes) if a else "",
                             "B_genes": ", ".join(b.supporting_genes) if b else "",
                             "A_accuracy": float((sub.A == sub.truth).mean()),
                             "B_accuracy": float((sub.B == sub.truth).mean())})
    report = {"version": "0.3.9", "kit": kit.spec.name, "seed": kit.seed,
              "constrained": constrained, "n_prompt_markers": n_prompt_markers,
              "max_local_splits": max_local_splits, "splits": splits,
              "clustering_before": cluster_metrics(truth, before.to_numpy()),
              "clustering_after": cluster_metrics(truth, groups.to_numpy()),
              "metrics": rows, "comparisons": comparisons,
              "invalid_llm_attempts": len(getattr(backend, "failures", [])),
              "technical_abstentions_initial": sum(bool(x["response"].get("technical_failure")) for x in result["audit"]["annotator"]),
              "warnings": ["Synthetic results do not establish real-data generalization.",
                           "Reviewer and adjudicator use the same LLM; their opinions are correlated.",
                           "Fixed-partition review is not the full iterative Evaluator."]}
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path / "ablation_summary.csv", index=False)
        pd.DataFrame(comparisons).to_csv(path / "agent_effects.csv", index=False)
        pd.DataFrame(type_rows).to_csv(path / "per_type_f1.csv", index=False)
        pd.DataFrame(cluster_rows).to_csv(path / "cluster_comparison.csv", index=False)
        cells.to_csv(path / "predictions_vs_truth.csv", index=False)
        for branch, pred in result["branches"].items():
            receiver.adata.obs[f"lanthia_ablation_{branch}"] = pred.labels
        receiver.adata.write_h5ad(path / "fixed_partition.h5ad")
        (path / "ablation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        audit = {**result["audit"], "receiver_clusters": receiver.clusters,
                 "initial_annotations": [a.to_dict() for a in result["initial"]],
                 "reviewed_annotations": [a.to_dict() for a in result["reviewed"]],
                 "backend_calls": getattr(backend, "calls", [])}
        (path / "annotation_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    return report
