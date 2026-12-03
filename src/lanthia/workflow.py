"""Bounded orchestration and a full-cell output with auditable provenance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any

from .agents import AnnotatorAgent, EvaluatorAgent, check_gene_evidence
from .calibrator import CalibratorAgent, CalibrationResult
from .receiver import ReceiverAgent, ReceiverResult
from .schemas import AnalysisConfig, AnalysisPlan, Annotation, Decision


@dataclass
class RunResult:
    adata: Any  # original cells preserved; QC-excluded cells get Unassigned_QC
    processed: Any  # filtered, normalized, embedded cells for plotting
    plan: AnalysisPlan
    config: AnalysisConfig
    annotations: list[Annotation]
    history: list[dict[str, Any]]
    qc: dict[str, Any]
    demo_mode: bool
    calibration: CalibrationResult

    def summary(self) -> dict[str, Any]:
        return {
            "demo_mode": self.demo_mode,
            "n_input_cells": int(self.adata.n_obs),
            "n_analyzed_cells": int(self.processed.n_obs),
            "n_clusters": len(self.annotations),
            "n_rounds": len(self.history),
            "final_action": self.history[-1]["evaluation"]["action"],
            "qc": self.qc,
            "warnings": self.history[-1]["evaluation"].get("issues", []),
            "n_cells_reassigned": self.calibration.summary["n_reassigned"],
            "n_cells_abstained": self.calibration.summary["n_abstained"],
            "fraction_cells_reassigned": self.calibration.summary["fraction_reassigned"],
        }

    def save(self, output_dir: str | Path) -> Path:
        """Write labeled AnnData, cluster annotations and complete analysis history."""
        import pandas as pd
        from dataclasses import asdict

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.adata.write_h5ad(directory / "annotated_all_cells.h5ad")
        self.processed.write_h5ad(directory / "processed_cells.h5ad")
        pd.DataFrame([a.to_dict() for a in self.annotations]).to_csv(
            directory / "cluster_annotations.csv", index=False
        )
        self.processed.obs[[self.config.cluster_key, "lanthia_cluster_celltype",
                            self.config.label_key, "lanthia_celltype_support",
                            "lanthia_celltype_margin", "lanthia_calibration_action"]].to_csv(
            directory / "cell_annotations.csv", index_label="cell_id"
        )
        record = {
            "summary": self.summary(), "config": asdict(self.config),
            "plan": self.plan.to_dict(), "history": self.history,
            "warning": ("DEMO MODE: annotations are simulated, not scientifically valid"
                        if self.demo_mode else "Unvalidated research predictions"),
        }
        (directory / "run_report.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        return directory


class LANTHIA:
    """Four-agent workflow: receiver, annotator, calibrator, evaluator.

    No agent can run free-form Python. The Receiver alone owns deterministic
    analytical operations; evaluation requests are validated and bounded.
    """

    def __init__(self, backend: Any, config: AnalysisConfig | None = None):
        self.backend = backend
        self.config = config or AnalysisConfig()
        self.receiver = ReceiverAgent(backend, self.config)
        self.annotator = AnnotatorAgent(backend, n_prompt_markers=self.config.n_prompt_markers)
        self.calibrator = CalibratorAgent()
        self.evaluator = EvaluatorAgent(backend, n_prompt_markers=self.config.n_prompt_markers)

    def run(self, adata: Any, note: str) -> RunResult:
        if not adata.obs_names.is_unique:
            raise ValueError("Input observation names must be unique to preserve cell identities")
        if not adata.var_names.is_unique:
            raise ValueError("Input gene names must be unique")
        plan = self.receiver.interpret(adata, note)
        receiver = self.receiver.process(adata, plan)
        history: list[dict[str, Any]] = []
        feedback: list[str] = []
        previous_label_signature = None
        previous_annotations: list[Annotation] | None = None
        preserved_after_split: dict[str, Annotation] = {}
        remaining_local_splits = (self.config.max_local_splits
                                  if self.config.enable_local_splitting else 0)
        final_annotations: list[Annotation] = []
        final_calibration: CalibrationResult | None = None
        for round_index in range(self.config.max_rounds):
            changed_clusters = [c for c in receiver.clusters
                                if str(c["cluster_id"]) not in preserved_after_split]
            newly_annotated, structural_issues = self.annotator.annotate(
                changed_clusters, plan, feedback=feedback
            )
            # Local splitting changes only the parent clusters. All untouched
            # clusters keep their earlier labels; they must not be silently
            # reinterpreted when DEGs are recomputed for the new partition.
            proposed = {a.cluster_id: a for a in newly_annotated}
            proposed.update(preserved_after_split)
            annotations = [proposed[str(c["cluster_id"])] for c in receiver.clusters]
            locked_ids = set(preserved_after_split)
            preserved_after_split = {}
            proposed_annotations = [a.to_dict() for a in annotations]
            protected_clusters: list[str] = []
            if previous_annotations is not None:
                old_by_id = {a.cluster_id: a for a in previous_annotations}
                for index, candidate in enumerate(annotations):
                    old = old_by_id.get(candidate.cluster_id)
                    if old is None or old.label in {"Unassigned", "Unassigned_QC"}:
                        continue
                    if old.label == candidate.label:
                        continue
                    # For a fixed clustering, an unsupported model critique
                    # cannot silently erase an assigned label with measured
                    # supporting evidence. Overrides require validation issues.
                    if not check_gene_evidence([old], receiver, self.config.cluster_key):
                        annotations[index] = old
                        protected_clusters.append(old.cluster_id)
            validation_issues = structural_issues + check_gene_evidence(
                annotations, receiver, self.config.cluster_key
            )
            calibration = self.calibrator.calibrate(receiver, annotations, self.config)
            previous_decisions = [h["evaluation"] for h in history]
            decision = self.evaluator.evaluate(
                receiver, annotations, plan, validation_issues, round_index,
                self.config.max_rounds, previous_decisions, calibration.summary,
            )
            annotations = self.evaluator.adjudicate(
                receiver, annotations, self.config.cluster_key,
                locked_ids=locked_ids,
            )
            if any(item["accepted"] for item in self.evaluator.adjudication):
                calibration = self.calibrator.calibrate(receiver, annotations, self.config)
            next_receiver = None
            split_targets: list[str] = []
            if remaining_local_splits and round_index < self.config.max_rounds - 1:
                candidates = [c for c in receiver.clusters
                              if c.get("heterogeneity_evidence", {}).get("supported") is True]
                candidates.sort(key=lambda c: (
                    min(len(c["heterogeneity_evidence"].get("module_a_genes", [])),
                        len(c["heterogeneity_evidence"].get("module_b_genes", []))),
                    c["heterogeneity_evidence"].get("silhouette", 0)
                ), reverse=True)
                for item in candidates[:remaining_local_splits]:
                    cid = str(item["cluster_id"])
                    try:
                        next_receiver = self.receiver.split_local(next_receiver or receiver, cid)
                        split_targets.append(cid)
                    except ValueError:
                        continue
                if split_targets:
                    remaining_local_splits -= len(split_targets)
                    decision.action = "local_split"
                    decision.target_clusters = split_targets
                    decision.reason = ("Receiver-verified opposing expression modules; "
                                       "locally split and recompute cluster DEGs")
            signature = tuple((a.cluster_id, a.label, tuple(a.supporting_genes))
                              for a in annotations)
            # Prevent a no-op LLM feedback loop. Genuine ambiguity stays visible.
            if decision.action == "reannotate" and signature == previous_label_signature:
                decision.action = "finish"
                decision.issues.append("No change after repeat annotation; stopped at plateau")
            if round_index == self.config.max_rounds - 1 and decision.action != "finish":
                decision.issues.append("Iteration budget exhausted; uncertainties remain")
                decision.action = "finish"
            history.append({
                "round": round_index + 1, "receiver_qc": receiver.qc,
                "receiver_clusters": receiver.clusters,
                "annotations": [a.to_dict() for a in annotations],
                "proposed_annotations": proposed_annotations,
                "protected_clusters": protected_clusters,
                "preserved_after_split": sorted(locked_ids),
                "newly_annotated_clusters": [str(c["cluster_id"]) for c in changed_clusters],
                "raw_annotator_responses": self.annotator.raw_responses,
                "annotator_audit": self.annotator.audit,
                "raw_evaluator_response": self.evaluator.raw_response,
                "raw_blind_evaluator_response": self.evaluator.raw_blind_response,
                "blind_evaluator_annotations": [a.to_dict() for a in self.evaluator.blind_annotations],
                "adjudication": self.evaluator.adjudication,
                "calibration": calibration.summary,
                "evaluation": decision.to_dict(),
                "local_splits": split_targets,
            })
            final_annotations = annotations
            previous_annotations = annotations
            final_calibration = calibration
            previous_label_signature = signature
            if decision.action == "finish":
                break
            feedback = ([decision.reason[:300]] + [s[:180] for s in decision.issues[:5]])
            if decision.action == "local_split":
                retained_ids = {str(c["cluster_id"]) for c in next_receiver.clusters}
                preserved_after_split = {a.cluster_id: a for a in annotations
                                         if a.cluster_id in retained_ids}
                receiver = next_receiver
                previous_label_signature = None
                previous_annotations = None
            elif decision.action == "recluster":
                receiver = self.receiver.process(
                    adata, plan, resolution=decision.suggested_resolution,
                    enable_harmony=receiver.batch_corrected,
                )
                previous_label_signature = None
                previous_annotations = None
            elif decision.action == "integrate_batch":
                receiver = self.receiver.process(
                    adata, plan, resolution=receiver.resolution, enable_harmony=True,
                )
                previous_label_signature = None
                previous_annotations = None

        # Return the original cells, including ones filtered by QC, with safe
        # explicit sentinel values instead of silently losing observations.
        full = adata.copy()
        assert final_calibration is not None
        label_key = self.config.label_key
        cluster_key = self.config.cluster_key
        full.obs[label_key] = "Unassigned_QC"
        full.obs[cluster_key] = "QC_filtered"
        cluster_values = receiver.adata.obs[cluster_key].astype(str)
        labels = final_calibration.labels
        full.obs.loc[receiver.adata.obs_names, cluster_key] = cluster_values.to_numpy()
        full.obs.loc[receiver.adata.obs_names, label_key] = labels
        full.obs["lanthia_cluster_celltype"] = "Unassigned_QC"
        full.obs["lanthia_calibration_action"] = "QC_filtered"
        full.obs["lanthia_celltype_support"] = 0.0
        full.obs["lanthia_celltype_margin"] = 0.0
        obs_names = receiver.adata.obs_names
        full.obs.loc[obs_names, "lanthia_cluster_celltype"] = final_calibration.seed_labels
        full.obs.loc[obs_names, "lanthia_calibration_action"] = final_calibration.actions
        full.obs.loc[obs_names, "lanthia_celltype_support"] = final_calibration.support
        full.obs.loc[obs_names, "lanthia_celltype_margin"] = final_calibration.margin
        full.uns["lanthia"] = {
            "version": "0.3.7", "demo_mode": bool(self.backend.demo_mode),
            "n_iterations": len(history), "allowed_labels": plan.allowed_labels or [],
            "batch_key": plan.batch_key or "", "batch_mode": plan.batch_mode,
            "calibrator_labels": final_calibration.class_order,
            "caution": "Research annotation; support is NOT a calibrated probability",
        }
        receiver.adata.obs[label_key] = labels
        receiver.adata.obs["lanthia_cluster_celltype"] = final_calibration.seed_labels
        receiver.adata.obs["lanthia_calibration_action"] = final_calibration.actions
        receiver.adata.obs["lanthia_celltype_support"] = final_calibration.support
        receiver.adata.obs["lanthia_celltype_margin"] = final_calibration.margin
        receiver.adata.obsm["lanthia_celltype_support_matrix"] = final_calibration.scores
        receiver.adata.uns["lanthia_support_labels"] = final_calibration.class_order
        return RunResult(
            adata=full, processed=receiver.adata,
            plan=plan, config=self.config, annotations=final_annotations,
            history=history, qc=receiver.qc, demo_mode=self.backend.demo_mode,
            calibration=final_calibration,
        )

