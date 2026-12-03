"""Annotator and Evaluator: scientific suggestions, never arbitrary execution."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .prompts import ANNOTATOR, EVALUATOR, EVALUATOR_BLIND
from .schemas import AnalysisPlan, Annotation, Decision


def normalize_annotations(raw: dict[str, Any], clusters: list[dict[str, Any]],
                          allowed_labels: list[str] | None) -> tuple[list[Annotation], list[str]]:
    """Enforce one label per cluster and any hard allowed-category restriction."""
    expected = {str(c["cluster_id"]) for c in clusters}
    provided: dict[str, dict] = {}
    issues: list[str] = []
    for obj in raw.get("annotations", []):
        if not isinstance(obj, dict):
            continue
        cid = str(obj.get("cluster_id", ""))
        if cid in provided:
            issues.append(f"Repeated annotation for cluster {cid}")
        if cid in expected:
            provided[cid] = obj
        else:
            issues.append(f"Unexpected cluster {cid} returned by Annotator")
    valid = {label.casefold(): label for label in (allowed_labels or [])}
    output: list[Annotation] = []
    for cid in sorted(expected):
        obj = provided.get(cid)
        if obj is None:
            issues.append(f"Missing annotation for cluster {cid}")
            obj = {}
        label = str(obj.get("label") or "Unassigned").strip()
        if label.casefold() in {"unknown", "uncertain", "unassigned", "other"}:
            label = "Unassigned"
        if allowed_labels and label != "Unassigned":
            if label.casefold() not in valid:
                issues.append(f"Cluster {cid}: prohibited label {label!r}; set Unassigned")
                label = "Unassigned"
            else:
                label = valid[label.casefold()]
        confidence = str(obj.get("confidence") or "low").casefold()
        if confidence not in {"low", "medium", "high"}:
            confidence = "low"

        def words(name: str) -> list[str]:
            value = obj.get(name) or []
            return [str(v).strip() for v in value if str(v).strip()] if isinstance(value, list) else []

        output.append(Annotation(
            cluster_id=cid, label=label,
            subtype=str(obj["subtype"]) if obj.get("subtype") and not allowed_labels else None,
            state=str(obj["state"]) if obj.get("state") else None,
            supporting_genes=words("supporting_genes"),
            contradicting_genes=words("contradicting_genes"),
            alternatives=words("alternatives"),
            rationale=str(obj.get("rationale") or "No rationale provided"),
            confidence=confidence,
            lineage=str(obj["lineage"]) if obj.get("lineage") else None,
        ))
    return output, issues


def check_gene_evidence(annotations: list[Annotation], receiver: Any,
                        cluster_key: str) -> list[str]:
    """Check marker claims against MEASURED data, not LLM assertions.

    A marker not appearing among the top DEGs is not inherently wrong, but it
    must exist in the count matrix. This method does not claim statistical
    significance or calibrated probability.
    """
    import numpy as np
    from scipy import sparse

    adata = receiver.adata
    genes = set(map(str, adata.var_names))
    cluster_names = adata.obs[cluster_key].astype(str).to_numpy()
    gene_index = {str(g): i for i, g in enumerate(adata.var_names)}
    counts = adata.layers["lanthia_counts"]
    issues = []
    for annotation in annotations:
        if annotation.label == "Unassigned":
            continue
        if not annotation.supporting_genes:
            issues.append(f"Cluster {annotation.cluster_id}: assigned label has no supporting genes")
        mask = cluster_names == annotation.cluster_id
        for marker in annotation.supporting_genes:
            if marker not in genes:
                issues.append(f"Cluster {annotation.cluster_id}: {marker} was not measured")
                continue
            col = counts[:, gene_index[marker]]
            if sparse.issparse(col):
                col = col.toarray().ravel()
            else:
                col = np.asarray(col).ravel()
            in_fraction = float(np.mean(col[mask] > 0))
            out_fraction = float(np.mean(col[~mask] > 0)) if (~mask).any() else 0.0
            if in_fraction < 0.05:
                issues.append(f"Cluster {annotation.cluster_id}: supporting gene {marker} "
                              f"detected in only {in_fraction:.1%} of its cells")
            elif in_fraction + 0.05 < out_fraction:
                issues.append(f"Cluster {annotation.cluster_id}: supporting gene {marker} "
                              f"less prevalent inside ({in_fraction:.1%}) than outside "
                              f"({out_fraction:.1%})")
    return issues


def compact_clusters(clusters: list[dict[str, Any]], n_markers: int) -> list[dict[str, Any]]:
    """Trim transmitted DEGs without mutating complete Receiver evidence."""
    return [{**c, "markers": c.get("markers", [])[:n_markers]} for c in clusters]


def compact_annotation(ann: Annotation) -> dict[str, Any]:
    """Preserve the decision evidence without repeating long model prose."""
    return {"cluster_id": ann.cluster_id, "label": ann.label,
            "supporting_genes": ann.supporting_genes[:8],
            "confidence": ann.confidence}


def informative_markers(cluster, n_markers):
    """Filter measured positive DE evidence, never use a cell-type gene dictionary.

    Missing statistics are retained for compatibility with external evidence
    providers; explicitly nonfinite or nonsignificant statistics are rejected.
    """
    import math
    selected = []
    seen = set()
    for row in cluster.get("markers", []):
        gene = row.get("gene")
        if not gene or gene in seen:
            continue
        try:
            valid = all(math.isfinite(float(row[k])) and test(float(row[k]))
                        for k, test in (("p_adj", lambda x: 0 <= x <= .05),
                                        ("log2fc", lambda x: x >= .5),
                                        ("pct_in", lambda x: x >= .05)) if k in row)
            if "pct_in" in row and "pct_out" in row:
                valid = valid and float(row["pct_in"]) - float(row["pct_out"]) >= .05 - 1e-9
        except (ValueError, TypeError):
            valid = False
        if valid:
            selected.append(deepcopy(row))
            seen.add(gene)
        if len(selected) >= n_markers:
            break
    return selected


def isolated_payload(cluster, plan, n_markers):
    # A single cluster, no IDs, labels or feedback from other clusters.
    markers = informative_markers(cluster, n_markers)
    compact = {"cluster_id": "target", "n_cells": cluster.get("n_cells"),
               "markers": markers}
    return {"species": plan.species, "tissue": plan.tissue, "disease": plan.disease,
            "allowed_labels": plan.allowed_labels, "additional_notes": plan.additional_notes,
            "clusters": [compact]}


def bind_single_response(raw, cluster, plan, n_markers):
    """Host owns the identity. Never route results using model-generated IDs."""
    cid = str(cluster["cluster_id"])
    rows = raw.get("annotations", [])
    issues = []
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        rows = []
        issues.append(f"Cluster {cid}: expected exactly one annotation")
    else:
        rows = [{**rows[0], "cluster_id": cid}]
    annotations, more = normalize_annotations({"annotations": rows}, [cluster], plan.allowed_labels)
    ann = annotations[0]
    observed = {m["gene"] for m in informative_markers(cluster, n_markers)}
    absent = set(ann.supporting_genes) - observed
    if absent:
        issues.append(f"Cluster {cid}: non-prompt supporting genes removed: {sorted(absent)}")
    ann.supporting_genes = list(dict.fromkeys(g for g in ann.supporting_genes if g in observed))
    if ann.label != "Unassigned" and not ann.supporting_genes:
        issues.append(f"Cluster {cid}: no observed supporting genes; abstained")
        ann.label = "Unassigned"
        ann.confidence = "low"
    return annotations, issues + more


class AnnotatorAgent:
    def __init__(self, backend: Any, cluster_batch_size: int = 1,
                 n_prompt_markers: int = 20):
        self.backend = backend
        self.cluster_batch_size = 1
        self.n_prompt_markers = n_prompt_markers
        self.raw_responses = []
        self.audit = []

    def annotate(self, clusters, plan, feedback=None):
        results, issues = [], []
        self.raw_responses, self.audit = [], []
        for cluster in clusters:
            payload = isolated_payload(cluster, plan, self.n_prompt_markers)
            raw = self.backend.respond("annotator", ANNOTATOR, payload)
            self.raw_responses.append(deepcopy(raw))
            self.audit.append({"cluster_id": str(cluster["cluster_id"]),
                               "payload": deepcopy(payload), "response": deepcopy(raw)})
            parsed, problems = bind_single_response(raw, cluster, plan, self.n_prompt_markers)
            results.extend(parsed)
            issues.extend(problems)
        return results, issues


class EvaluatorAgent:
    def __init__(self, backend: Any, n_prompt_markers: int = 20):
        self.backend = backend
        self.n_prompt_markers = n_prompt_markers
        self.raw_response: dict[str, Any] = {}
        self.blind_annotations: list[Annotation] = []
        self.raw_blind_response: dict[str, Any] = {}
        self.adjudication: list[dict[str, Any]] = []

    def review_independently(self, clusters, plan):
        self.blind_annotations, self.blind_audit = [], []
        issues = []
        for cluster in clusters:
            payload = isolated_payload(cluster, plan, self.n_prompt_markers)
            raw = self.backend.respond("evaluator_blind", EVALUATOR_BLIND, payload)
            self.blind_audit.append({"cluster_id": str(cluster["cluster_id"]),
                                     "payload": deepcopy(payload), "response": deepcopy(raw)})
            parsed, problems = bind_single_response(raw, cluster, plan, self.n_prompt_markers)
            self.blind_annotations.extend(parsed)
            issues.extend(problems)
        self.raw_blind_response = {"batches": [x["response"] for x in self.blind_audit],
                                   "audit": self.blind_audit}
        self.review_plan = plan
        return issues

    def adjudicate(self, receiver, annotations, cluster_key, locked_ids=None):
        """Biological comparison is separate from measured-gene validation.

        Enrichment alone never proves a label. A third isolated model call
        compares competing biological interpretations; disagreement remains
        visible. Same-model review is not independent external validation.
        """
        from .prompts import ADJUDICATOR
        blind = {a.cluster_id: a for a in self.blind_annotations}
        evidence = {str(c["cluster_id"]): c for c in receiver.clusters}
        updated = list(annotations)
        self.adjudication = []
        for i, old in enumerate(annotations):
            other = blind.get(old.cluster_id)
            if old.cluster_id in (locked_ids or set()) or other is None:
                continue
            if other.label == old.label:
                continue
            cluster = evidence[old.cluster_id]
            payload = isolated_payload(cluster, self.review_plan, self.n_prompt_markers)
            payload["prior_hypotheses"] = sorted({old.label, other.label})
            raw = self.backend.respond("adjudicator", ADJUDICATOR, payload)
            parsed, problems = bind_single_response(raw, cluster, self.review_plan, self.n_prompt_markers)
            candidate = parsed[0]
            stats = check_gene_evidence([candidate], receiver, cluster_key)
            old_stats = check_gene_evidence([old], receiver, cluster_key)
            accepted = (candidate.label != old.label and candidate.label != "Unassigned"
                        and not problems and not stats and candidate.confidence in {"medium", "high"})
            # Do not turn a defensible label into an abstention just because
            # the reviewer abstained. Retain disagreement for manual review.
            self.adjudication.append({"cluster_id": old.cluster_id,
                "annotator_label": old.label, "blind_label": other.label,
                "adjudicator_label": candidate.label, "accepted": bool(accepted),
                "statistical_issues_original": old_stats, "statistical_issues_candidate": stats,
                "response_issues": problems, "payload": payload, "raw_response": raw,
                "reason": ("open-vocabulary biological comparison plus measured support" if accepted
                           else "unresolved disagreement; original retained")})
            if accepted:
                updated[i] = candidate
        return updated

    def evaluate(self, receiver: Any, annotations: list[Annotation], plan: AnalysisPlan,
                 issues: list[str], round_index: int, max_rounds: int,
                 previous_decisions: list[dict[str, Any]],
                 calibration_summary: dict[str, Any] | None = None) -> Decision:
        blind_issues = self.review_independently(receiver.clusters, plan)
        blinded = {a.cluster_id: a.label for a in self.blind_annotations}
        disagreements = [
            {"cluster_id": a.cluster_id, "annotator": a.label,
             "independent_review": blinded.get(a.cluster_id, "Unassigned")}
            for a in annotations if blinded.get(a.cluster_id) not in {a.label, "Unassigned"}
        ]
        raw = self.backend.respond("evaluator", EVALUATOR, {
            "round_index": round_index, "max_rounds": max_rounds,
            "plan": {"species": plan.species, "tissue": plan.tissue,
                     "disease": plan.disease, "batch_mode": plan.batch_mode,
                     "batch_key_present": bool(plan.batch_key),
                     "allowed_labels": plan.allowed_labels},
            "receiver_qc": receiver.qc,
            "clusters": compact_clusters(receiver.clusters, min(6, self.n_prompt_markers)),
            "annotations": [compact_annotation(x) for x in annotations],
            "blind_review": [compact_annotation(x) for x in self.blind_annotations],
            "blind_disagreements": disagreements,
            "blind_review_structure_issues": blind_issues,
            "deterministic_validation_issues": issues[:12],
            "cellwise_calibration": {
                "n_reassigned": (calibration_summary or {}).get("n_reassigned", 0),
                "n_abstained": (calibration_summary or {}).get("n_abstained", 0),
            },
            "previous_decisions": [{"action": d.get("action"),
                                    "target_clusters": d.get("target_clusters", [])}
                                   for d in previous_decisions[-2:]],
        })
        self.raw_response = deepcopy(raw)
        action = str(raw.get("action", "finish"))
        if action not in {"finish", "reannotate", "recluster", "integrate_batch"}:
            issues.append(f"Evaluator proposed unsupported action {action!r}")
            action = "reannotate"
        resolution = raw.get("suggested_resolution")
        if action == "recluster":
            try:
                resolution = float(resolution)
                if not 0.1 <= resolution <= 2.0:
                    raise ValueError("outside range")
                if abs(resolution - receiver.resolution) < 0.01:
                    raise ValueError("same resolution")
            except (TypeError, ValueError):
                action = "reannotate"
                resolution = None
                issues.append("Evaluator requested invalid/unchanged clustering resolution")
            if action == "recluster":
                targets = {str(x) for x in (raw.get("target_clusters") or [])}
                supported = [c for c in receiver.clusters
                             if str(c.get("cluster_id")) in targets
                             and c.get("heterogeneity_evidence", {}).get("supported") is True]
                if not supported:
                    action = "reannotate"
                    resolution = None
                    issues.append("Reclustering blocked: no receiver-verified within-cluster heterogeneity for target clusters")
        else:
            resolution = None
        if action == "integrate_batch" and (
            plan.batch_mode != "harmony" or receiver.batch_corrected or not plan.batch_key
        ):
            issues.append("Batch integration not explicitly authorized or already performed")
            action = "reannotate"
        # Genuine statistical contradictions are not silenced by an LLM verdict.
        if issues and action == "finish" and round_index < max_rounds - 1:
            action = "reannotate"
        return Decision(
            action=action, reason=str(raw.get("reason") or "No rationale supplied"),
            target_clusters=[str(x) for x in (raw.get("target_clusters") or [])],
            suggested_resolution=resolution,
            issues=list(issues) + [str(x) for x in raw.get("issues", [])],
        )

