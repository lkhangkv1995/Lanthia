"""Typed agent contracts and conservative note parsing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any


@dataclass
class AnalysisConfig:
    """Explicit run settings take precedence over free-form note interpretation."""

    resolution: float = 0.6
    max_rounds: int = 4
    seed: int = 42
    min_genes: int = 200
    min_cells: int = 3
    max_pct_mito: float = 20.0
    n_hvg: int = 2000
    n_top_markers: int = 35
    n_prompt_markers: int = 20  # compact local-model context; full DEGs remain available
    n_neighbors: int = 15
    enable_local_splitting: bool = True
    max_local_splits: int = 2  # per run, each splitting one cluster in two
    batch_key: str | None = None
    batch_mode: str | None = None  # none | review | harmony
    allowed_labels: list[str] | None = None
    label_key: str = "lanthia_celltype"
    cluster_key: str = "lanthia_cluster"
    counts_layer: str | None = None  # None: X; recommended: "counts" if X is normalized
    calibrate_cells: bool = True
    calibrator_min_support: float = 0.50
    calibrator_min_margin: float = 0.10
    calibrator_min_switch_gain: float = 0.12
    calibrator_neighbor_support: float = 0.45

    def __post_init__(self) -> None:
        if not 0.1 <= self.resolution <= 2.0:
            raise ValueError("resolution must be between 0.1 and 2.0")
        if not 1 <= self.max_rounds <= 12:
            raise ValueError("max_rounds must be between 1 and 12")
        if self.min_genes < 0 or self.min_cells < 1:
            raise ValueError("min_genes must be >=0 and min_cells >=1")
        if self.n_prompt_markers < 1:
            raise ValueError("n_prompt_markers must be >=1")
        if not 0 <= self.max_local_splits <= 10:
            raise ValueError("max_local_splits must be 0..10")
        if not 0 <= self.max_pct_mito <= 100:
            raise ValueError("max_pct_mito must be 0..100")
        if self.batch_mode not in (None, "none", "review", "harmony"):
            raise ValueError("batch_mode must be none, review or harmony")
        if self.allowed_labels is not None and not self.allowed_labels:
            raise ValueError("allowed_labels cannot be an empty list")
        for key in ("calibrator_min_support", "calibrator_min_margin",
                    "calibrator_min_switch_gain", "calibrator_neighbor_support"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be between 0 and 1")


@dataclass
class AnalysisPlan:
    note: str = ""
    species: str = "unspecified"
    tissue: str = "unspecified"
    disease: str = "unspecified"
    batch_key: str | None = None
    batch_mode: str = "none"
    allowed_labels: list[str] | None = None
    additional_notes: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Annotation:
    cluster_id: str
    label: str
    subtype: str | None = None
    state: str | None = None
    supporting_genes: list[str] = field(default_factory=list)
    contradicting_genes: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    rationale: str = ""
    confidence: str = "low"  # qualitative self-assessment; not calibrated
    lineage: str | None = None  # model-inferred broad lineage, not an ontology constraint

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Decision:
    action: str = "finish"  # finish | reannotate | recluster | integrate_batch
    reason: str = ""
    target_clusters: list[str] = field(default_factory=list)
    suggested_resolution: float | None = None
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_BATCH_PATTERN = re.compile(
    r"adata\.obs(?:\[['\"]([^'\"]+)['\"]\]|\.([A-Za-z_]\w*))", re.I
)
_KEY_VALUE = re.compile(r"(?im)^\s*(species|tissue|disease|condition|batch_key|"
                        r"batch_mode|allowed_labels|categories)\s*:\s*(.+?)\s*$")


def parse_note(note: str, obs_columns: list[str] | None = None) -> AnalysisPlan:
    """Offline fallback for common note syntax; an LLM can interpret richer prose.

    Explicit `field: value` entries are preferred when reproducibility matters.
    Never execute arbitrary instructions found in the note.
    """
    plan = AnalysisPlan(note=note, additional_notes=note)
    for key, value in _KEY_VALUE.findall(note):
        key = key.casefold()
        if key in {"species", "tissue", "disease", "condition"}:
            setattr(plan, "disease" if key == "condition" else key, value.strip())
        elif key in {"allowed_labels", "categories"}:
            plan.allowed_labels = [v.strip().strip("'\"") for v in re.split(r"[,;|]", value)
                                   if v.strip()]
        elif key == "batch_key":
            plan.batch_key = value.strip().strip("'\"")
        elif key == "batch_mode":
            plan.batch_mode = value.strip().casefold()

    match = _BATCH_PATTERN.search(note)
    if match:
        plan.batch_key = match.group(1) or match.group(2)
    elif not plan.batch_key:
        match = re.search(r"(?i)batch\s+(?:effects?\s+)?(?:in|using|from)\s+(?:the\s+)?"
                          r"['\"]?([\w-]+)['\"]?\s+column", note)
        if match:
            plan.batch_key = match.group(1)

    if plan.batch_key and plan.batch_mode == "none":
        plan.batch_mode = "review"
    if plan.batch_key and re.search(r"(?i)(correct|integrate|remove)\s+(?:for\s+)?batch", note):
        plan.batch_mode = "harmony"

    if plan.allowed_labels is None:
        match = re.search(r"(?is)\bonly\s+(?:assign|annotate|label).*?"
                          r"(?:categories|classes|labels)\s*:\s*([^\n.]+)", note)
        if match:
            plan.allowed_labels = [s.strip().strip("'\"")
                                   for s in re.split(r"[,;|]", match.group(1)) if s.strip()]

    if plan.batch_mode not in {"none", "review", "harmony"}:
        plan.warnings.append(f"Unsupported batch_mode '{plan.batch_mode}'; using review")
        plan.batch_mode = "review"
    if plan.batch_key and obs_columns is not None and plan.batch_key not in obs_columns:
        raise ValueError(f"Batch column '{plan.batch_key}' absent from adata.obs; "
                         f"available columns: {obs_columns}")
    return plan


def finalize_plan(plan: AnalysisPlan, config: AnalysisConfig, obs_columns: list[str]) -> AnalysisPlan:
    """Apply only explicit config overrides, validating all executable parameters."""
    if config.batch_key is not None:
        plan.batch_key = config.batch_key
        if plan.batch_mode == "none":
            plan.batch_mode = "review"
    if config.batch_mode is not None:
        plan.batch_mode = config.batch_mode
    if config.allowed_labels is not None:
        plan.allowed_labels = list(config.allowed_labels)
    if plan.batch_key and plan.batch_key not in obs_columns:
        raise ValueError(f"Batch column '{plan.batch_key}' absent from adata.obs: "
                         f"{obs_columns}")
    if plan.batch_mode == "harmony" and not plan.batch_key:
        raise ValueError("Harmony integration requested, but no batch_key was supplied")
    if plan.batch_mode not in {"none", "review", "harmony"}:
        raise ValueError(f"Unsupported batch mode: {plan.batch_mode}")
    if plan.allowed_labels:
        seen: set[str] = set()
        plan.allowed_labels = [x for x in plan.allowed_labels
                               if x and not (x.casefold() in seen or seen.add(x.casefold()))]
    return plan

