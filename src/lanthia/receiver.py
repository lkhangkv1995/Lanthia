"""Deterministic Scanpy analysis tools controlled by the Receiver agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from .schemas import AnalysisConfig, AnalysisPlan, finalize_plan, parse_note
from .prompts import RECEIVER


def _number(value: Any) -> float | None:
    try:
        x = float(value)
        return float(f"{x:.6g}") if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def spatial_coherence(adata: Any, cluster_key: str, batch_key: str | None = None,
                      k: int = 6) -> dict[str, float]:
    """Within-sample fraction of spatial neighbors from the same cluster.

    This is a *descriptive* spatial metric, not cell-identity ground truth.
    Restricting neighbors within batch avoids joining distant slides that reuse
    identical coordinate systems. For Visium spots, clusters are spot states,
    not necessarily pure cell types.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    if "spatial" not in adata.obsm:
        return {}
    xy = np.asarray(adata.obsm["spatial"])
    if xy.ndim != 2 or xy.shape[1] < 2:
        return {}
    xy = xy[:, :2]
    labels = adata.obs[cluster_key].astype(str).to_numpy()
    batches = (adata.obs[batch_key].astype(str).to_numpy()
               if batch_key else np.repeat("all", adata.n_obs))
    matched = {name: [] for name in np.unique(labels)}
    for batch in np.unique(batches):
        indices = np.flatnonzero((batches == batch) & np.isfinite(xy).all(axis=1))
        if indices.size < 3:
            continue
        neighbors = min(k + 1, indices.size)
        _, local_neighbors = cKDTree(xy[indices]).query(xy[indices], k=neighbors)
        local_neighbors = np.atleast_2d(local_neighbors)
        for row_i, idx in enumerate(indices):
            neighbor_indices = indices[np.asarray(local_neighbors[row_i]).ravel()]
            neighbor_indices = neighbor_indices[neighbor_indices != idx]
            if neighbor_indices.size:
                matched[labels[idx]].append(float(np.mean(labels[neighbor_indices] == labels[idx])))
    return {cluster: round(float(np.mean(fracs)), 4)
            for cluster, fracs in matched.items() if fracs}


@dataclass
class ReceiverResult:
    adata: Any
    clusters: list[dict[str, Any]]
    qc: dict[str, Any]
    markers: Any
    resolution: float
    batch_corrected: bool


class ReceiverAgent:
    def __init__(self, backend: Any, config: AnalysisConfig):
        self.backend = backend
        self.config = config

    def split_local(self, previous: ReceiverResult, cluster_id: str) -> ReceiverResult:
        """Split one receiver-verified mixed cluster; recompute ALL cluster DEGs.

        The split is unsupervised, uses only normalized measured expression,
        and never reads simulator truth or the candidate annotation labels.
        """
        import numpy as np
        import scanpy as sc
        from scipy import sparse
        from sklearn.cluster import KMeans

        cfg = self.config
        parent = next((c for c in previous.clusters
                       if str(c["cluster_id"]) == str(cluster_id)), None)
        if not parent or parent.get("heterogeneity_evidence", {}).get("supported") is not True:
            raise ValueError("Local split needs receiver-verified heterogeneous cluster")
        adata = previous.adata.copy()
        labels = adata.obs[cfg.cluster_key].astype(str).to_numpy().astype(object)
        members = np.flatnonzero(labels == str(cluster_id))
        genes = list(dict.fromkeys(m["gene"] for m in parent["markers"]
                                    if m["gene"] in adata.var_names))[:24]
        x = adata[:, genes].X
        x = x.toarray() if sparse.issparse(x) else np.asarray(x)
        local = np.asarray(x[members], dtype=float)
        std = local.std(axis=0)
        useful = std > 1e-5
        if useful.sum() < 4:
            raise ValueError("No usable expression programs to split")
        features = np.clip((local[:, useful] - local[:, useful].mean(axis=0))
                           / std[useful], -4, 4)
        groups = KMeans(n_clusters=2, n_init=5, random_state=cfg.seed).fit_predict(features)
        if min(np.bincount(groups)) < max(10, int(0.15 * len(groups))):
            raise ValueError("Local split produced a tiny group")
        children = [f"{cluster_id}_a", f"{cluster_id}_b"]
        labels[members] = np.asarray(children, dtype=str)[groups]
        adata.obs[cfg.cluster_key] = labels
        sc.tl.rank_genes_groups(adata, groupby=cfg.cluster_key, method="wilcoxon",
                               use_raw=True, pts=True, n_genes=adata.n_vars)
        marker_df = sc.get.rank_genes_groups_df(adata, group=None)
        sizes = adata.obs[cfg.cluster_key].astype(str).value_counts()
        clusters = []
        for cid in sorted(map(str, sizes.index)):
            table = marker_df[marker_df["group"].astype(str) == cid].copy()
            table["logfoldchanges"] = table["logfoldchanges"].fillna(0)
            table = table[table["logfoldchanges"] > 0].sort_values(
                ["pvals_adj", "logfoldchanges"], ascending=[True, False]
            ).head(cfg.n_top_markers)
            selected = [{"gene": str(row["names"]),
                         "log2fc": _number(row.get("logfoldchanges")),
                         "p_adj": _number(row.get("pvals_adj")),
                         "pct_in": _number(row.get("pct_nz_group")),
                         "pct_out": _number(row.get("pct_nz_reference"))}
                        for row in table.to_dict(orient="records")]
            clusters.append({"cluster_id": cid, "n_cells": int(sizes[cid]),
                             "markers": selected,
                             "parent_cluster": str(cluster_id) if cid in children else None})
        from .heterogeneity import assess_heterogeneity
        assess_heterogeneity(adata, cfg.cluster_key, clusters, seed=cfg.seed)
        qc = dict(previous.qc)
        qc["n_clusters"] = len(clusters)
        qc["local_split_parent"] = str(cluster_id)
        qc["local_split_children"] = children
        return ReceiverResult(adata=adata, clusters=clusters, qc=qc,
                              markers=marker_df, resolution=previous.resolution,
                              batch_corrected=previous.batch_corrected)

    def interpret(self, adata: Any, note: str) -> AnalysisPlan:
        columns = list(map(str, adata.obs.columns))
        # Validate the final plan after config overrides, not before: an explicit
        # valid config.batch_key may intentionally replace a prose-only guess.
        plan = parse_note(note)
        if not self.backend.demo_mode:
            proposed = self.backend.respond("receiver", RECEIVER, {
                "note": note,
                "obs_columns": columns,
                "offline_interpretation": plan.to_dict(),
            })
            for field in ("species", "tissue", "disease"):
                value = proposed.get(field)
                if isinstance(value, str) and value.strip():
                    setattr(plan, field, value.strip())
            # Explicit field:value notes and config parameters are authoritative;
            # allow the LLM to fill in only fields left empty by simple parsing.
            for field in ("batch_key", "allowed_labels"):
                value = proposed.get(field)
                if getattr(plan, field) is None and value:
                    if field == "batch_key" and isinstance(value, str):
                        plan.batch_key = value
                    elif field == "allowed_labels" and isinstance(value, list):
                        plan.allowed_labels = [str(x) for x in value if str(x).strip()]
            mode = proposed.get("batch_mode")
            if plan.batch_mode == "none" and plan.batch_key and mode in ("review", "harmony"):
                plan.batch_mode = mode
            elif plan.batch_mode == "none" and plan.batch_key:
                plan.batch_mode = "review"
        return finalize_plan(plan, self.config, columns)

    def process(self, source: Any, plan: AnalysisPlan, resolution: float | None = None,
                enable_harmony: bool = False) -> ReceiverResult:
        """Recompute from ORIGINAL counts; no batch-corrected expression enters DEG tests."""
        try:
            import scanpy as sc
            import numpy as np
            from scipy import sparse
        except ImportError as exc:
            raise ImportError("Install LANTHIA to run Receiver analysis: pip install -e .") from exc

        cfg = self.config
        adata = source.copy()
        if adata.n_obs < 20 or adata.n_vars < 5:
            raise ValueError("Receiver needs at least 20 cells and five measured genes")
        if not adata.obs_names.is_unique:
            adata.obs_names_make_unique()
        if not adata.var_names.is_unique:
            raise ValueError("Gene names in adata.var_names must be unique")

        counts_layer = cfg.counts_layer or ("counts" if "counts" in adata.layers else None)
        if counts_layer:
            if counts_layer not in adata.layers:
                raise ValueError(f"Requested counts layer {counts_layer!r} not found")
            adata.X = adata.layers[counts_layer].copy()
        test_values = adata.X.data if sparse.issparse(adata.X) else np.asarray(adata.X).ravel()
        sampled = test_values[: min(len(test_values), 10000)]
        if not np.isfinite(sampled).all() or np.any(sampled < 0) or (
            sampled.size and np.max(np.abs(sampled - np.round(sampled))) > 1e-3
        ):
            raise ValueError("Expected unnormalized nonnegative integer counts in X or the "
                             "specified counts_layer; refusing to normalize ambiguous input")

        start_cells, start_genes = adata.shape
        adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None)
        if cfg.min_genes:
            sc.pp.filter_cells(adata, min_genes=cfg.min_genes)
        adata = adata[adata.obs["pct_counts_mt"] <= cfg.max_pct_mito].copy()
        sc.pp.filter_genes(adata, min_cells=cfg.min_cells)
        if adata.n_obs < 20 or adata.n_vars < 5:
            raise ValueError("Too few cells/genes after QC. Relax min_genes or min_cells")

        # Keep raw filtered counts for auditing. Differential expression is on
        # unintegrated library-normalized log counts, even after Harmony.
        adata.layers["lanthia_counts"] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata.raw = adata.copy()

        n_hvg = min(cfg.n_hvg, adata.n_vars)
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat")
        n_selected_hvg = int(adata.var["highly_variable"].sum())
        n_pca = min(50, adata.n_obs - 2, adata.n_vars - 2, n_selected_hvg - 1)
        if n_pca < 2:
            raise ValueError("Too few cells/genes for PCA")
        sc.tl.pca(adata, n_comps=n_pca, mask_var="highly_variable", svd_solver="arpack")

        corrected = enable_harmony or plan.batch_mode == "harmony"
        if corrected:
            if not plan.batch_key:
                raise ValueError("Harmony integration requires a valid batch_key")
            if adata.obs[plan.batch_key].isna().any():
                raise ValueError(f"Batch column {plan.batch_key!r} contains missing values")
            if adata.obs[plan.batch_key].nunique() < 2:
                raise ValueError("Harmony needs at least two observed batch categories")
            try:
                sc.external.pp.harmony_integrate(
                    adata, key=plan.batch_key, basis="X_pca", adjusted_basis="X_pca_harmony",
                    random_state=cfg.seed,
                )
            except ImportError as exc:
                raise ImportError("Install pip install -e '.[batch]' for Harmony") from exc
        sc.pp.neighbors(
            adata,
            n_neighbors=min(cfg.n_neighbors, adata.n_obs - 1),
            n_pcs=min(30, n_pca),
            use_rep="X_pca_harmony" if corrected else "X_pca",
            random_state=cfg.seed,
        )
        sc.tl.leiden(adata, resolution=resolution or cfg.resolution,
                     key_added=cfg.cluster_key, random_state=cfg.seed)
        adata.obs["lanthia_initial_cluster"] = adata.obs[cfg.cluster_key].astype(str)
        sc.tl.umap(adata, random_state=cfg.seed)
        n_clusters = int(adata.obs[cfg.cluster_key].nunique())
        if n_clusters < 2:
            raise ValueError("Only one cluster formed. Increase resolution")

        sc.tl.rank_genes_groups(
            adata, groupby=cfg.cluster_key, method="wilcoxon", use_raw=True,
            pts=True, n_genes=adata.n_vars,
        )
        markers = sc.get.rank_genes_groups_df(adata, group=None)
        clusters: list[dict[str, Any]] = []
        sizes = adata.obs[cfg.cluster_key].astype(str).value_counts()
        batch_table = None
        batch_alias: dict[str, str] = {}
        if plan.batch_key:
            # Anonymize batch value names in the cloud prompt. Local adata retains
            # the original values; no individual raw observation IDs are sent.
            batch_values = sorted(adata.obs[plan.batch_key].astype(str).unique())
            batch_alias = {v: f"batch_{i+1}" for i, v in enumerate(batch_values)}
            batch_table = adata.obs[[cfg.cluster_key, plan.batch_key]].copy()
            batch_table[cfg.cluster_key] = batch_table[cfg.cluster_key].astype(str)
            batch_table[plan.batch_key] = batch_table[plan.batch_key].astype(str)
        spatial_scores = spatial_coherence(adata, cfg.cluster_key, plan.batch_key)

        for group in sorted(map(str, sizes.index)):
            table = markers[markers["group"].astype(str) == group].copy()
            table["logfoldchanges"] = table["logfoldchanges"].fillna(0)
            table = table[table["logfoldchanges"] > 0].sort_values(
                ["pvals_adj", "logfoldchanges"], ascending=[True, False]
            ).head(cfg.n_top_markers)
            selected = []
            for row in table.to_dict(orient="records"):
                selected.append({
                    "gene": str(row["names"]),
                    "log2fc": _number(row.get("logfoldchanges")),
                    "p_adj": _number(row.get("pvals_adj")),
                    "pct_in": _number(row.get("pct_nz_group")),
                    "pct_out": _number(row.get("pct_nz_reference")),
                })
            item: dict[str, Any] = {
                "cluster_id": group, "n_cells": int(sizes[group]), "markers": selected,
            }
            if group in spatial_scores:
                item["spatial_neighbor_same_cluster_fraction"] = spatial_scores[group]
            if batch_table is not None:
                rows = batch_table.loc[batch_table[cfg.cluster_key] == group, plan.batch_key]
                item["batch_composition"] = {
                    batch_alias[name]: round(float(frac), 4)
                    for name, frac in rows.value_counts(normalize=True).items()
                }
            clusters.append(item)

        from .heterogeneity import assess_heterogeneity
        assess_heterogeneity(adata, cfg.cluster_key, clusters, seed=cfg.seed)

        qc = {
            "input_cells": int(start_cells), "input_genes": int(start_genes),
            "retained_cells": int(adata.n_obs), "retained_genes": int(adata.n_vars),
            "n_clusters": n_clusters, "resolution": float(resolution or cfg.resolution),
            "batch_key_present": bool(plan.batch_key), "harmony_integrated": corrected,
            "de_source": "unintegrated log-normalized counts",
            "spatial_coordinates_present": "spatial" in adata.obsm,
        }
        return ReceiverResult(adata=adata, clusters=clusters, qc=qc,
                              markers=markers, resolution=float(resolution or cfg.resolution),
                              batch_corrected=corrected)

