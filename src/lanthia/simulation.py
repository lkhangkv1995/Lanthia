"""Reproducible synthetic expression datasets for benchmarking LANTHIA.

Biological gene programs exist only in this simulator. The annotation agents
never receive program definitions or per-cell ground-truth labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# Marker programs define the synthetic GENERATIVE MODEL, not LANTHIA's annotator.
# They are deliberately imperfect, and do not constitute biological validation.
CELL_PROGRAMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("T cell", ("CD3D", "CD3E", "TRAC", "LCK")),
    ("B cell", ("MS4A1", "CD79A", "CD79B", "CD74")),
    ("NK cell", ("NKG7", "GNLY", "PRF1", "KLRD1")),
    ("Monocyte", ("LST1", "S100A8", "S100A9", "FCN1")),
    ("Macrophage", ("C1QA", "C1QB", "APOE", "CD68")),
    ("Dendritic cell", ("FCER1A", "CLEC10A", "CD1C", "HLA-DRA")),
    ("Plasma cell", ("MZB1", "JCHAIN", "XBP1", "SDC1")),
    ("Neutrophil", ("FCGR3B", "CXCR2", "CSF3R", "S100A12")),
    ("CAF", ("COL1A1", "COL1A2", "DCN", "LUM")),
    ("Endothelial cell", ("PECAM1", "VWF", "KDR", "EMCN")),
    ("Pericyte", ("RGS5", "CSPG4", "PDGFRB", "MCAM")),
    ("Smooth muscle cell", ("ACTA2", "TAGLN", "MYH11", "CNN1")),
    ("Epithelial cell", ("EPCAM", "KRT8", "KRT18", "KRT19")),
    ("Cycling epithelial cell", ("MKI67", "TOP2A", "UBE2C", "PCNA")),
    ("Mast cell", ("TPSAB1", "CPA3", "KIT", "HDC")),
    ("Fibroblast", ("DPT", "PI16", "COL3A1", "PDGFRA")),
    ("Lymphatic endothelial cell", ("PROX1", "LYVE1", "FLT4", "PDPN")),
    ("Schwann cell", ("S100B", "SOX10", "MPZ", "PLP1")),
    ("Adipocyte", ("ADIPOQ", "PLIN1", "FABP4", "LPL")),
    ("Erythroid cell", ("HBB", "HBA1", "ALAS2", "GYPA")),
)

# Extra plausible lineage markers belong ONLY to the synthetic generator.
# None of these assignments are passed to the LLM or benchmark scorer.
EXPANDED_PROGRAMS: dict[str, tuple[str, ...]] = {
    "T cell": ("CD3G", "CD2", "CD5", "CD7", "IL7R", "CD247"),
    "B cell": ("CD19", "CD22", "CD37", "BANK1", "PAX5", "BLK"),
    "NK cell": ("KLRF1", "NCR1", "GZMB", "GZMA", "FCGR3A", "CTSW"),
    "Monocyte": ("CTSS", "VCAN", "CD14", "CCR2", "S100A10", "LYZ"),
    "Macrophage": ("C1QC", "MARCO", "MSR1", "MRC1", "CD163", "TYROBP"),
    "Dendritic cell": ("CD1E", "CD83", "CCR7", "LAMP3", "HLA-DPB1", "IRF8"),
    "Plasma cell": ("IGHG1", "IGKC", "DERL3", "TNFRSF17", "PRDM1", "FKBP11"),
    "Neutrophil": ("MPO", "ELANE", "AZU1", "CEACAM8", "S100A8", "S100A9"),
    "CAF": ("FAP", "POSTN", "COL5A1", "COL6A1", "THY1", "PDPN"),
    "Endothelial cell": ("CDH5", "ESAM", "CLDN5", "ENG", "FLT1", "RAMP2"),
    "Pericyte": ("NOTCH3", "DES", "ABCC9", "KCNJ8", "COX4I2", "NDUFA4L2"),
    "Smooth muscle cell": ("CALD1", "MYLK", "ACTG2", "LMOD1", "TPM2", "MYL9"),
    "Epithelial cell": ("KRT7", "KRT17", "KRT20", "CLDN4", "MUC1", "TACSTD2"),
    "Cycling epithelial cell": ("CENPF", "BIRC5", "CDC20", "CCNB1", "MCM2", "MCM5"),
    "Mast cell": ("TPSB2", "MS4A2", "GATA2", "HPGDS", "SRGN", "IL1RL1"),
    "Fibroblast": ("COL3A1", "COL6A2", "COL6A3", "C7", "MFAP4", "FBLN1"),
    "Lymphatic endothelial cell": ("CCL21", "CCL14", "FOXC2", "RELN", "MMRN1", "TFF3"),
    "Schwann cell": ("PMP22", "MAG", "NGFR", "ERBB3", "NCAM1", "GFRA3"),
    "Adipocyte": ("LEP", "CIDEC", "LIPE", "PPARG", "CIDEA", "SCD"),
    "Erythroid cell": ("HBA2", "HBD", "AHSP", "SLC4A1", "KLF1", "EPB42"),
}

# Real symbol names used as neutral/background genes, not cell-type signatures.
BACKGROUND_GENES = """ACTB GAPDH B2M RPL3 RPL4 RPL5 RPL6 RPL7 RPL8 RPL9
RPL10 RPL11 RPL12 RPL13 RPL14 RPL15 RPL17 RPL18 RPL19 RPL21 RPL22
RPL23 RPL24 RPL26 RPL27 RPL28 RPL29 RPL30 RPL31 RPL32 RPL34 RPL35
RPL36 RPL37 RPL38 RPL39 RPS2 RPS3 RPS4X RPS5 RPS6 RPS7 RPS8 RPS9
RPS10 RPS11 RPS12 RPS13 RPS14 RPS15 RPS16 RPS17 RPS18 RPS19 RPS20
RPS21 RPS23 RPS24 RPS25 RPS26 RPS27 RPS28 RPS29 UBC UBB HSP90AA1
HSP90AB1 HSPA1A HSPA5 HSPA8 HSPB1 PPIA PPIB TUBA1B TUBB TUBB4B
EEF1A1 EEF1B2 EEF2 EIF3A EIF3B EIF4A1 EIF4E NPM1 NCL HNRNPA1
HNRNPC HNRNPK SNRPD1 SNRPD2 SNRPD3 YWHAZ YWHAE YWHAQ CALM1 CALM2
CALM3 VIM FTL FTH1 TXN PRDX1 PRDX2 PRDX3 PRDX4 PRDX5 PRDX6 SOD1
SOD2 GPX1 CAT ATP5F1A ATP5F1B ATP5F1C ATP5MC1 ATP5MC2 COX5A COX5B
COX6A1 COX6B1 COX7A2 NDUFA1 NDUFA2 NDUFA3 NDUFA5 NDUFA6 NDUFA7
NDUFA8 NDUFA9 NDUFB1 NDUFB2 NDUFB3 NDUFB4 NDUFB5 NDUFB6 NDUFB7
NDUFB8 NDUFS1 NDUFS2 NDUFS3 NDUFV1 NDUFV2 SDHA SDHB SDHC SDHD
UQCRC1 UQCRC2 UQCRB UQCRQ MDH1 MDH2 IDH1 IDH2 IDH3A IDH3B
GPI PGK1 ENO1 ENO2 LDHA LDHB PKM ALDOA ALDOC TPI1 PFKP PFKL
CS ACO2 FH OGDH DLST SUCLG1 SUCLG2 ACAT1 ACAT2 HMGCS1 HMGCR
SQLE FDPS FDFT1 DHCR7 DHCR24 SREBF1 SREBF2 LDLR LRP1 NPC1 NPC2
RAB1A RAB2A RAB5A RAB7A RAB11A RAB14 RHOA RAC1 CDC42 ARF1 ARF6
COPA COPB1 COPB2 COPG1 SEC61A1 SEC61B SEC61G CANX CALR PDIA3 PDIA4
PDIA6 P4HB SSR1 SSR2 SSR3 SSR4 EMC1 EMC2 EMC3 EMC4 EMC6 EMC7
PSMA1 PSMA2 PSMA3 PSMA4 PSMA5 PSMA6 PSMA7 PSMB1 PSMB2 PSMB3
PSMB4 PSMB5 PSMB6 PSMB7 PSMD1 PSMD2 PSMD3 PSMD4 PSMD5 PSMD6
PSMD7 PSMD8 PSMD9 PSMD10 PSMD11 PSMD12 PSMD13 PSMD14""".split()


@dataclass(frozen=True)
class KitSpec:
    name: str
    n_genes: int
    n_types: int
    n_cells: int
    n_batches: int
    signal: float
    dropout_rate: float
    batch_strength: float
    type_concentration: float
    n_batch_genes: int


KITS: dict[str, KitSpec] = {
    "easy": KitSpec("easy", 100, 3, 600, 1, 9.0, 0.04, 0.0, 20.0, 0),
    "medium": KitSpec("medium", 500, 10, 1500, 2, 5.5, 0.13, 0.28, 3.0, 45),
    "hard": KitSpec("hard", 1000, 20, 6000, 4, 6.0, 0.18, 0.35, 0.9, 50),
    "easy_300": KitSpec("easy_300", 300, 3, 600, 1, 9.0, 0.04, 0.0, 20.0, 0),
    "easy_1000": KitSpec("easy_1000", 1000, 3, 600, 1, 9.0, 0.04, 0.0, 20.0, 0),
    "medium_rich": KitSpec("medium_rich", 1000, 10, 1500, 2, 5.5, 0.13, 0.28, 3.0, 45),
    "medium_v2": KitSpec("medium_v2", 1000, 10, 1500, 2, 5.5, 0.13, 0.28, 3.0, 45),
    "hard_v2": KitSpec("hard_v2", 2000, 20, 6000, 4, 6.0, 0.18, 0.35, 0.9, 50),
}


@dataclass
class SyntheticKit:
    spec: KitSpec
    seed: int
    counts: np.ndarray
    genes: list[str]
    cell_ids: list[str]
    batches: np.ndarray
    truth: np.ndarray

    @property
    def allowed_labels(self) -> list[str]:
        return [p[0] for p in CELL_PROGRAMS[:self.spec.n_types]]

    def note(self, constrained: bool = True) -> str:
        """Only a possible-label VOCABULARY is visible, not marker programs."""
        labels = ("allowed_labels: " + ", ".join(self.allowed_labels) + "\n") if constrained else ""
        return (
            "species: human\n"
            "tissue: synthetic mixed human cell populations\n"
            "disease: synthetic benchmark (not a biological specimen)\n"
            + labels
            + "Use differential-expression evidence to infer cell identities. "
            "No atlas, label transfer, predefined gene signatures, or known per-cell labels.\n"
            + ("Consider batch effects in adata.obs.batch.\n" if self.spec.n_batches > 1 else "")
            + "When uncertain, say Unassigned. Do not assume a finer subtype.\n"
        )

    def input_adata(self) -> Any:
        """Create AnnData WITHOUT truth or simulator marker program metadata."""
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError("Install anndata (pip install -e .) to construct AnnData") from exc
        obs = pd.DataFrame(
            {"batch": pd.Categorical(self.batches)}, index=pd.Index(self.cell_ids, name="cell_id")
        )
        var = pd.DataFrame(index=pd.Index(self.genes, name="gene"))
        adata = ad.AnnData(X=self.counts.copy(), obs=obs, var=var)
        adata.layers["counts"] = adata.X.copy()
        # No `true_celltype` in obs, or true program in uns/var, to avoid leakage.
        return adata

    def truth_table(self) -> pd.DataFrame:
        return pd.DataFrame({"cell_id": self.cell_ids, "true_celltype": self.truth,
                             "batch": self.batches})

    def save(self, directory: str | Path, write_h5ad: bool = True) -> Path:
        """Save self-contained NPZ everywhere; also save input.h5ad if available.

        `ground_truth.csv` is for the scorer only. Never pass it to LANTHIA.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "simulation_data.npz", counts=self.counts,
            genes=np.asarray(self.genes, dtype=str), cell_ids=np.asarray(self.cell_ids, dtype=str),
            batches=np.asarray(self.batches, dtype=str),
        )
        self.truth_table().to_csv(directory / "ground_truth.csv", index=False)
        (directory / "kit_spec.json").write_text(
            __import__("json").dumps({"spec": asdict(self.spec), "seed": self.seed}, indent=2),
            encoding="utf-8",
        )
        if write_h5ad:
            try:
                self.input_adata().write_h5ad(directory / "input.h5ad")
            except ImportError:
                pass
        return directory


def simulate_kit(name: str, seed: int = 42) -> SyntheticKit:
    """Simulate count data with cell-specific programs, depth, dropout and batch.

    A fixed seed gives byte-wise reproducible counts in a fixed NumPy version.
    Only the KIT SIZE and generator hyperparameters are exposed to the agents.
    """
    if name not in KITS:
        raise KeyError(f"Unknown kit {name!r}; choices: {list(KITS)}")
    if name == "medium_rich":
        return _extend_medium(seed)
    spec = KITS[name]
    rng = np.random.default_rng(seed)
    type_names = [p[0] for p in CELL_PROGRAMS[:spec.n_types]]
    expanded = name.endswith("_v2") or name in {"easy_300", "easy_1000"}
    programs = [(label, markers + (EXPANDED_PROGRAMS[label] if expanded else ()))
                for label, markers in CELL_PROGRAMS[:spec.n_types]]
    genes = [gene for _, markers in programs for gene in markers]
    if len(genes) != len(set(genes)):
        # Some biologically realistic programs share names (e.g. myeloid lineages).
        genes = list(dict.fromkeys(genes))
    if expanded:
        genes.extend(g for g in BACKGROUND_GENES if g not in genes)
        genes = genes[:spec.n_genes]
    genes.extend(f"GENE_{i:04d}" for i in range(spec.n_genes - len(genes)))
    assert len(genes) == spec.n_genes

    proportions = rng.dirichlet(np.full(spec.n_types, spec.type_concentration))
    minimum = min(75 if spec.n_types == 20 else 20, spec.n_cells // (2 * spec.n_types))
    sizes = np.full(spec.n_types, minimum)
    sizes += rng.multinomial(spec.n_cells - minimum * spec.n_types, proportions)
    type_indices = np.repeat(np.arange(spec.n_types), sizes)
    rng.shuffle(type_indices)
    truth = np.asarray(type_names, dtype=object)[type_indices]
    batches = np.asarray([f"batch_{i+1}" for i in rng.integers(spec.n_batches, size=spec.n_cells)])

    # Shared background expression; each cell type has a *generative* program.
    baseline = rng.gamma(1.4, 0.35, size=spec.n_genes).clip(0.04, 1.4)
    rates = np.tile(baseline, (spec.n_cells, 1))
    idx = {g: i for i, g in enumerate(genes)}
    for type_i, (_, markers) in enumerate(programs):
        cells = np.flatnonzero(type_indices == type_i)
        marker_ids = [idx[g] for g in markers]
        rates[np.ix_(cells, marker_ids)] += spec.signal * (0.65 if expanded else 1.0) * rng.lognormal(
            mean=0.0, sigma=0.24, size=(cells.size, len(marker_ids))
        )

    if spec.n_types == 20:
        # Known challenging neighboring populations; this is hidden ground truth.
        cross_programs = {
            "T cell": ("NKG7",), "Macrophage": ("LST1",),
            "Pericyte": ("ACTA2",), "Fibroblast": ("COL1A1",),
            "Lymphatic endothelial cell": ("PECAM1",),
            "Cycling epithelial cell": ("EPCAM", "KRT8"),
        }
        for label, shared in cross_programs.items():
            cells = np.flatnonzero(truth == label)
            rates[np.ix_(cells, [idx[g] for g in shared])] += spec.signal * 0.55

    if spec.n_batches > 1:
        # Technical batch shifts mostly affect non-marker background genes.
        candidates = np.arange(len([g for g in genes if g in set(x for _, m in programs for x in m)]), spec.n_genes)
        affected = rng.choice(candidates, size=spec.n_batch_genes, replace=False)
        effects = rng.normal(0, spec.batch_strength, size=(spec.n_batches, len(affected)))
        batch_idx = np.asarray([int(b.split("_")[1]) - 1 for b in batches])
        rates[:, affected] *= np.exp(effects[batch_idx])

    depth_sigma = 0.2 if spec.n_types == 3 else (0.35 if spec.n_types == 10 else 0.50)
    depths = rng.lognormal(mean=0.0, sigma=depth_sigma, size=spec.n_cells)
    counts = rng.poisson(rates * depths[:, None]).astype(np.int32)
    if spec.dropout_rate:
        counts[rng.random(counts.shape) < spec.dropout_rate] = 0
    return SyntheticKit(
        spec=spec, seed=seed, counts=counts, genes=genes,
        cell_ids=[f"{name}_cell_{i:05d}" for i in range(spec.n_cells)],
        batches=batches, truth=truth,
    )



# Simulator-only biology. Deliberately overlapping programs, not annotation priors.
RICH_MEDIUM_PROGRAMS = {
    "T cell": "TRBC1 TRBC2 TRAT1 LAT ZAP70 ITK CD28 ICOS MAL CCR7 LEF1 TCF7 CD4 CD8A CD8B",
    "B cell": "CD19 CD22 CD37 BANK1 PAX5 BLK CD72 CD83 CD40 CXCR5 FCRL1 FCRL2 HVCN1 HLA-DPA1 HLA-DPB1",
    "NK cell": "KLRF1 NCR1 GZMB GZMA FCGR3A CTSW KLRB1 KLRC1 KLRC2 KIR2DL1 KIR2DL3 XCL1 XCL2 CD7 CD247",
    "Monocyte": "CTSS VCAN CD14 CCR2 S100A10 LYZ FCGR1A FCGR2A LILRB1 LILRB2 MNDA AIF1 MS4A7 TYROBP CTSD",
    "Macrophage": "C1QC MARCO MSR1 MRC1 CD163 TYROBP FCGR1A TREM2 GPNMB MAFB FOLR2 MERTK LGMN CTSD MS4A7",
    "Dendritic cell": "CD1E CD83 CCR7 LAMP3 HLA-DPB1 IRF8 HLA-DPA1 HLA-DQB1 HLA-DQA1 FLT3 ZBTB46 CLEC9A CST3 ITGAX IRF4",
    "Plasma cell": "IGHG1 IGKC DERL3 TNFRSF17 PRDM1 FKBP11 IRF4 IGHA1 IGHG2 IGHG3 IGHG4 IGHM IGLC2 SPCS3 SEC11C",
    "Neutrophil": "MPO ELANE AZU1 CEACAM8 S100A8 S100A9 FPR1 FPR2 MMP8 MMP9 LTF CAMP OLFM4 CTSG PRTN3",
    "CAF": "FAP POSTN COL5A1 COL6A1 THY1 PDPN COL3A1 COL5A2 COL6A2 COL6A3 PDGFRA FN1 SPARC FBLN1 CTHRC1",
    "Endothelial cell": "CDH5 ESAM CLDN5 ENG FLT1 RAMP2 KLF2 KLF4 PLVAP RGCC EGFL7 TEK ROBO4 PTPRB EPAS1",
}


def _extend_medium(seed):
    """Paired panel extension: retain original cells, batches and all 500 counts.

    New genes are a synthetic model, not empirical single-cell measurements.
    Additional genes share expression across lineages and have independent noise.
    """
    original = simulate_kit("medium", seed)
    spec = KITS["medium_rich"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 312]))
    programs = {label: list(dict.fromkeys([*EXPANDED_PROGRAMS[label], *text.split()]))
                for label, text in RICH_MEDIUM_PROGRAMS.items()}
    extra = sorted(set(g for genes in programs.values() for g in genes) - set(original.genes))
    extra.extend(g for g in dict.fromkeys(BACKGROUND_GENES) if g not in original.genes and g not in extra)
    extra = extra[:spec.n_genes - original.spec.n_genes]
    extra.extend(f"EXTRA_GENE_{i:04d}" for i in range(spec.n_genes-original.spec.n_genes-len(extra)))
    index = {g:i for i,g in enumerate(extra)}
    rates = np.tile(rng.gamma(1.4, .35, len(extra)).clip(.04,1.4), (spec.n_cells,1))
    for label, genes in programs.items():
        cells = np.flatnonzero(original.truth == label)
        cols = [index[g] for g in genes if g in index]
        if cols:
            # Vary strengths between genes; overlapping programs accumulate signal.
            strength = rng.uniform(.28, .82, len(cols)) * spec.signal
            rates[np.ix_(cells,cols)] += strength * rng.lognormal(0,.35,(len(cells),len(cols)))
    depth = original.counts.sum(1).astype(float)
    depth = np.clip(depth / np.median(depth), .25, 4.)
    batch_ids = np.array([int(b.split('_')[1])-1 for b in original.batches])
    cols = rng.choice(len(extra),size=min(spec.n_batch_genes,len(extra)),replace=False)
    shifts = rng.normal(0,spec.batch_strength,(spec.n_batches,len(cols)))
    rates[:,cols] *= np.exp(shifts[batch_ids])
    counts = rng.poisson(rates*depth[:,None]).astype(np.int32)
    counts[rng.random(counts.shape)<spec.dropout_rate] = 0
    return SyntheticKit(spec,seed,np.concatenate([original.counts,counts],axis=1),
                        original.genes+extra,list(original.cell_ids),original.batches.copy(),original.truth.copy())
