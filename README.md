# LANTHIA v1.0.0

**LLM-based Agentic Network for Single-Cell Transcriptomic Heterogeneity, Identity, and Annotation**

[![Version](https://img.shields.io/badge/version-1.0.0-blue)](CHANGELOG.md) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

LANTHIA annotates single-cell transcriptomic data using natural-language instructions, optional biological marker knowledge, quantitative expression evidence and individual-cell scoring. It does not require a reference expression atlas, supervised classifier, or label transfer. Local Ollama inference supports a fully local workflow without paid API calls. Knowledge-assisted mode uses predefined marker associations; it is **not signature-free**.

![LANTHIA agent workflow](intro.png)

*The default knowledge-assisted workflow. The Receiver produces measured expression evidence for the Annotator and Evaluator. The Calibrator combines independent cell scores and investigated cluster labels. Individual reference assignments are withheld from inference; an allowed category vocabulary may be supplied in constrained annotation. The no-handbook mode uses direct cluster annotation instead.*

**Research software, not a clinical tool.** Version 1.0.0 is the first public release of the previously frozen v0.4.0 methodology; independent validation remains limited.

## Quick start

Python 3.10+ (3.11 or 3.12 recommended). From a checkout:

```bash
python -m venv .venv
source .venv/bin/activate             # Linux/macOS/WSL
python -m pip install -e '.[notebook]'
```

On Windows, activate with `.venv\Scripts\activate` in Command Prompt, or use WSL. Install [Ollama](https://ollama.com/download) separately. In a terminal:

```bash
ollama pull qwen2.5:3b
ollama serve                         # only if not already running
```

From another terminal in the repository root:

```bash
jupyter lab demo.ipynb
```

Use the supplied kernel environment. The demo prepends the current checkout's `src` path. If using an existing environment, restart its kernel after updating files.

## Annotate your data

```python
import scanpy as sc
from lanthia.demo import annotate

adata = sc.read_h5ad('my_data.h5ad')
prompt = '''
Species: human
Tissue: colorectal tissue
Categories: Bcells, Epithelial cells, Myeloid cells, Stromal cells, Tcells
Use coherent lineage evidence. Do not force an identity if evidence is insufficient.
'''
result = annotate(adata, prompt, counts_source='auto', final_method='calibrated')
annotated = result.adata
print(annotated.obs['lanthia_celltype'].value_counts())
```

The convenience API recognizes a comma-separated `Categories:` line, or pass `allowed_labels=[...]` explicitly. To run without a fixed vocabulary:

```python
prompt = '''Species: human
Tissue: colorectal tissue
Completely blind, explore and identify the cell types.
'''
result = annotate(adata, prompt, counts_source='auto', final_method='cell_only')
```

Open-ended means no supplied category list, not no biological knowledge. Outside-handbook identities may be proposed at cluster level but cannot receive independent marker-based scores without a program. `use_prior=False` enables direct LLM cluster annotation without the handbook. Use unique gene symbols (`gene_symbol_column='features'` for the CRC example). Only finite, nonnegative integer counts are currently supported: `counts_source='raw'`, `'X'`, `'layer'` with `counts_layer=...`, or `'auto'` (counts layer, raw, then X). Normalized-only input is deferred. Raw counts are used for internal processing; the original AnnData and metadata are preserved. QC failures are marked `Unassigned_QC`.

If `adata.obs.batch` describes a real batch variable, add `adata.obs.batch is the batch variable. Review batch composition.` to the prompt or set `batch_key='batch', batch_mode='review'`. Optional `pip install -e '.[batch]'` and `batch_mode='harmony'` enable embedding correction when there are at least two batches; individual expression scores and DEG are not batch-corrected. Do not confuse file chunks with technical batches.

## Agent interaction

| Stage | Responsibility in the released demo |
|---|---|
| **Receiver** | Select raw counts, perform QC, normalize, construct neighborhoods and clusters, calculate informative DEGs, refine heterogeneous clusters. |
| **Annotator** | Obtain cluster-level biological identities from a local LLM, with compact retrieved marker knowledge when enabled. |
| **Evaluator** | Quantify additional measured candidate-marker expression and apply deterministic conservative evidence checks. It is not a second LLM verdict in this workflow. |
| **Calibrator** | Independently score cells against marker programs and, in the calibrated branch, use investigated cluster labels as fallback. Abstentions are allowed. |

The notebook retains all available prediction branches. `direct` is LLM-only; `marker_only` is cluster-level marker scoring; `context` uses knowledge-augmented LLM annotation; `investigated` adds measured expression checks; `cell_only` uses independent cell scoring; `calibrated` adds investigated cluster fallback. The last two are distinct, and fallback can reduce precision. Score margins are heuristic, not calibrated probabilities. Constrained mode supports all six; open-ended and no-prior runs expose fewer branches. `prior_mode='auto'` projects existing subtype programs for recognized coarse compartments; `'frozen'` uses the unchanged handbook; `compare_priors=True` compares both when applicable. No new genes are introduced by coarse projection. See [knowledge documentation](knowledge/README.md) for limitations and local import tools.

## CRC atlas demo

The example uses 1,000-cell chunks of the public [Single-cell Colorectal Cancer Atlas](https://crc.icbi.at/), from Marteau et al., *Single-cell integration and multi-modal profiling reveals phenotypes and spatial organization of neutrophils in colorectal cancer*, Cancer Cell, [doi:10.1016/j.ccell.2025.12.003](https://doi.org/10.1016/j.ccell.2025.12.003). Data are **not** bundled. See [data preparation and attribution](demo_data/README.md).

```bash
wget -c \
    https://crc.icbi.at/h5ad/final_crc_atlas-adata.h5ad \
    -O CRC_atlas.h5ad
python scripts/split_crc_atlas.py CRC_atlas.h5ad --chunk-size 1000 --max-chunks 10
```

The notebook defaults to `demo_data/batch_02.h5ad`, `Annotation_0`, and the calibrated method with automatic coarse projection. Change `REFERENCE_COLUMN` to `Annotation_2` to test more detailed named identities, or `None` for unlabeled data. For a constrained benchmark, only the distinct allowed label names are extracted from the reference before inference. Individual reference assignments are used afterwards for accuracy, macro-F1, coverage, UMAP and the confusion matrix. Numeric `Annotation_1` groups require group-recovery rather than exact biological-label evaluation. Use the `evaluate` helper with `reference_mode='groups'` for that analysis; the included notebook is for named categories.

### Initial development results

Observed on two developer-provided CRC chunks using the v0.4.0 code and Qwen2.5:3B, 1,000 cells per chunk, five broad compartments, coarse projected handbook. These are historical development runs, not fresh v1.0.0 executions or independent validation cohorts. The exact original chunking procedure was not supplied; the included sequential splitter may not reconstruct these same cells.

| Method | batch_10 | batch_02 |
|---|---:|---:|
| Direct | 39.3% | 44.7% |
| Marker only | 84.9% | 80.2% |
| Context | 58.9% | 52.3% |
| Investigated | 92.9% | 84.2% |
| Cell only | 89.2% | 89.5% |
| Calibrated | 98.3% | 97.5% |

These accuracies count abstentions as errors among eligible reference labels. The batch_02 calibrated macro-F1 was 0.9697. Chunk-level results do not establish generalization to independent patients or higher-resolution annotation. The synthetic simulator and starter handbook share conventional marker biology, creating circularity; synthetic results are diagnostic rather than independent evidence. The synthetic benchmark APIs and regression tests are retained in the Python package; `demo.ipynb` is the sole user-facing notebook. Additional comparisons against deterministic scoring with equivalent fallback, held-out biological categories, incomplete priors and independent samples are needed before claiming superiority of the agent framework.

## Outputs and evaluation

```python
from lanthia.demo import evaluate
metrics, partitions = evaluate(result, 'Annotation_0', reference_mode='named')
```

Each run writes a timestamped directory under `results/`, with `annotated.h5ad` (unless disabled), annotation coverage, per-branch predictions, marker programs, DEGs, targeted measurements, provenance and raw LLM logs. Optional evaluation writes benchmark summary, per-category metrics, reference eligibility, partition diagnostics and confusion tables. Original cells, expression, layers, raw matrix and metadata are retained in the output copy, with `lanthia_celltype`, `lanthia_<method>`, QC and cluster columns added. Inspect LLM logs before sharing; remote backends can transmit compact expression summaries and user prompts. Never include patient data, credentials or local result folders in Git.

## Repository

```text
lanthia/
├── intro.png
├── demo.ipynb                 # main notebook, optional evaluation + confusion matrix
├── demo_data/README.md        # dataset acquisition and attribution
├── scripts/split_crc_atlas.py
├── knowledge/                 # editable provisional marker prior, import tools
├── src/lanthia/               # agent logic, local backend and public demo helper
├── tests/                     # regression and integration tests
├── BASELINE_MANIFEST.json     # historical v0.4.0 record
├── CLEANUP_MANIFEST.json      # historical v0.4.0 record
├── RELEASE_MANIFEST.json      # release checksums / changes
├── CHANGELOG.md
├── LICENSE
└── pyproject.toml
```

For installed usage outside a checkout, the package includes an identical starter-handbook snapshot as fallback. A repository-local `knowledge/starter_markers.tsv` takes priority; explicit `knowledge_files` overrides both. Third-party bulk marker resources are not included. Legacy adaptive `LANTHIA(...).run()` and CLI are preserved for historical reproducibility, not the primary knowledge-assisted pipeline.

## Development and license

```bash
python -m pip install -e '.[dev,notebook]'
python -m pytest -q
```

MIT for project code and documentation; upstream data and imported marker resources retain their own terms. Cite the CRC atlas paper and any external marker sources used. See [CHANGELOG.md](CHANGELOG.md). The project is a research tool; not intended for clinical decisions.
