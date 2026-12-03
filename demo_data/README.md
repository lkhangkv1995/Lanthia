# CRC atlas demonstration data

No patient-level expression matrices or atlas chunks are redistributed in this repository.
Download from the [CRC atlas website](https://crc.icbi.at/) and cite the original study:
Marteau et al., *Single-cell integration and multi-modal profiling reveals phenotypes and spatial organization of neutrophils in colorectal cancer*, Cancer Cell, [doi:10.1016/j.ccell.2025.12.003](https://doi.org/10.1016/j.ccell.2025.12.003).
See also the [source repository](https://github.com/icbi-lab/crc-atlas) and [data record](https://zenodo.org/records/17878122). Follow the upstream data terms and attribution requirements.

From the repository root, with LANTHIA installed:

```bash
wget -c \
    https://crc.icbi.at/h5ad/final_crc_atlas-adata.h5ad \
    -O CRC_atlas.h5ad
python scripts/split_crc_atlas.py CRC_atlas.h5ad --output-dir demo_data --chunk-size 1000 --max-chunks 10
```

The script writes `batch_01.h5ad` through `batch_10.h5ad` (or fewer if the input is small), preserves original annotations and `.raw`, and records source row ranges. `--start-chunk 11 --max-chunks 10` continues with the next ten. `--all` explicitly opts into the full split, which may require substantial disk and memory. The script reads backed slices, but other atlas metadata can still consume memory. It does not modify the input, shuffle cells, stratify by labels, or create a synthetic batch covariate. The last chunk may be shorter. These sequential chunks are reproducible for a fixed atlas file and row order, but may not be identical to the original developer's manually generated chunks. A file chunk is not necessarily an independent patient, sample or biological batch. For generalization studies, split by independent individuals/studies rather than sequential rows.

Open `demo.ipynb` and choose one chunk. The example expects `.raw.X` with counts and gene symbols in `var['features']` (or the aligned raw var). Verify those fields in the downloaded release. If raw counts are in a layer or `X`, change the input arguments accordingly. The default `Annotation_0` is a constrained named-category benchmark; set `REFERENCE_COLUMN = None` for an unlabeled run. Data and output files are ignored by Git.
