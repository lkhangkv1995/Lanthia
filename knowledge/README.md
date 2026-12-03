# Optional biological prior (experimental)

`starter_markers.tsv` is an author-generated provisional human marker handbook covering immune, stromal, epithelial, neural, endocrine and other populations. It is NOT an extracted or independently verified CellMarker/PanglaoDB dataset; associations are not exclusive, tissue-specific or definitive. Review before use on real samples. CAF and cycling epithelial labels include state-associated markers and require additional evidence in real samples. No simulation code or truth is used by the knowledge module; however, the synthetic generator and this handbook share canonical marker biology, so synthetic performance is not independent biological validation.

The table has one row per association: `gene`, `cell_type`, `species`, `tissue`, `lineage`, `source`, `evidence`. Use exact gene symbols and explicit species. The matcher accepts a small terminology alias list; it does not infer arbitrary ontology mappings. For tissue-specific rows, only exact tissue matches or general rows are used (synthetic mixed populations accept all tissues). Harmonize tissue labels and category names explicitly for real datasets. The hash of the combined table is recorded in each run.

## Expand with independently maintained resources

The upstream bulk downloads were not available in the development sandbox, and redistribution rights for raw files were not verified. No third-party bulk data are bundled. Obtain them locally according to their respective terms. The PanglaoDB page reports 8,286 associations, 178 cell types, 4,679 gene symbols and 29 tissues for the March 2020 release. To import it (network required):

```bash
python knowledge/import_markers.py --format panglaodb --download --output knowledge/panglaodb.tsv
```

Or download the archive manually from https://panglaodb.se/markers/PanglaoDB_markers_27_Mar_2020.tsv.gz and supply `--input` instead of `--download`. Source: Franzén et al., Database 2019, doi:10.1093/database/baz046. Species flags are retained; sensitivity and specificity fields are not currently used.

CellMarker 2.0: https://bio-bigdata.hrbmu.edu.cn/CellMarker2.0/ (doi:10.1093/nar/gkac947). Download the desired source file; inspect column names first. Normalize long-form (one gene per row) files using the custom importer, e.g. **adjust the column mapping to your actual file**:

```bash
python knowledge/import_markers.py --format custom --input my_cellmarker.tsv --output knowledge/cellmarker.tsv --source 'CellMarker 2.0' --columns '{"gene":"gene_symbol","cell_type":"cell_name","species":"species","tissue":"tissue_type"}'
```

For Excel files install `openpyxl`. For multi-gene rows, explode gene lists into separate rows before import. For files without species use `--species human` or `--species mouse` explicitly. Preserve curated vs computationally inferred evidence in the evidence field where available. Cell Ontology integration is deferred; aliases are currently manually defined. Pass the normalized file path via `knowledge_files=[...]` to `lanthia.demo.annotate`; freeze the chosen source(s) before benchmarking. The importer writes a manifest with raw file checksum. Avoid committing upstream downloads until redistribution rights are confirmed.
