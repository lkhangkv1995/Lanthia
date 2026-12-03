#!/usr/bin/env python3
"""Write bounded, nonoverlapping cell subsets of a local CRC Atlas h5ad.

Chunk numbering is one-based. Rows are sequential in the source file (no
reference-label stratification). Existing obs, var, X and raw are retained.
Backed reading avoids loading the complete X matrix, but metadata, layers and
other AnnData components may still require considerable memory.
"""
from pathlib import Path
import argparse
import json


def split_atlas(source, output_dir, *, chunk_size=1000, start_chunk=1,
                max_chunks=None, overwrite=False):
    import anndata as ad
    source = Path(source).resolve()
    out = Path(output_dir).resolve()
    if chunk_size < 1 or start_chunk < 1 or (max_chunks is not None and max_chunks < 1):
        raise ValueError('Chunk size, start chunk and max chunks must be positive')
    out.mkdir(parents=True, exist_ok=True)
    atlas = ad.read_h5ad(source, backed='r')
    try:
        total = (atlas.n_obs + chunk_size - 1) // chunk_size
        if start_chunk > total:
            raise ValueError(f'Start chunk {start_chunk} exceeds {total} available chunks')
        stop = total + 1 if max_chunks is None else min(total + 1, start_chunk + max_chunks)
        targets = [(i, out / f'batch_{i:02d}.h5ad') for i in range(start_chunk, stop)]
        if not overwrite:
            existing = [str(p) for _, p in targets if p.exists()]
            if existing:
                raise FileExistsError(f'Existing chunks: {existing[:5]}. Use --overwrite or choose another output directory.')
        records = []
        for i, dest in targets:
            lo, hi = (i - 1) * chunk_size, min(i * chunk_size, atlas.n_obs)
            chunk = atlas[lo:hi, :].to_memory()
            # Do not use artificial file/chunk IDs as technical batch covariates.
            # Preserve any real batch metadata already present in the source.
            if source == dest:
                raise ValueError('Output would overwrite input atlas')
            tmp = dest.with_suffix('.tmp.h5ad')
            try:
                chunk.write_h5ad(tmp, compression='gzip')
                tmp.replace(dest)
            finally:
                if tmp.exists(): tmp.unlink()
            records.append({'file': dest.name, 'start_row': lo, 'stop_row_exclusive': hi,
                            'n_cells': chunk.n_obs, 'n_genes': chunk.n_vars,
                            'has_raw': chunk.raw is not None})
            print(f'{dest.name}: {chunk.n_obs:,} cells, rows [{lo:,}, {hi:,})', flush=True)
            del chunk
        manifest = {'source': str(source), 'source_n_cells': atlas.n_obs,
                    'chunk_size': chunk_size, 'method': 'sequential_source_order',
                    'chunks': records}
        path = out / f'split_manifest_{start_chunk:02d}_{stop-1:02d}.json'
        path.write_text(json.dumps(manifest, indent=2) + '\n')
        return manifest
    finally:
        atlas.file.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--output-dir', type=Path, default=Path('demo_data'))
    p.add_argument('--chunk-size', type=int, default=1000)
    p.add_argument('--start-chunk', type=int, default=1)
    p.add_argument('--max-chunks', type=int, default=10,
                   help='Default: 10 chunks to limit storage use; use --all to split the remainder')
    p.add_argument('--all', action='store_true', help='Write every remaining chunk (potentially thousands)')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    split_atlas(args.source, args.output_dir, chunk_size=args.chunk_size,
                start_chunk=args.start_chunk, max_chunks=None if args.all else args.max_chunks,
                overwrite=args.overwrite)


if __name__ == '__main__':
    main()
