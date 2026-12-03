"""Command line entry point for a single .h5ad analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
import os

from . import AnalysisConfig, LANTHIA, DemoBackend, OpenAIBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="LANTHIA four-agent annotation (research prototype)")
    parser.add_argument("--input", required=True, help="Input h5ad with raw counts")
    parser.add_argument("--note-file", required=True, help="Plain text receiver note")
    parser.add_argument("--output", default="results/run_01")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--demo", action="store_true", help="SIMULATED LABELS ONLY")
    parser.add_argument("--resolution", type=float, default=0.6)
    parser.add_argument("--min-genes", type=int, default=200)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--counts-layer", default=None)
    parser.add_argument("--no-calibration", action="store_true",
                        help="Preserve Annotator cluster labels; disable per-cell reassignment")
    args = parser.parse_args()
    import scanpy as sc

    adata = sc.read_h5ad(args.input)
    note = Path(args.note_file).read_text(encoding="utf-8")
    backend = DemoBackend() if args.demo else OpenAIBackend(model=args.model)
    result = LANTHIA(backend, AnalysisConfig(
        resolution=args.resolution, min_genes=args.min_genes,
        max_rounds=args.max_rounds, counts_layer=args.counts_layer,
        calibrate_cells=not args.no_calibration,
    )).run(adata, note)
    path = result.save(args.output)
    if args.demo:
        print("WARNING: DEMO labels are artificial and must never be used scientifically")
    print(f"Saved: {path.resolve()}")
    print(result.summary())


if __name__ == "__main__":
    main()

