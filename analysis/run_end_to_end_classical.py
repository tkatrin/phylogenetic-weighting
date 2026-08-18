from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis.end_to_end_benchmark import (
    assemble_end_to_end_classical_results,
    benchmark_classical_from_raw_fastas,
    save_classical_end_to_end,
    write_raw_family_fastas,
)
from analysis.phylo_local import parse_pandit_families


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--analysis-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mafft-threads", type=int, default=-1)
    args = parser.parse_args()

    rows = pd.read_csv(
        args.analysis_output / "model_sweep_rows.csv.gz"
    )
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    folds = pd.read_csv(
        args.analysis_output
        / "nested_cv"
        / "nested_cv_family_folds.csv"
    )
    families = parse_pandit_families(
        args.result_root.parent / "Pandit17.0.gz",
        rows["FAM"].unique(),
    )
    raw_fasta_dir = args.output / "raw_fastas"
    manifest = write_raw_family_fastas(rows, families, raw_fasta_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output / "raw_fasta_manifest.csv", index=False)

    classical = benchmark_classical_from_raw_fastas(
        rows,
        raw_fasta_dir,
        mafft_threads=args.mafft_threads,
    )
    result = assemble_end_to_end_classical_results(classical, folds)
    save_classical_end_to_end(result, args.output)
    classical["candidate_predictions"].to_csv(
        args.output / "clustering_candidate_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    classical["candidate_evaluation"].to_csv(
        args.output / "clustering_candidate_per_family.csv",
        index=False,
    )
    classical["component_runtime"].to_csv(
        args.output / "clustering_component_runtime.csv",
        index=False,
    )
    print("\nRuntime")
    print(result["runtime_summary"].to_string(index=False))
    print("\nSelected thresholds")
    print(result["selected_thresholds"].to_string(index=False))


if __name__ == "__main__":
    main()
