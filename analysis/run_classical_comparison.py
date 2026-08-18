from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis.classical_comparison import run_classical_comparison
from analysis.phylo_local import parse_pandit_families


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--analysis-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-reuse", action="store_true")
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
    nested_evaluation = pd.read_csv(
        args.analysis_output
        / "nested_cv"
        / "nested_cv_outer_per_family.csv"
    )
    nested_predictions = pd.read_csv(
        args.analysis_output
        / "nested_cv"
        / "nested_cv_outer_predictions.csv.gz"
    )
    pandit_path = args.result_root.parent / "Pandit17.0.gz"
    families = parse_pandit_families(
        pandit_path,
        rows["FAM"].unique(),
    )
    study = run_classical_comparison(
        rows=rows,
        families=families,
        folds=folds,
        nested_evaluation=nested_evaluation,
        nested_predictions=nested_predictions,
        embedding_dir=args.result_root / "embeddings" / "esmc_300m",
        checkpoint_path=(
            args.analysis_output / "embedding_feature_full_geometry.pt"
        ),
        probe_path=(
            args.analysis_output / "embedding_distance_probe.npz"
        ),
        output_dir=args.output,
        reuse_artifacts=not args.no_reuse,
    )
    print("\nQuality")
    print(study["quality_summary"].to_string(index=False))
    print("\nSelected clustering thresholds")
    print(study["selected_thresholds"].to_string(index=False))
    print("\nRuntime")
    print(study["runtime_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
