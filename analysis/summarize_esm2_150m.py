from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    json_default,
    paired_bootstrap,
)


ESM2_METHOD = "esm2_150m_full_geometry"
ESMC_METHOD = "esmc_300m_full_geometry"
CLUSTERING_METHOD = "clustering_end_to_end_nested_threshold"
LABELS = {
    ESM2_METHOD: "ESM-2 150M + full geometry",
    ESMC_METHOD: "ESM-C 300M + full geometry",
    CLUSTERING_METHOD: "Clustering + MAFFT",
}


def comparison_plot(
    quality: pd.DataFrame,
    runtime: pd.DataFrame,
    evaluation: pd.DataFrame,
    output_path: str | Path,
) -> None:
    order = [CLUSTERING_METHOD, ESM2_METHOD, ESMC_METHOD]
    quality = quality.set_index("method_name").reindex(order)
    runtime = runtime.set_index("method_name").reindex(order)
    wide = evaluation.pivot(
        index="FAM",
        columns="method_name",
        values="spearman",
    )
    difference = (
        wide[ESM2_METHOD] - wide[CLUSTERING_METHOD]
    ).dropna()
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.3))
    colors = ["#f59e0b", "#16a34a", "#2563eb"]
    labels = [LABELS[name] for name in order]
    axes[0].barh(
        labels,
        quality["spearman_mean"],
        color=colors,
    )
    axes[0].set_xlabel("Macro mean Spearman")
    axes[0].set_title("Quality: same 180 outer-test families")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(
        labels,
        runtime["warm_total_seconds"],
        color=colors,
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Raw FASTA → weights, seconds (log)")
    axes[1].set_title("End-to-end warm runtime")
    axes[1].grid(axis="x", alpha=0.25)

    difference_range = float(np.ptp(difference.to_numpy()))
    bins = 1 if difference_range < 1e-12 else min(24, len(difference))
    axes[2].hist(difference, bins=bins, color="#16a34a", alpha=0.85)
    axes[2].axvline(0, color="black", linewidth=1)
    axes[2].axvline(
        difference.mean(),
        color="#dc2626",
        linewidth=1.5,
    )
    axes[2].set_xlabel("ESM-2 150M minus clustering Spearman")
    axes[2].set_ylabel("Families")
    axes[2].set_title("Paired family differences")
    axes[2].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    esm2_evaluation: pd.DataFrame,
    esm2_folds: pd.DataFrame,
    reference_folds: pd.DataFrame,
    classical_evaluation: pd.DataFrame,
    esmc_evaluation: pd.DataFrame,
    classical_runtime: pd.DataFrame,
    esm2_runtime: dict,
    esmc_runtime: dict,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame | dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not esm2_folds.equals(reference_folds):
        raise AssertionError(
            "ESM-2 and reference nested-CV family assignments differ"
        )
    esm2 = esm2_evaluation[
        esm2_evaluation["method_name"].eq("nested_full_geometry")
    ].copy()
    esm2["method_name"] = ESM2_METHOD
    esmc = esmc_evaluation[
        esmc_evaluation["method_name"].eq("nested_full_geometry")
    ].copy()
    esmc["method_name"] = ESMC_METHOD
    clustering = classical_evaluation[
        classical_evaluation["method_name"].eq(CLUSTERING_METHOD)
    ].copy()
    evaluation = pd.concat(
        [clustering, esm2, esmc],
        ignore_index=True,
        sort=False,
    )
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Each method must evaluate each family once")
    quality = aggregate_evaluation(evaluation)

    comparison_rows = []
    for first, second in (
        (ESM2_METHOD, CLUSTERING_METHOD),
        (ESM2_METHOD, ESMC_METHOD),
    ):
        for metric in METRIC_NAMES:
            comparison_rows.append(
                paired_bootstrap(
                    evaluation,
                    first,
                    second,
                    metric=metric,
                    n_boot=4000,
                    seed=42,
                )
            )
    comparisons = pd.DataFrame(comparison_rows)

    clustering_runtime = classical_runtime[
        classical_runtime["method_name"].eq(CLUSTERING_METHOD)
    ].copy()
    esm2_runtime_row = {
        "method_name": ESM2_METHOD,
        **{
            key: esm2_runtime[key]
            for key in (
                "n_families",
                "n_sequences",
                "n_residues",
                "warm_total_seconds",
                "cold_total_seconds",
                "process_cold_total_seconds",
                "median_family_seconds",
                "p95_family_seconds",
                "max_family_seconds",
            )
        },
        "prerequisite": (
            "raw FASTA; ESM-2 embeddings and geometry computed online"
        ),
    }
    esmc_runtime_row = {
        "method_name": ESMC_METHOD,
        **{
            key: esmc_runtime[key]
            for key in (
                "n_families",
                "n_sequences",
                "n_residues",
                "warm_total_seconds",
                "cold_total_seconds",
                "process_cold_total_seconds",
                "median_family_seconds",
                "p95_family_seconds",
                "max_family_seconds",
            )
        },
        "prerequisite": (
            "raw FASTA; ESM-C embeddings and geometry computed online"
        ),
    }
    runtime = pd.concat(
        [
            clustering_runtime,
            pd.DataFrame([esm2_runtime_row, esmc_runtime_row]),
        ],
        ignore_index=True,
        sort=False,
    )
    runtime["relative_to_clustering"] = (
        runtime["warm_total_seconds"]
        / float(clustering_runtime["warm_total_seconds"].iloc[0])
    )

    evaluation.to_csv(output_dir / "per_family_metrics.csv", index=False)
    quality.to_csv(output_dir / "quality_summary.csv", index=False)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    runtime.to_csv(output_dir / "runtime_summary.csv", index=False)
    comparison_plot(
        quality,
        runtime,
        evaluation,
        output_dir / "esm2_150m_vs_clustering.png",
    )
    interpretation = {
        "primary_comparison": (
            "ESM-2 150M full geometry versus MAFFT clustering"
        ),
        "population": "180 original train families",
        "quality_protocol": (
            "same five nested grouped outer folds; every learned transform "
            "is refit inside each outer fold"
        ),
        "common_runtime_start": (
            "raw unaligned FASTA; no cached MSA, embeddings or geometry"
        ),
        "model_selection_tested": False,
        "old_validation_used": False,
        "external_test_used": False,
        "fold_assignments_identical": True,
        "esm2_model": esm2_runtime["model_id"],
        "esm2_embedding_dimension": esm2_runtime["embedding_dimension"],
        "esm2_saliency_rule": (
            "top 10% = 64 coordinates, selected by a fold-local "
            "evolutionary-distance probe"
        ),
        "architecture_note": (
            "The downstream architecture and training protocol match ESM-C; "
            "only the backbone representation dimension changes."
        ),
        "scope_warning": (
            "ESM-2 and ESM-C differ in architecture and training data, so "
            "this is a practical backbone comparison, not a pure parameter-"
            "count ablation."
        ),
    }
    (output_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2, default=json_default)
    )
    return {
        "evaluation": evaluation,
        "quality": quality,
        "comparisons": comparisons,
        "runtime": runtime,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--esm2-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--end-to-end-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study = summarize(
        esm2_evaluation=pd.read_csv(
            args.esm2_root
            / "nested_cv"
            / "nested_cv_outer_per_family.csv"
        ),
        esm2_folds=pd.read_csv(
            args.esm2_root / "nested_cv" / "nested_cv_family_folds.csv"
        ),
        reference_folds=pd.read_csv(
            args.reference_root / "nested_cv_family_folds.csv"
        ),
        classical_evaluation=pd.read_csv(
            args.end_to_end_root / "classical_per_family_metrics.csv"
        ),
        esmc_evaluation=pd.read_csv(
            args.reference_root / "nested_cv_outer_per_family.csv"
        ),
        classical_runtime=pd.read_csv(
            args.end_to_end_root / "end_to_end_runtime_summary.csv"
        ),
        esm2_runtime=json.loads(
            (
                args.esm2_root / "end_to_end_runtime_summary.json"
            ).read_text()
        ),
        esmc_runtime=json.loads(
            (
                args.end_to_end_root
                / "full_geometry_runtime_summary.json"
            ).read_text()
        ),
        output_dir=args.output,
    )
    print(study["quality"].to_string(index=False))
    print(study["comparisons"].to_string(index=False))
    print(study["runtime"].to_string(index=False))


if __name__ == "__main__":
    main()
