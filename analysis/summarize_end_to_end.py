from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    paired_bootstrap,
)


METHOD_ORDER = [
    "nested_full_geometry",
    "clustering_end_to_end_nested_threshold",
    "henikoff_end_to_end",
    "taxonomic_organism_code_end_to_end",
    "taxonomic_coarse_end_to_end",
]
METHOD_LABELS = {
    "nested_full_geometry": "Full geometry",
    "clustering_end_to_end_nested_threshold": "Clustering + MAFFT",
    "henikoff_end_to_end": "Henikoff + MAFFT",
    "taxonomic_organism_code_end_to_end": "Taxonomic: organism",
    "taxonomic_coarse_end_to_end": "Taxonomic: coarse",
}


def combine_end_to_end_results(
    nested_evaluation: pd.DataFrame,
    classical_evaluation: pd.DataFrame,
    classical_runtime: pd.DataFrame,
    full_runtime_summary: dict,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame | dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    learned = nested_evaluation[
        nested_evaluation["method_name"].eq("nested_full_geometry")
    ].copy()
    evaluation = pd.concat(
        [learned, classical_evaluation],
        ignore_index=True,
        sort=False,
    )
    quality_summary = aggregate_evaluation(evaluation)

    comparisons = []
    for second in METHOD_ORDER[1:]:
        for metric in METRIC_NAMES:
            comparisons.append(
                paired_bootstrap(
                    evaluation,
                    "nested_full_geometry",
                    second,
                    metric=metric,
                    n_boot=4000,
                    seed=42,
                )
            )
    comparisons = pd.DataFrame(comparisons)

    runtime = classical_runtime.copy()
    runtime["warm_total_seconds"] = runtime["total_seconds"]
    runtime["cold_total_seconds"] = runtime["total_seconds"]
    runtime["process_cold_total_seconds"] = runtime["total_seconds"]
    runtime["prerequisite"] = runtime["method_name"].map(
        {
            "taxonomic_organism_code_end_to_end": (
                "raw FASTA with UniProt-style organism code"
            ),
            "taxonomic_coarse_end_to_end": (
                "raw FASTA with UniProt-style organism code"
            ),
            "henikoff_end_to_end": "raw FASTA; MAFFT included",
            "clustering_end_to_end_nested_threshold": (
                "raw FASTA; MAFFT included"
            ),
        }
    )
    full_row = {
        "method_name": "nested_full_geometry",
        "n_families": full_runtime_summary["n_families"],
        "n_sequences": full_runtime_summary["n_sequences"],
        "n_residues": full_runtime_summary["n_residues"],
        "total_seconds": full_runtime_summary["warm_total_seconds"],
        "warm_total_seconds": full_runtime_summary["warm_total_seconds"],
        "cold_total_seconds": full_runtime_summary["cold_total_seconds"],
        "process_cold_total_seconds": full_runtime_summary[
            "process_cold_total_seconds"
        ],
        "median_family_seconds": full_runtime_summary[
            "median_family_seconds"
        ],
        "p95_family_seconds": full_runtime_summary["p95_family_seconds"],
        "max_family_seconds": full_runtime_summary["max_family_seconds"],
        "prerequisite": (
            "raw FASTA; ESM-C embeddings and geometry computed online"
        ),
    }
    runtime = pd.concat(
        [runtime, pd.DataFrame([full_row])],
        ignore_index=True,
        sort=False,
    )
    runtime["cold_start_overhead_seconds"] = (
        runtime["cold_total_seconds"] - runtime["warm_total_seconds"]
    )

    quality_summary.to_csv(output_dir / "end_to_end_quality_summary.csv", index=False)
    evaluation.to_csv(output_dir / "end_to_end_per_family_metrics.csv", index=False)
    comparisons.to_csv(
        output_dir / "end_to_end_paired_comparisons.csv",
        index=False,
    )
    runtime.to_csv(output_dir / "end_to_end_runtime_summary.csv", index=False)
    make_end_to_end_plot(
        quality_summary,
        runtime,
        output_dir / "end_to_end_comparison.png",
    )
    interpretation = {
        "common_start": (
            "one raw, unaligned FASTA per family; no precomputed MSA, "
            "embeddings, geometry or weights"
        ),
        "software_installation_and_model_download_included": False,
        "full_geometry_weights_available_locally": (
            "ESM-C 300M backbone + trained full-geometry predictor + probe"
        ),
        "runtime_note": (
            "Warm means models already resident. Cold adds local checkpoint "
            "loading. Process-cold additionally adds Python/library imports."
        ),
    }
    (output_dir / "end_to_end_interpretation.json").write_text(
        json.dumps(interpretation, indent=2)
    )
    return {
        "evaluation": evaluation,
        "quality_summary": quality_summary,
        "comparisons": comparisons,
        "runtime_summary": runtime,
        "interpretation": interpretation,
    }


def make_end_to_end_plot(
    quality_summary: pd.DataFrame,
    runtime_summary: pd.DataFrame,
    output_path: str | Path,
) -> None:
    quality = (
        quality_summary.set_index("method_name")
        .reindex(METHOD_ORDER)
        .dropna(how="all")
    )
    runtime = (
        runtime_summary.set_index("method_name")
        .reindex(METHOD_ORDER)
        .dropna(how="all")
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3))
    labels = [METHOD_LABELS[name] for name in quality.index]
    axes[0].barh(
        labels[::-1],
        quality["spearman_mean"].to_numpy()[::-1],
        color="#2563eb",
    )
    axes[0].set_xlabel("Macro mean Spearman")
    axes[0].set_title("Quality after each complete pipeline")
    axes[0].grid(axis="x", alpha=0.25)

    runtime_labels = [METHOD_LABELS[name] for name in runtime.index]
    axes[1].barh(
        runtime_labels[::-1],
        runtime["warm_total_seconds"].to_numpy()[::-1],
        color="#f59e0b",
        label="warm: raw FASTA → weights",
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Total wall time for 180 families, seconds (log)")
    axes[1].set_title("End-to-end time with no cached representations")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
