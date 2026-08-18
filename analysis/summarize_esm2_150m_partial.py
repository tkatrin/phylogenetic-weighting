from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.classical_comparison import (
    benchmark_full_geometry,
    select_nested_clustering_thresholds,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    bootstrap_mean_ci,
    json_default,
    paired_bootstrap,
)


ESM2_METHOD = "esm2_150m_full_geometry"
PCA_METHOD = "esm2_150m_pca_density"
CLUSTERING_METHOD = "clustering_end_to_end_nested_threshold"


def partial_clustering_evaluation(
    candidate_evaluation: pd.DataFrame,
    folds: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected, selection_scores = select_nested_clustering_thresholds(
        candidate_evaluation,
        folds,
    )
    parts = []
    for row in selected.itertuples(index=False):
        outer_families = set(
            folds.loc[
                folds["outer_fold"].eq(row.outer_fold)
                & folds["role"].eq("outer_test"),
                "FAM",
            ]
        )
        part = candidate_evaluation[
            candidate_evaluation["FAM"].isin(outer_families)
            & np.isclose(
                candidate_evaluation["threshold"],
                row.selected_threshold,
            )
        ].copy()
        part["outer_fold"] = row.outer_fold
        part["method_name"] = CLUSTERING_METHOD
        parts.append(part)
    evaluation = pd.concat(parts, ignore_index=True)
    if (
        evaluation["FAM"].nunique()
        != folds.loc[folds["role"].eq("outer_test"), "FAM"].nunique()
    ):
        raise AssertionError("Partial clustering did not cover every family")
    return evaluation, selected, selection_scores


def save_plot(
    evaluation: pd.DataFrame,
    runtime: pd.DataFrame,
    output_path: str | Path,
) -> None:
    order = [CLUSTERING_METHOD, PCA_METHOD, ESM2_METHOD]
    labels = {
        CLUSTERING_METHOD: "Clustering + MAFFT",
        PCA_METHOD: "ESM-2 150M: PCA + density",
        ESM2_METHOD: "ESM-2 150M: full geometry",
    }
    quality = aggregate_evaluation(evaluation).set_index(
        "method_name"
    ).reindex(order)
    wide = evaluation.pivot(
        index="FAM",
        columns="method_name",
        values="spearman",
    )
    difference = (
        wide[ESM2_METHOD] - wide[CLUSTERING_METHOD]
    ).dropna()
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    colors = ["#f59e0b", "#64748b", "#16a34a"]
    axes[0].barh(
        [labels[name] for name in order],
        quality["spearman_mean"],
        color=colors,
    )
    axes[0].set_xlabel("Macro mean Spearman")
    axes[0].set_title("Preliminary quality on the same 80 families")
    axes[0].grid(axis="x", alpha=0.25)

    runtime_order = [CLUSTERING_METHOD, ESM2_METHOD]
    runtime_plot = runtime.set_index("method_name").reindex(runtime_order)
    axes[1].barh(
        [labels[name] for name in runtime_order],
        runtime_plot["warm_total_seconds"],
        color=["#f59e0b", "#16a34a"],
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Raw FASTA → weights, seconds (log)")
    axes[1].set_title("Measured/estimated time for these 80 families")
    axes[1].grid(axis="x", alpha=0.25)

    bins = (
        1
        if float(np.ptp(difference.to_numpy())) < 1e-12
        else min(20, len(difference))
    )
    axes[2].hist(difference, bins=bins, color="#16a34a", alpha=0.85)
    axes[2].axvline(0, color="black", linewidth=1)
    axes[2].axvline(
        difference.mean(),
        color="#dc2626",
        linewidth=1.5,
    )
    axes[2].set_xlabel("ESM-2 full geometry minus clustering Spearman")
    axes[2].set_ylabel("Families")
    axes[2].set_title("Paired family differences")
    axes[2].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--partial-root", type=Path, required=True)
    parser.add_argument("--end-to-end-root", type=Path, required=True)
    parser.add_argument("--embedding-seconds", type=float, required=True)
    parser.add_argument("--limit-families", type=int, default=80)
    args = parser.parse_args()
    output_dir = args.partial_root / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = pd.read_csv(args.rows)
    rows = all_rows[all_rows["split"].eq("train")].reset_index(drop=True)
    family_order = (
        rows["FAM"].drop_duplicates().iloc[: args.limit_families].tolist()
    )
    rows = rows[rows["FAM"].isin(family_order)].reset_index(drop=True)
    folds = pd.read_csv(
        args.partial_root / "nested_cv" / "nested_cv_family_folds.csv"
    )
    expected_families = set(family_order)
    if set(folds["FAM"]) != expected_families:
        raise AssertionError("Partial rows and nested folds differ")

    nested = pd.read_csv(
        args.partial_root
        / "nested_cv"
        / "nested_cv_outer_per_family.csv"
    )
    full = nested[nested["method_name"].eq("nested_full_geometry")].copy()
    full["method_name"] = ESM2_METHOD
    pca = nested[nested["method_name"].eq("nested_pca_density")].copy()
    pca["method_name"] = PCA_METHOD
    candidates = pd.read_csv(
        args.end_to_end_root / "clustering_candidate_per_family.csv"
    )
    candidates = candidates[candidates["FAM"].isin(expected_families)]
    clustering, selected, selection_scores = (
        partial_clustering_evaluation(candidates, folds)
    )
    evaluation = pd.concat(
        [clustering, pca, full],
        ignore_index=True,
        sort=False,
    )
    quality = aggregate_evaluation(evaluation)

    comparison_rows = []
    for second in (CLUSTERING_METHOD, PCA_METHOD):
        for metric in METRIC_NAMES:
            comparison_rows.append(
                paired_bootstrap(
                    evaluation,
                    ESM2_METHOD,
                    second,
                    metric=metric,
                    n_boot=4000,
                    seed=42,
                )
            )
    comparisons = pd.DataFrame(comparison_rows)
    quality_ci_rows = []
    for method_name, part in evaluation.groupby("method_name"):
        mean, low, high = bootstrap_mean_ci(
            part["spearman"].to_numpy(),
            n_boot=4000,
            seed=42,
        )
        quality_ci_rows.append(
            {
                "method_name": method_name,
                "metric": "spearman",
                "mean": mean,
                "ci_2.5": low,
                "ci_97.5": high,
            }
        )
    quality_ci = pd.DataFrame(quality_ci_rows)

    downstream = benchmark_full_geometry(
        rows,
        args.embedding_dir,
        (
            args.partial_root
            / "nested_cv"
            / "fold_0"
            / "nested_full_geometry.pt"
        ),
        (
            args.partial_root
            / "nested_cv"
            / "fold_0"
            / "outer_probe"
            / "embedding_distance_probe.npz"
        ),
    )
    classical_runtime = pd.read_csv(
        args.end_to_end_root / "classical_runtime_raw.csv"
    )
    classical_runtime = classical_runtime[
        classical_runtime["FAM"].isin(expected_families)
    ]
    clustering_seconds = float(
        classical_runtime[
            "clustering_end_to_end_nested_threshold_seconds"
        ].sum()
    )
    fasta_read_seconds = float(
        classical_runtime["fasta_read_seconds"].sum()
    )
    downstream_seconds = float(downstream["downstream_seconds"].sum())
    esm2_total_seconds = (
        args.embedding_seconds + fasta_read_seconds + downstream_seconds
    )
    runtime = pd.DataFrame(
        [
            {
                "method_name": CLUSTERING_METHOD,
                "n_families": len(family_order),
                "warm_total_seconds": clustering_seconds,
                "embedding_seconds": np.nan,
                "downstream_seconds": np.nan,
                "timing_type": "direct prior end-to-end measurement",
            },
            {
                "method_name": ESM2_METHOD,
                "n_families": len(family_order),
                "warm_total_seconds": esm2_total_seconds,
                "embedding_seconds": args.embedding_seconds,
                "downstream_seconds": downstream_seconds,
                "timing_type": (
                    "stage-summed estimate: directly measured ESM-2 "
                    "embedding compute + cached-embedding downstream benchmark"
                ),
            },
        ]
    )
    runtime["relative_to_clustering"] = (
        runtime["warm_total_seconds"] / clustering_seconds
    )

    selected.to_csv(output_dir / "selected_threshold_by_fold.csv", index=False)
    selection_scores.to_csv(
        output_dir / "inner_validation_threshold_scores.csv",
        index=False,
    )
    evaluation.to_csv(output_dir / "per_family_metrics.csv", index=False)
    quality.to_csv(output_dir / "quality_summary.csv", index=False)
    quality_ci.to_csv(output_dir / "quality_spearman_ci.csv", index=False)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    downstream.to_csv(
        output_dir / "esm2_downstream_runtime_by_family.csv",
        index=False,
    )
    runtime.to_csv(output_dir / "runtime_summary.csv", index=False)
    save_plot(
        evaluation,
        runtime,
        output_dir / "esm2_150m_partial80_vs_clustering.png",
    )
    metadata = {
        "status": "preliminary partial estimate",
        "selection": (
            "first 80 families in the original train-table order; not a "
            "random or prespecified representative sample"
        ),
        "quality_protocol": (
            "five-fold nested grouped CV rebuilt within these 80 families"
        ),
        "clustering_threshold_protocol": (
            "selected independently on each partial fold's inner-validation "
            "families"
        ),
        "common_quality_families": len(family_order),
        "external_test_used": False,
        "old_validation_used": False,
        "embedding_compute_seconds_from_interrupted_run": (
            args.embedding_seconds
        ),
        "extra_computed_but_excluded_families": 4,
        "runtime_warning": (
            "ESM-2 total is a stage-summed estimate, not a second direct "
            "raw-FASTA-to-weights pass."
        ),
        "sample_warning": (
            "Confidence intervals quantify family variability inside this "
            "convenience subset; they do not correct subset-selection bias."
        ),
    }
    (output_dir / "interpretation.json").write_text(
        json.dumps(metadata, indent=2, default=json_default)
    )
    print(quality.to_string(index=False))
    print(quality_ci.to_string(index=False))
    print(comparisons.to_string(index=False))
    print(runtime.to_string(index=False))


if __name__ == "__main__":
    main()
