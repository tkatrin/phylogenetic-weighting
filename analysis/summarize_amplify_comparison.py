from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.classical_comparison import benchmark_full_geometry
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    bootstrap_mean_ci,
    json_default,
    paired_bootstrap,
)
from analysis.summarize_esm2_150m_partial import (
    CLUSTERING_METHOD,
    partial_clustering_evaluation,
)


AMPLIFY_FULL = "amplify_120m_full_geometry"
SA_AMPLIFY_FULL = "sa_amplify_120m_full_geometry"
ESMC_FULL = "esmc_300m_full_geometry"
AMPLIFY_PCA = "amplify_120m_pca_density"
SA_AMPLIFY_PCA = "sa_amplify_120m_pca_density"

DISPLAY_NAMES = {
    CLUSTERING_METHOD: "Clustering + MAFFT",
    AMPLIFY_FULL: "AMPLIFY-120M",
    SA_AMPLIFY_FULL: "SaAMPLIFY-120M",
    ESMC_FULL: "ESM-C 300M",
    AMPLIFY_PCA: "AMPLIFY-120M: PCA + density",
    SA_AMPLIFY_PCA: "SaAMPLIFY-120M: PCA + density",
}


def _load_nested(
    root: str | Path,
    full_name: str,
    pca_name: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    nested_dir = root / "evaluation" / "nested_cv"
    folds = pd.read_csv(nested_dir / "nested_cv_family_folds.csv")
    evaluation = pd.read_csv(nested_dir / "nested_cv_outer_per_family.csv")
    parts = []
    full = evaluation[
        evaluation["method_name"].eq("nested_full_geometry")
    ].copy()
    full["method_name"] = full_name
    parts.append(full)
    if pca_name is not None:
        pca = evaluation[
            evaluation["method_name"].eq("nested_pca_density")
        ].copy()
        pca["method_name"] = pca_name
        parts.append(pca)
    return pd.concat(parts, ignore_index=True), folds


def _assert_identical_folds(reference: pd.DataFrame, other: pd.DataFrame) -> None:
    columns = ["outer_fold", "FAM", "role", "size_bin"]
    pd.testing.assert_frame_equal(
        reference[columns].reset_index(drop=True),
        other[columns].reset_index(drop=True),
        check_dtype=False,
    )


def _benchmark_downstream(
    rows: pd.DataFrame,
    model_root: Path,
    embedding_dir: Path,
) -> pd.DataFrame:
    fold = model_root / "evaluation" / "nested_cv" / "fold_0"
    return benchmark_full_geometry(
        rows,
        embedding_dir,
        fold / "nested_full_geometry.pt",
        fold / "outer_probe" / "embedding_distance_probe.npz",
    )


def _candidate_runtime(
    method_name: str,
    root: Path,
    downstream: pd.DataFrame,
) -> dict:
    summary = json.loads(
        (root / "embedding_runtime_summary.json").read_text()
    )
    runtime = pd.read_csv(root / "embedding_runtime_by_family.csv")
    embedding_seconds = float(runtime["embedding_seconds"].sum())
    fasta_seconds = float(runtime["fasta_read_seconds"].sum())
    downstream_seconds = float(downstream["downstream_seconds"].sum())
    warm_total = embedding_seconds + fasta_seconds + downstream_seconds
    return {
        "method_name": method_name,
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "embedding_seconds": embedding_seconds,
        "downstream_seconds": downstream_seconds,
        "fasta_read_seconds": fasta_seconds,
        "warm_raw_fasta_to_weights_seconds": warm_total,
        "model_load_seconds": float(
            summary["model_and_tokenizer_load_seconds"]
        ),
        "timing_type": (
            "direct MPS embedding extraction plus separately measured "
            "CPU geometry/predictor"
        ),
    }


def _esmc_runtime(
    rows: pd.DataFrame,
    runtime_path: Path,
    summary_path: Path,
    downstream: pd.DataFrame,
) -> dict:
    family_ids = set(rows["FAM"])
    runtime = pd.read_csv(runtime_path)
    runtime = runtime[runtime["FAM"].isin(family_ids)]
    if set(runtime["FAM"]) != family_ids:
        raise AssertionError("ESM-C runtime does not cover selected families")
    summary = json.loads(summary_path.read_text())
    embedding_seconds = float(runtime["embedding_seconds"].sum())
    fasta_seconds = float(runtime["fasta_read_seconds"].sum())
    downstream_seconds = float(downstream["downstream_seconds"].sum())
    return {
        "method_name": ESMC_FULL,
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "embedding_seconds": embedding_seconds,
        "downstream_seconds": downstream_seconds,
        "fasta_read_seconds": fasta_seconds,
        "warm_raw_fasta_to_weights_seconds": (
            embedding_seconds + fasta_seconds + downstream_seconds
        ),
        "model_load_seconds": float(summary["esmc_model_load_seconds"]),
        "timing_type": (
            "prior direct MPS embedding extraction plus separately measured "
            "CPU geometry/predictor"
        ),
    }


def _clustering_runtime(
    rows: pd.DataFrame,
    classical_runtime_path: Path,
) -> dict:
    family_ids = set(rows["FAM"])
    runtime = pd.read_csv(classical_runtime_path)
    runtime = runtime[runtime["FAM"].isin(family_ids)]
    seconds = float(
        runtime[
            "clustering_end_to_end_nested_threshold_seconds"
        ].sum()
    )
    return {
        "method_name": CLUSTERING_METHOD,
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "embedding_seconds": np.nan,
        "downstream_seconds": np.nan,
        "fasta_read_seconds": float(runtime["fasta_read_seconds"].sum()),
        "warm_raw_fasta_to_weights_seconds": seconds,
        "model_load_seconds": 0.0,
        "timing_type": "prior direct raw FASTA end-to-end measurement",
    }


def _save_plot(
    evaluation: pd.DataFrame,
    runtime: pd.DataFrame,
    output_path: Path,
) -> None:
    order = [
        CLUSTERING_METHOD,
        AMPLIFY_FULL,
        SA_AMPLIFY_FULL,
        ESMC_FULL,
    ]
    quality = aggregate_evaluation(evaluation).set_index(
        "method_name"
    ).reindex(order)
    runtime_plot = runtime.set_index("method_name").reindex(order)
    wide = evaluation.pivot(
        index="FAM",
        columns="method_name",
        values="spearman",
    )
    differences = wide[SA_AMPLIFY_FULL] - wide[ESMC_FULL]

    figure, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    colors = ["#f59e0b", "#64748b", "#0f766e", "#2563eb"]
    axes[0].barh(
        [DISPLAY_NAMES[name] for name in order],
        quality["spearman_mean"],
        color=colors,
    )
    axes[0].set_xlabel("Средний Spearman по семействам")
    axes[0].set_title("Качество: одинаковый nested grouped CV")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(
        [DISPLAY_NAMES[name] for name in order],
        runtime_plot["warm_raw_fasta_to_weights_seconds"],
        color=colors,
    )
    axes[1].set_xlabel("Секунды")
    axes[1].set_title("Сырые FASTA → веса, 80 семейств")
    axes[1].grid(axis="x", alpha=0.25)

    axes[2].hist(
        differences.dropna(),
        bins=min(20, differences.notna().sum()),
        color="#0f766e",
        alpha=0.85,
    )
    axes[2].axvline(0, color="black", linewidth=1)
    axes[2].axvline(
        differences.mean(),
        color="#dc2626",
        linewidth=1.5,
    )
    axes[2].set_xlabel("SaAMPLIFY − ESM-C: Spearman по семейству")
    axes[2].set_ylabel("Семейства")
    axes[2].set_title("Парные различия на outer-test")
    axes[2].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    rows: pd.DataFrame,
    amplify_root: str | Path,
    sa_amplify_root: str | Path,
    esmc_root: str | Path,
    esmc_embedding_dir: str | Path,
    end_to_end_root: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame | dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    amplify_root = Path(amplify_root)
    sa_amplify_root = Path(sa_amplify_root)
    esmc_root = Path(esmc_root)
    esmc_embedding_dir = Path(esmc_embedding_dir)
    end_to_end_root = Path(end_to_end_root)

    amplify, folds = _load_nested(
        amplify_root,
        AMPLIFY_FULL,
        AMPLIFY_PCA,
    )
    sa_amplify, sa_folds = _load_nested(
        sa_amplify_root,
        SA_AMPLIFY_FULL,
        SA_AMPLIFY_PCA,
    )
    esmc, esmc_folds = _load_nested(esmc_root, ESMC_FULL)
    _assert_identical_folds(folds, sa_folds)
    _assert_identical_folds(folds, esmc_folds)

    candidates = pd.read_csv(
        end_to_end_root / "clustering_candidate_per_family.csv"
    )
    candidates = candidates[candidates["FAM"].isin(set(rows["FAM"]))]
    clustering, selected, selection_scores = partial_clustering_evaluation(
        candidates,
        folds,
    )
    evaluation = pd.concat(
        [clustering, amplify, sa_amplify, esmc],
        ignore_index=True,
        sort=False,
    )
    quality = aggregate_evaluation(evaluation)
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

    pairs = [
        (AMPLIFY_FULL, ESMC_FULL),
        (SA_AMPLIFY_FULL, ESMC_FULL),
        (SA_AMPLIFY_FULL, AMPLIFY_FULL),
        (AMPLIFY_FULL, CLUSTERING_METHOD),
        (SA_AMPLIFY_FULL, CLUSTERING_METHOD),
        (AMPLIFY_FULL, AMPLIFY_PCA),
        (SA_AMPLIFY_FULL, SA_AMPLIFY_PCA),
    ]
    comparison_rows = []
    for first, second in pairs:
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

    downstream = {}
    model_inputs = {
        AMPLIFY_FULL: (
            amplify_root,
            amplify_root / "embeddings",
        ),
        SA_AMPLIFY_FULL: (
            sa_amplify_root,
            sa_amplify_root / "embeddings",
        ),
        ESMC_FULL: (
            esmc_root,
            esmc_embedding_dir,
        ),
    }
    for method_name, (root, embedding_dir) in model_inputs.items():
        measured = _benchmark_downstream(rows, root, embedding_dir)
        measured["method_name"] = method_name
        downstream[method_name] = measured
    downstream_frame = pd.concat(downstream.values(), ignore_index=True)

    runtime = pd.DataFrame(
        [
            _clustering_runtime(
                rows,
                end_to_end_root / "classical_runtime_raw.csv",
            ),
            _candidate_runtime(
                AMPLIFY_FULL,
                amplify_root,
                downstream[AMPLIFY_FULL],
            ),
            _candidate_runtime(
                SA_AMPLIFY_FULL,
                sa_amplify_root,
                downstream[SA_AMPLIFY_FULL],
            ),
            _esmc_runtime(
                rows,
                end_to_end_root / "full_geometry_runtime_by_family.csv",
                end_to_end_root / "full_geometry_runtime_summary.json",
                downstream[ESMC_FULL],
            ),
        ]
    )
    esmc_seconds = float(
        runtime.loc[
            runtime["method_name"].eq(ESMC_FULL),
            "warm_raw_fasta_to_weights_seconds",
        ].iloc[0]
    )
    clustering_seconds = float(
        runtime.loc[
            runtime["method_name"].eq(CLUSTERING_METHOD),
            "warm_raw_fasta_to_weights_seconds",
        ].iloc[0]
    )
    runtime["speedup_vs_esmc"] = (
        esmc_seconds / runtime["warm_raw_fasta_to_weights_seconds"]
    )
    runtime["relative_to_clustering"] = (
        runtime["warm_raw_fasta_to_weights_seconds"]
        / clustering_seconds
    )
    runtime["residues_per_embedding_second"] = (
        runtime["n_residues"] / runtime["embedding_seconds"]
    )

    primary = comparisons[
        comparisons["first"].eq(SA_AMPLIFY_FULL)
        & comparisons["second"].eq(ESMC_FULL)
        & comparisons["metric"].eq("spearman")
    ].iloc[0]
    interpretation = {
        "population": "first 80 original-train families",
        "n_sequences": int(len(rows)),
        "n_residues": int(
            pd.read_csv(
                amplify_root / "embedding_runtime_by_family.csv"
            )["raw_residues"].sum()
        ),
        "outer_folds": 5,
        "identical_folds_verified": True,
        "plms_frozen": True,
        "predictor_and_all_transforms_refit_per_backbone_and_outer_fold": True,
        "old_predictor_reused": False,
        "test_was_used": False,
        "old_validation_was_used": False,
        "sa_amplify_vs_esmc_spearman": primary.to_dict(),
        "timing_warning": (
            "PLM embedding times are direct MPS measurements. Candidate "
            "FASTA-to-weights totals add a separately measured CPU "
            "geometry/predictor stage; installation, download and training "
            "are excluded."
        ),
    }

    quality.to_csv(output_dir / "quality_summary.csv", index=False)
    quality_ci.to_csv(output_dir / "quality_spearman_ci.csv", index=False)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    evaluation.to_csv(output_dir / "per_family_metrics.csv", index=False)
    runtime.to_csv(output_dir / "runtime_summary.csv", index=False)
    downstream_frame.to_csv(
        output_dir / "downstream_runtime_by_family.csv",
        index=False,
    )
    folds.to_csv(output_dir / "verified_family_folds.csv", index=False)
    selected.to_csv(
        output_dir / "clustering_selected_threshold_by_fold.csv",
        index=False,
    )
    selection_scores.to_csv(
        output_dir / "clustering_inner_threshold_scores.csv",
        index=False,
    )
    (output_dir / "interpretation.json").write_text(
        json.dumps(
            interpretation,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )
    )
    _save_plot(
        evaluation[
            evaluation["method_name"].isin(
                [
                    CLUSTERING_METHOD,
                    AMPLIFY_FULL,
                    SA_AMPLIFY_FULL,
                    ESMC_FULL,
                ]
            )
        ],
        runtime,
        output_dir / "amplify_comparison_80.png",
    )
    return {
        "quality": quality,
        "quality_ci": quality_ci,
        "comparisons": comparisons,
        "runtime": runtime,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--comparison-root", type=Path, required=True)
    parser.add_argument("--esmc-embedding-dir", type=Path, required=True)
    parser.add_argument("--end-to-end-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-families", type=int, default=80)
    args = parser.parse_args()

    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    families = rows["FAM"].drop_duplicates().iloc[: args.limit_families]
    rows = rows[rows["FAM"].isin(families)].reset_index(drop=True)
    result = summarize(
        rows,
        args.comparison_root / "amplify_120m",
        args.comparison_root / "sa_amplify_120m",
        args.comparison_root / "esmc_300m",
        args.esmc_embedding_dir,
        args.end_to_end_root,
        args.output,
    )
    print(result["quality"].to_string(index=False))
    print(result["runtime"].to_string(index=False))


if __name__ == "__main__":
    main()
