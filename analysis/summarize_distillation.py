from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.distillation import (
    DISTILLED_METHOD,
    PCA_CONTROL_METHOD,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    bootstrap_mean_ci,
    json_default,
    paired_bootstrap,
)
from analysis.summarize_amplify_comparison import (
    ESMC_FULL,
    SA_AMPLIFY_FULL,
)
from analysis.summarize_esm2_150m_partial import CLUSTERING_METHOD


DISPLAY_NAMES = {
    CLUSTERING_METHOD: "Clustering + MAFFT",
    SA_AMPLIFY_FULL: "SaAMPLIFY-120M",
    DISTILLED_METHOD: "SaAMPLIFY + ESM-C distillation",
    PCA_CONTROL_METHOD: "SaAMPLIFY + centered PCA geometry",
    ESMC_FULL: "ESM-C 300M",
}
METHOD_ORDER = [
    CLUSTERING_METHOD,
    SA_AMPLIFY_FULL,
    DISTILLED_METHOD,
    PCA_CONTROL_METHOD,
    ESMC_FULL,
]


def assert_identical_folds(
    reference: pd.DataFrame,
    other: pd.DataFrame,
) -> None:
    columns = ["outer_fold", "FAM", "ANO", "size_bin", "role"]
    pd.testing.assert_frame_equal(
        reference[columns].reset_index(drop=True),
        other[columns].reset_index(drop=True),
        check_dtype=False,
    )


def candidate_runtime_record(
    method_name: str,
    sa_runtime: pd.Series,
    downstream: pd.DataFrame,
) -> dict:
    selected = downstream[downstream["method_name"].eq(method_name)]
    if selected["FAM"].nunique() != int(sa_runtime["n_families"]):
        raise AssertionError("Candidate runtime does not cover every family")
    downstream_seconds = float(selected["downstream_seconds"].sum())
    total = (
        float(sa_runtime["embedding_seconds"])
        + float(sa_runtime["fasta_read_seconds"])
        + downstream_seconds
    )
    return {
        "method_name": method_name,
        "n_families": int(sa_runtime["n_families"]),
        "n_sequences": int(sa_runtime["n_sequences"]),
        "n_residues": int(sa_runtime["n_residues"]),
        "embedding_seconds": float(sa_runtime["embedding_seconds"]),
        "downstream_seconds": downstream_seconds,
        "fasta_read_seconds": float(sa_runtime["fasta_read_seconds"]),
        "warm_raw_fasta_to_weights_seconds": total,
        "model_load_seconds": float(sa_runtime["model_load_seconds"]),
        "timing_type": (
            "direct SaAMPLIFY MPS embeddings plus separately measured CPU "
            "native geometry, adapter/PCA, added geometry and predictor"
        ),
    }


def _quality_ci(evaluation: pd.DataFrame) -> pd.DataFrame:
    records = []
    for method_name, part in evaluation.groupby("method_name"):
        mean, low, high = bootstrap_mean_ci(
            part["spearman"].to_numpy(),
            n_boot=4000,
            seed=42,
        )
        records.append(
            {
                "method_name": method_name,
                "metric": "spearman",
                "mean": mean,
                "ci_2.5": low,
                "ci_97.5": high,
            }
        )
    return pd.DataFrame(records)


def _paired_comparisons(evaluation: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        (DISTILLED_METHOD, SA_AMPLIFY_FULL),
        (PCA_CONTROL_METHOD, SA_AMPLIFY_FULL),
        (DISTILLED_METHOD, PCA_CONTROL_METHOD),
        (DISTILLED_METHOD, ESMC_FULL),
        (PCA_CONTROL_METHOD, ESMC_FULL),
        (PCA_CONTROL_METHOD, CLUSTERING_METHOD),
    ]
    records = []
    for first, second in pairs:
        for metric in METRIC_NAMES:
            records.append(
                paired_bootstrap(
                    evaluation,
                    first,
                    second,
                    metric=metric,
                    n_boot=4000,
                    seed=42,
                )
            )
    return pd.DataFrame(records)


def _save_plot(
    evaluation: pd.DataFrame,
    runtime: pd.DataFrame,
    output_path: Path,
) -> None:
    quality = aggregate_evaluation(evaluation).set_index(
        "method_name"
    ).reindex(METHOD_ORDER)
    timing = runtime.set_index("method_name").reindex(METHOD_ORDER)
    wide = evaluation.pivot(
        index="FAM",
        columns="method_name",
        values="spearman",
    )
    distilled_delta = wide[DISTILLED_METHOD] - wide[SA_AMPLIFY_FULL]
    control_delta = wide[PCA_CONTROL_METHOD] - wide[SA_AMPLIFY_FULL]

    figure, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    colors = ["#f59e0b", "#0f766e", "#7c3aed", "#0891b2", "#2563eb"]
    labels = [DISPLAY_NAMES[method] for method in METHOD_ORDER]
    axes[0].barh(labels, quality["spearman_mean"], color=colors)
    axes[0].set_xlabel("Средний Spearman по семействам")
    axes[0].set_title("Качество: одинаковый nested grouped CV")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(
        labels,
        timing["warm_raw_fasta_to_weights_seconds"],
        color=colors,
    )
    axes[1].set_xlabel("Секунды")
    axes[1].set_title("Сырые FASTA → веса, 80 семейств")
    axes[1].grid(axis="x", alpha=0.25)

    bins = np.linspace(
        min(distilled_delta.min(), control_delta.min()),
        max(distilled_delta.max(), control_delta.max()),
        20,
    )
    axes[2].hist(
        distilled_delta,
        bins=bins,
        alpha=0.60,
        color="#7c3aed",
        label="Distillation − SaAMPLIFY",
    )
    axes[2].hist(
        control_delta,
        bins=bins,
        alpha=0.60,
        color="#0891b2",
        label="PCA control − SaAMPLIFY",
    )
    axes[2].axvline(0, color="black", linewidth=1)
    axes[2].set_xlabel("Разница Spearman по семейству")
    axes[2].set_ylabel("Семейства")
    axes[2].set_title("Что дало улучшение")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    distillation_root: str | Path,
    comparison_root: str | Path,
    output_dir: str | Path,
) -> dict:
    distillation_root = Path(distillation_root)
    comparison_root = Path(comparison_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_folds = pd.read_csv(
        comparison_root / "verified_family_folds.csv"
    )
    distillation_folds = pd.read_csv(
        distillation_root / "nested_cv_family_folds.csv"
    )
    assert_identical_folds(reference_folds, distillation_folds)

    baseline_evaluation = pd.read_csv(
        comparison_root / "per_family_metrics.csv"
    )
    baseline_evaluation = baseline_evaluation[
        baseline_evaluation["method_name"].isin(
            [CLUSTERING_METHOD, SA_AMPLIFY_FULL, ESMC_FULL]
        )
    ]
    new_evaluation = pd.read_csv(
        distillation_root / "nested_cv_outer_per_family.csv"
    )
    evaluation = pd.concat(
        [baseline_evaluation, new_evaluation],
        ignore_index=True,
        sort=False,
    )
    counts = evaluation.groupby("method_name")["FAM"].nunique()
    if not counts.reindex(METHOD_ORDER).eq(80).all():
        raise AssertionError("Every comparison method must cover 80 families")

    quality = aggregate_evaluation(evaluation)
    quality_ci = _quality_ci(evaluation)
    comparisons = _paired_comparisons(evaluation)

    baseline_runtime = pd.read_csv(
        comparison_root / "runtime_summary.csv"
    )
    downstream = pd.read_csv(
        distillation_root / "deployment_runtime_by_family.csv"
    )
    sa_runtime = baseline_runtime[
        baseline_runtime["method_name"].eq(SA_AMPLIFY_FULL)
    ].iloc[0]
    new_runtime = pd.DataFrame(
        [
            candidate_runtime_record(
                DISTILLED_METHOD,
                sa_runtime,
                downstream,
            ),
            candidate_runtime_record(
                PCA_CONTROL_METHOD,
                sa_runtime,
                downstream,
            ),
        ]
    )
    runtime = pd.concat(
        [
            baseline_runtime[
                baseline_runtime["method_name"].isin(
                    [CLUSTERING_METHOD, SA_AMPLIFY_FULL, ESMC_FULL]
                )
            ],
            new_runtime,
        ],
        ignore_index=True,
        sort=False,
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

    diagnostics = pd.read_csv(
        distillation_root / "nested_cv_adapter_diagnostics.csv"
    )
    diagnostic_summary = (
        diagnostics.groupby("method_name")[
            ["cosine_spearman", "euclidean_spearman"]
        ]
        .mean()
        .reset_index()
    )
    selected = pd.read_csv(
        distillation_root / "nested_cv_selected_configuration.csv"
    )

    primary_pairs = {}
    for key, first, second in [
        ("distilled_vs_sa", DISTILLED_METHOD, SA_AMPLIFY_FULL),
        ("control_vs_sa", PCA_CONTROL_METHOD, SA_AMPLIFY_FULL),
        ("distilled_vs_control", DISTILLED_METHOD, PCA_CONTROL_METHOD),
        ("control_vs_esmc", PCA_CONTROL_METHOD, ESMC_FULL),
    ]:
        primary_pairs[key] = comparisons[
            comparisons["first"].eq(first)
            & comparisons["second"].eq(second)
            & comparisons["metric"].eq("spearman")
        ].iloc[0].to_dict()
    interpretation = {
        "identical_folds_verified": True,
        "n_families": 80,
        "student_plm_frozen": True,
        "teacher_required_at_inference": False,
        "external_test_was_used": False,
        "old_validation_was_used": False,
        "outer_test_teacher_used_only_for_posthoc_fidelity": True,
        "primary_paired_spearman": primary_pairs,
        "adapter_geometry_fidelity": diagnostic_summary.to_dict(
            orient="records"
        ),
        "conclusion": (
            "Teacher distillation improves over the original SaAMPLIFY "
            "pipeline, but the matched student-PCA control improves more. "
            "The gain therefore comes primarily from centered latent "
            "geometry, not transferred ESM-C knowledge."
        ),
    }

    evaluation.to_csv(output_dir / "per_family_metrics.csv", index=False)
    quality.to_csv(output_dir / "quality_summary.csv", index=False)
    quality_ci.to_csv(
        output_dir / "quality_spearman_ci.csv",
        index=False,
    )
    comparisons.to_csv(
        output_dir / "paired_comparisons.csv",
        index=False,
    )
    runtime.to_csv(output_dir / "runtime_summary.csv", index=False)
    diagnostic_summary.to_csv(
        output_dir / "geometry_fidelity_summary.csv",
        index=False,
    )
    selected.to_csv(
        output_dir / "selected_configuration.csv",
        index=False,
    )
    reference_folds.to_csv(
        output_dir / "verified_family_folds.csv",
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
        evaluation,
        runtime,
        output_dir / "distillation_comparison_80.png",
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
    parser.add_argument("--distillation-root", type=Path, required=True)
    parser.add_argument("--comparison-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(
        args.distillation_root,
        args.comparison_root,
        args.output,
    )
    print(result["quality"].to_string(index=False))
    print(result["runtime"].to_string(index=False))


if __name__ == "__main__":
    main()
