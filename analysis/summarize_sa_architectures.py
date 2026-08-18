from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.distillation import PCA_CONTROL_METHOD
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    bootstrap_mean_ci,
    json_default,
    paired_bootstrap,
)
from analysis.set_architectures import (
    ARCHITECTURE_SPECS,
    ATTENTION_METHOD,
    CONTEXTUAL_METHOD,
    GATED_METHOD,
    SELECTED_METHOD,
)
from analysis.summarize_amplify_comparison import (
    ESMC_FULL,
    SA_AMPLIFY_FULL,
)
from analysis.summarize_distillation import candidate_runtime_record
from analysis.summarize_esm2_150m_partial import CLUSTERING_METHOD


DISPLAY_NAMES = {
    CLUSTERING_METHOD: "Clustering + MAFFT",
    SA_AMPLIFY_FULL: "SaAMPLIFY: original MLP",
    PCA_CONTROL_METHOD: "Centered PCA: independent MLP",
    CONTEXTUAL_METHOD: "Centered PCA: contextual DeepSets",
    GATED_METHOD: "Centered PCA: gated DeepSets",
    ATTENTION_METHOD: "Centered PCA: induced attention",
    SELECTED_METHOD: "Inner-selected architecture",
    ESMC_FULL: "ESM-C 300M",
}
ARCHITECTURE_METHODS = [
    PCA_CONTROL_METHOD,
    CONTEXTUAL_METHOD,
    GATED_METHOD,
    ATTENTION_METHOD,
    SELECTED_METHOD,
]
PLOT_METHODS = [
    CLUSTERING_METHOD,
    SA_AMPLIFY_FULL,
    PCA_CONTROL_METHOD,
    CONTEXTUAL_METHOD,
    GATED_METHOD,
    ATTENTION_METHOD,
    SELECTED_METHOD,
    ESMC_FULL,
]


def choose_architecture_on_inner(
    architecture_selected: pd.DataFrame,
    independent_selected: pd.DataFrame,
) -> pd.DataFrame:
    independent = independent_selected[
        independent_selected["method_name"].eq(PCA_CONTROL_METHOD)
    ][
        [
            "outer_fold",
            "method_name",
            "selected_epochs",
            "inner_validation_spearman",
        ]
    ]
    candidates = pd.concat(
        [
            architecture_selected[
                [
                    "outer_fold",
                    "method_name",
                    "selected_epochs",
                    "inner_validation_spearman",
                ]
            ],
            independent,
        ],
        ignore_index=True,
    )
    return (
        candidates.sort_values(
            [
                "outer_fold",
                "inner_validation_spearman",
                "method_name",
            ],
            ascending=[True, False, True],
        )
        .groupby("outer_fold", as_index=False)
        .first()
        .rename(columns={"method_name": "selected_method_name"})
    )


def assemble_selected_evaluation(
    evaluation: pd.DataFrame,
    choices: pd.DataFrame,
) -> pd.DataFrame:
    parts = []
    for choice in choices.itertuples(index=False):
        part = evaluation[
            evaluation["outer_fold"].eq(choice.outer_fold)
            & evaluation["method_name"].eq(
                choice.selected_method_name
            )
        ].copy()
        if part.empty:
            raise ValueError(
                f"Missing evaluation for fold {choice.outer_fold}: "
                f"{choice.selected_method_name}"
            )
        part["selected_architecture"] = choice.selected_method_name
        part["method_name"] = SELECTED_METHOD
        parts.append(part)
    selected = pd.concat(parts, ignore_index=True)
    if (
        selected["outer_fold"].nunique() != len(choices)
        or selected["FAM"].duplicated().any()
    ):
        raise AssertionError(
            "Selected architecture must cover each family exactly once"
        )
    return selected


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
        (CONTEXTUAL_METHOD, PCA_CONTROL_METHOD),
        (GATED_METHOD, PCA_CONTROL_METHOD),
        (ATTENTION_METHOD, PCA_CONTROL_METHOD),
        (SELECTED_METHOD, PCA_CONTROL_METHOD),
        (SELECTED_METHOD, ESMC_FULL),
        (PCA_CONTROL_METHOD, ESMC_FULL),
        (PCA_CONTROL_METHOD, SA_AMPLIFY_FULL),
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


def _selected_runtime_rows(
    deployment_runtime: pd.DataFrame,
    folds: pd.DataFrame,
    choices: pd.DataFrame,
) -> pd.DataFrame:
    fold_by_family = (
        folds[folds["role"].eq("outer_test")]
        .set_index("FAM")["outer_fold"]
    )
    method_by_fold = choices.set_index(
        "outer_fold"
    )["selected_method_name"]
    records = []
    for family_id, fold in fold_by_family.items():
        method_name = method_by_fold.loc[fold]
        part = deployment_runtime[
            deployment_runtime["FAM"].eq(family_id)
            & deployment_runtime["method_name"].eq(method_name)
        ]
        if len(part) != 1:
            raise AssertionError("Missing selected runtime row")
        record = part.iloc[0].to_dict()
        record["source_method_name"] = method_name
        record["method_name"] = SELECTED_METHOD
        records.append(record)
    return pd.DataFrame(records)


def _save_plot(
    evaluation: pd.DataFrame,
    runtime: pd.DataFrame,
    output_path: Path,
) -> None:
    quality = aggregate_evaluation(evaluation).set_index(
        "method_name"
    ).reindex(PLOT_METHODS)
    timing = runtime.set_index("method_name").reindex(PLOT_METHODS)
    wide = evaluation.pivot(
        index="FAM",
        columns="method_name",
        values="spearman",
    )
    deltas = {
        method: wide[method] - wide[PCA_CONTROL_METHOD]
        for method in [
            CONTEXTUAL_METHOD,
            GATED_METHOD,
            ATTENTION_METHOD,
            SELECTED_METHOD,
        ]
    }
    labels = [DISPLAY_NAMES[method] for method in PLOT_METHODS]
    colors = [
        "#f59e0b",
        "#64748b",
        "#0891b2",
        "#0f766e",
        "#16a34a",
        "#7c3aed",
        "#dc2626",
        "#2563eb",
    ]

    figure, axes = plt.subplots(1, 3, figsize=(20, 6.2))
    axes[0].barh(labels, quality["spearman_mean"], color=colors)
    axes[0].set_xlabel("Средний Spearman по семействам")
    axes[0].set_title("Качество архитектур")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(
        labels,
        timing["warm_raw_fasta_to_weights_seconds"],
        color=colors,
    )
    axes[1].set_xlabel("Секунды")
    axes[1].set_title("Сырые FASTA → веса")
    axes[1].grid(axis="x", alpha=0.25)

    positions = np.arange(len(deltas))
    means = [values.mean() for values in deltas.values()]
    errors = [
        [
            value - bootstrap_mean_ci(
                deltas[method].to_numpy(),
                n_boot=4000,
                seed=42,
            )[1]
            for method, value in zip(deltas, means, strict=True)
        ],
        [
            bootstrap_mean_ci(
                deltas[method].to_numpy(),
                n_boot=4000,
                seed=42,
            )[2]
            - value
            for method, value in zip(deltas, means, strict=True)
        ],
    ]
    axes[2].bar(
        positions,
        means,
        yerr=errors,
        capsize=5,
        color=["#0f766e", "#16a34a", "#7c3aed", "#dc2626"],
    )
    axes[2].axhline(0, color="black", linewidth=1)
    axes[2].set_xticks(
        positions,
        ["Context", "Gated", "Attention", "Inner-selected"],
        rotation=20,
        ha="right",
    )
    axes[2].set_ylabel("Δ Spearman к independent MLP")
    axes[2].set_title("Парная разница и 95% CI")
    axes[2].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    architecture_root: str | Path,
    distillation_root: str | Path,
    output_dir: str | Path,
) -> dict:
    architecture_root = Path(architecture_root)
    distillation_root = Path(distillation_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    architecture_folds = pd.read_csv(
        architecture_root / "nested_cv_family_folds.csv"
    )
    reference_folds = pd.read_csv(
        distillation_root / "comparison" / "verified_family_folds.csv"
    )
    pd.testing.assert_frame_equal(
        architecture_folds.reset_index(drop=True),
        reference_folds.reset_index(drop=True),
        check_dtype=False,
    )

    architecture_evaluation = pd.read_csv(
        architecture_root / "nested_cv_outer_per_family.csv"
    )
    prior_evaluation = pd.read_csv(
        distillation_root / "comparison" / "per_family_metrics.csv"
    )
    prior_evaluation = prior_evaluation[
        prior_evaluation["method_name"].isin(
            [
                CLUSTERING_METHOD,
                SA_AMPLIFY_FULL,
                PCA_CONTROL_METHOD,
                ESMC_FULL,
            ]
        )
    ]
    candidate_evaluation = pd.concat(
        [prior_evaluation, architecture_evaluation],
        ignore_index=True,
        sort=False,
    )
    choices = choose_architecture_on_inner(
        pd.read_csv(
            architecture_root / "nested_cv_selected_epochs.csv"
        ),
        pd.read_csv(
            distillation_root
            / "nested_cv_selected_configuration.csv"
        ),
    )
    selected_evaluation = assemble_selected_evaluation(
        candidate_evaluation,
        choices,
    )
    evaluation = pd.concat(
        [candidate_evaluation, selected_evaluation],
        ignore_index=True,
        sort=False,
    )
    counts = evaluation.groupby("method_name")["FAM"].nunique()
    if not counts.reindex(PLOT_METHODS).eq(80).all():
        raise AssertionError("Every plotted method must cover 80 families")

    quality = aggregate_evaluation(evaluation)
    quality_ci = _quality_ci(evaluation)
    comparisons = _paired_comparisons(evaluation)

    prior_runtime = pd.read_csv(
        distillation_root / "comparison" / "runtime_summary.csv"
    )
    prior_runtime = prior_runtime[
        prior_runtime["method_name"].isin(
            [
                CLUSTERING_METHOD,
                SA_AMPLIFY_FULL,
                PCA_CONTROL_METHOD,
                ESMC_FULL,
            ]
        )
    ]
    sa_runtime = prior_runtime[
        prior_runtime["method_name"].eq(SA_AMPLIFY_FULL)
    ].iloc[0]
    deployment_runtime = pd.read_csv(
        architecture_root / "deployment_runtime_by_family.csv"
    )
    independent_deployment_runtime = pd.read_csv(
        distillation_root / "deployment_runtime_by_family.csv"
    )
    independent_deployment_runtime = independent_deployment_runtime[
        independent_deployment_runtime["method_name"].eq(
            PCA_CONTROL_METHOD
        )
    ]
    deployment_runtime = pd.concat(
        [deployment_runtime, independent_deployment_runtime],
        ignore_index=True,
        sort=False,
    )
    new_runtime_records = [
        candidate_runtime_record(
            spec.method_name,
            sa_runtime,
            deployment_runtime,
        )
        for spec in ARCHITECTURE_SPECS
    ]
    selected_runtime_rows = _selected_runtime_rows(
        deployment_runtime,
        reference_folds,
        choices,
    )
    new_runtime_records.append(
        candidate_runtime_record(
            SELECTED_METHOD,
            sa_runtime,
            selected_runtime_rows,
        )
    )
    runtime = pd.concat(
        [prior_runtime, pd.DataFrame(new_runtime_records)],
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

    architecture_details = pd.read_csv(
        architecture_root / "nested_cv_selected_epochs.csv"
    )
    architecture_summary = (
        architecture_details.groupby(
            ["method_name", "architecture_kind"],
            as_index=False,
        )
        .agg(
            parameter_count_median=("parameter_count", "median"),
            parameter_count_min=("parameter_count", "min"),
            parameter_count_max=("parameter_count", "max"),
            selected_epochs_median=("selected_epochs", "median"),
            inner_validation_spearman_mean=(
                "inner_validation_spearman",
                "mean",
            ),
        )
    )
    primary = {}
    for key, first, second in [
        ("context_vs_independent", CONTEXTUAL_METHOD, PCA_CONTROL_METHOD),
        ("gated_vs_independent", GATED_METHOD, PCA_CONTROL_METHOD),
        ("attention_vs_independent", ATTENTION_METHOD, PCA_CONTROL_METHOD),
        ("selected_vs_independent", SELECTED_METHOD, PCA_CONTROL_METHOD),
    ]:
        primary[key] = comparisons[
            comparisons["first"].eq(first)
            & comparisons["second"].eq(second)
            & comparisons["metric"].eq("spearman")
        ].iloc[0].to_dict()
    interpretation = {
        "identical_folds_verified": True,
        "features_fixed_before_architecture_outer_test": True,
        "architecture_choice_used_inner_validation_only": True,
        "external_test_was_used": False,
        "old_validation_was_used": False,
        "teacher_required": False,
        "architecture_choices": choices.to_dict(orient="records"),
        "primary_paired_spearman": primary,
        "conclusion": (
            "None of the contextual architectures improves on the "
            "independent MLP. Inner-fold architecture selection is tied "
            "with the independent MLP, so the simpler model remains the "
            "recommended deployment architecture."
        ),
    }

    evaluation.to_csv(output_dir / "per_family_metrics.csv", index=False)
    selected_evaluation.to_csv(
        output_dir / "inner_selected_per_family.csv",
        index=False,
    )
    choices.to_csv(
        output_dir / "inner_selected_architecture_by_fold.csv",
        index=False,
    )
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
    architecture_summary.to_csv(
        output_dir / "architecture_summary.csv",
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
        output_dir / "sa_architecture_comparison_80.png",
    )
    return {
        "quality": quality,
        "quality_ci": quality_ci,
        "comparisons": comparisons,
        "runtime": runtime,
        "choices": choices,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture-root", type=Path, required=True)
    parser.add_argument("--distillation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(
        args.architecture_root,
        args.distillation_root,
        args.output,
    )
    print(result["quality"].to_string(index=False))
    print(result["choices"].to_string(index=False))


if __name__ == "__main__":
    main()
