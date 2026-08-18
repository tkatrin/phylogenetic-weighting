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
    bootstrap_mean_ci,
    json_default,
    paired_bootstrap,
)
from analysis.sa_feature_search import (
    FEATURE_SELECTED_METHOD,
    JOINT_SELECTED_METHOD,
    feature_method_name,
)


CURRENT_METHOD = "sa_amplify_120m_student_pca_control"
ORIGINAL_SA_METHOD = "sa_amplify_120m_full_geometry"
ESMC_METHOD = "esmc_300m_full_geometry"
CLUSTER_METHOD = "clustering_end_to_end_nested_threshold"
PCA_64_METHOD = feature_method_name("centered_pca_64_augmented")
PCA_128_METHOD = feature_method_name("centered_pca_128_augmented")
PCA_256_METHOD = feature_method_name("centered_pca_256_augmented")

METHOD_LABELS = {
    ESMC_METHOD: "ESM-C 300M",
    CURRENT_METHOD: "Прежний centered-PCA",
    PCA_256_METHOD: "Новый PCA-256",
    PCA_128_METHOD: "Новый PCA-128",
    PCA_64_METHOD: "Новый PCA-64",
    JOINT_SELECTED_METHOD: "Inner-selected признаки + архитектура",
    FEATURE_SELECTED_METHOD: "Inner-selected признаки",
    ORIGINAL_SA_METHOD: "Исходная SaAMPLIFY geometry",
    CLUSTER_METHOD: "Кластеринг + MAFFT",
}


def _bootstrap_table(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method_name, group in evaluation.groupby("method_name"):
        mean, low, high = bootstrap_mean_ci(
            group["spearman"].to_numpy(),
            seed=42,
        )
        rows.append(
            {
                "method_name": method_name,
                "n_families": int(group["spearman"].notna().sum()),
                "spearman_mean": mean,
                "ci_2.5": low,
                "ci_97.5": high,
            }
        )
    return pd.DataFrame(rows).sort_values(
        "spearman_mean",
        ascending=False,
    )


def _runtime_estimates(
    search_root: Path,
    baseline_runtime_path: Path,
) -> pd.DataFrame:
    baseline = pd.read_csv(baseline_runtime_path)
    current = baseline[
        baseline["method_name"].eq(CURRENT_METHOD)
    ].iloc[0]
    original = baseline[
        baseline["method_name"].eq(ORIGINAL_SA_METHOD)
    ].iloc[0]
    geometry = pd.read_csv(
        search_root / "nested_cv_pca_geometry_runtime.csv"
    )
    outer = geometry[geometry["stage"].eq("outer")]
    seconds_by_dim = (
        outer.groupby("pca_components")["latent_geometry_seconds"]
        .sum()
        .div(outer["outer_fold"].nunique())
    )
    prior_average = (
        4 * seconds_by_dim.loc[128] + seconds_by_dim.loc[64]
    ) / 5
    records = []
    for method_name, component_count in (
        (PCA_64_METHOD, 64),
        (PCA_128_METHOD, 128),
        (PCA_256_METHOD, 256),
    ):
        added = seconds_by_dim.loc[component_count] - prior_average
        total = float(current["warm_raw_fasta_to_weights_seconds"] + added)
        records.append(
            {
                "method_name": method_name,
                "pca_components": component_count,
                "embedding_seconds": float(current["embedding_seconds"]),
                "downstream_seconds_estimate": float(
                    current["downstream_seconds"] + added
                ),
                "raw_fasta_to_weights_seconds_estimate": total,
                "speedup_vs_esmc_estimate": float(
                    baseline.loc[
                        baseline["method_name"].eq(ESMC_METHOD),
                        "warm_raw_fasta_to_weights_seconds",
                    ].iloc[0]
                    / total
                ),
                "timing_type": (
                    "stage-summed estimate from direct SaAMPLIFY timing and "
                    "direct fold-local PCA-geometry timing"
                ),
            }
        )
    records.append(
        {
            "method_name": ORIGINAL_SA_METHOD,
            "pca_components": np.nan,
            "embedding_seconds": float(original["embedding_seconds"]),
            "downstream_seconds_estimate": float(
                original["downstream_seconds"]
            ),
            "raw_fasta_to_weights_seconds_estimate": float(
                original["warm_raw_fasta_to_weights_seconds"]
            ),
            "speedup_vs_esmc_estimate": float(
                original["speedup_vs_esmc"]
            ),
            "timing_type": str(original["timing_type"]),
        }
    )
    return pd.DataFrame(records)


def _save_plot(
    summary: pd.DataFrame,
    ci: pd.DataFrame,
    comparisons: pd.DataFrame,
    output_path: Path,
) -> None:
    methods = [
        ESMC_METHOD,
        CURRENT_METHOD,
        PCA_256_METHOD,
        PCA_128_METHOD,
        PCA_64_METHOD,
        JOINT_SELECTED_METHOD,
        FEATURE_SELECTED_METHOD,
        ORIGINAL_SA_METHOD,
        CLUSTER_METHOD,
    ]
    shown = summary[summary["method_name"].isin(methods)].copy()
    shown["order"] = shown["method_name"].map(
        {method: index for index, method in enumerate(methods)}
    )
    shown = shown.sort_values("order", ascending=False)
    shown = shown.merge(
        ci[["method_name", "ci_2.5", "ci_97.5"]],
        on="method_name",
        how="left",
    )

    figure, axes = plt.subplots(1, 3, figsize=(17, 6))
    colors = [
        "#376795" if "pca" in method.lower() else "#8298ab"
        for method in shown["method_name"]
    ]
    axes[0].barh(
        [METHOD_LABELS.get(method, method) for method in shown["method_name"]],
        shown["spearman_mean"],
        color=colors,
    )
    axes[0].errorbar(
        shown["spearman_mean"],
        np.arange(len(shown)),
        xerr=np.vstack(
            [
                shown["spearman_mean"] - shown["ci_2.5"],
                shown["ci_97.5"] - shown["spearman_mean"],
            ]
        ),
        fmt="none",
        color="#202020",
        capsize=3,
        linewidth=1,
    )
    axes[0].set_title("Качество на 80 внешних семействах")
    axes[0].set_xlabel("Macro Spearman")
    axes[0].grid(axis="x", alpha=0.2)

    pca = summary[
        summary["method_name"].isin(
            [PCA_64_METHOD, PCA_128_METHOD, PCA_256_METHOD]
        )
    ].copy()
    pca["components"] = pca["method_name"].map(
        {PCA_64_METHOD: 64, PCA_128_METHOD: 128, PCA_256_METHOD: 256}
    )
    pca = pca.sort_values("components")
    axes[1].plot(
        pca["components"],
        pca["spearman_mean"],
        marker="o",
        linewidth=2,
        color="#376795",
        label="Spearman",
    )
    axes[1].set_xlabel("Число PCA-компонент")
    axes[1].set_ylabel("Macro Spearman", color="#376795")
    axes[1].tick_params(axis="y", labelcolor="#376795")
    second = axes[1].twinx()
    second.plot(
        pca["components"],
        pca["mae_mean"],
        marker="s",
        linewidth=2,
        color="#c06a3d",
        label="MAE",
    )
    second.set_ylabel("MAE (меньше лучше)", color="#c06a3d")
    second.tick_params(axis="y", labelcolor="#c06a3d")
    axes[1].set_title("Компромисс размерности PCA")
    axes[1].grid(alpha=0.2)

    delta = comparisons[
        comparisons["metric"].eq("spearman")
        & comparisons["second"].eq(CURRENT_METHOD)
        & comparisons["first"].isin(
            [
                PCA_256_METHOD,
                PCA_128_METHOD,
                FEATURE_SELECTED_METHOD,
                JOINT_SELECTED_METHOD,
            ]
        )
    ].copy()
    delta["label"] = delta["first"].map(METHOD_LABELS)
    delta = delta.sort_values("mean_delta")
    axes[2].axvline(0, color="#202020", linewidth=1)
    axes[2].errorbar(
        delta["mean_delta"],
        np.arange(len(delta)),
        xerr=np.vstack(
            [
                delta["mean_delta"] - delta["ci_2.5"],
                delta["ci_97.5"] - delta["mean_delta"],
            ]
        ),
        fmt="o",
        color="#7b4f9d",
        capsize=4,
    )
    axes[2].set_yticks(np.arange(len(delta)), delta["label"])
    axes[2].set_xlabel("Δ Spearman к прежнему centered-PCA")
    axes[2].set_title("Парные различия и 95% CI")
    axes[2].grid(axis="x", alpha=0.2)

    figure.suptitle(
        "SaAMPLIFY-120M: поиск признаков и совместный выбор архитектуры",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize_sa_feature_search(
    search_root: str | Path,
    baseline_metrics_path: str | Path,
    baseline_runtime_path: str | Path,
) -> dict:
    search_root = Path(search_root)
    comparison_dir = search_root / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    search_evaluation = pd.read_csv(
        search_root / "nested_cv_outer_per_family.csv"
    )
    baseline = pd.read_csv(baseline_metrics_path)
    baseline = baseline[
        baseline["method_name"].isin(
            [CURRENT_METHOD, ORIGINAL_SA_METHOD, ESMC_METHOD, CLUSTER_METHOD]
        )
    ].copy()
    evaluation = pd.concat(
        [search_evaluation, baseline],
        ignore_index=True,
        sort=False,
    )
    evaluation = evaluation.drop_duplicates(
        ["method_name", "FAM"],
        keep="first",
    )
    summary = aggregate_evaluation(evaluation)
    ci = _bootstrap_table(evaluation)

    pairs = [
        (PCA_256_METHOD, CURRENT_METHOD),
        (PCA_128_METHOD, CURRENT_METHOD),
        (PCA_64_METHOD, CURRENT_METHOD),
        (FEATURE_SELECTED_METHOD, CURRENT_METHOD),
        (JOINT_SELECTED_METHOD, CURRENT_METHOD),
        (JOINT_SELECTED_METHOD, FEATURE_SELECTED_METHOD),
        (PCA_256_METHOD, PCA_128_METHOD),
        (PCA_256_METHOD, ORIGINAL_SA_METHOD),
        (PCA_256_METHOD, ESMC_METHOD),
        (PCA_256_METHOD, CLUSTER_METHOD),
    ]
    comparisons = pd.DataFrame(
        [
            paired_bootstrap(evaluation, first, second, metric=metric)
            for first, second in pairs
            for metric in METRIC_NAMES
        ]
    )
    feature_selection = pd.read_csv(
        search_root / "nested_cv_selected_features.csv"
    )
    joint_selection = pd.read_csv(
        search_root / "nested_cv_selected_joint_configuration.csv"
    )
    feature_counts = (
        feature_selection["selected_feature_variant"]
        .value_counts()
        .rename_axis("selected_feature_variant")
        .reset_index(name="fold_count")
    )
    architecture_counts = (
        joint_selection["selected_architecture_kind"]
        .value_counts()
        .rename_axis("selected_architecture_kind")
        .reset_index(name="fold_count")
    )
    runtime = _runtime_estimates(
        search_root,
        Path(baseline_runtime_path),
    )

    fixed_methods = [
        method
        for method in search_evaluation["method_name"].unique()
        if method.startswith("sa_feature__")
    ]
    fixed_summary = summary[summary["method_name"].isin(fixed_methods)]
    exploratory_best = fixed_summary.iloc[0]
    current_row = summary[summary["method_name"].eq(CURRENT_METHOD)].iloc[0]
    primary_comparison = comparisons[
        comparisons["first"].eq(exploratory_best["method_name"])
        & comparisons["second"].eq(CURRENT_METHOD)
        & comparisons["metric"].eq("spearman")
    ].iloc[0]
    interpretation = {
        "exploratory_best_fixed_feature": str(
            exploratory_best["method_name"]
        ),
        "exploratory_best_fixed_spearman": float(
            exploratory_best["spearman_mean"]
        ),
        "previous_centered_pca_spearman": float(
            current_row["spearman_mean"]
        ),
        "best_fixed_vs_previous_centered_pca": (
            primary_comparison.to_dict()
        ),
        "feature_selection_counts": feature_counts.to_dict("records"),
        "architecture_selection_counts": architecture_counts.to_dict(
            "records"
        ),
        "conclusion": (
            "The broader teacher-free feature and architecture search did "
            "not produce a statistically supported Spearman improvement over "
            "the previously evaluated centered-PCA control."
        ),
        "selection_warning": (
            "The best fixed feature is identified from outer results and is "
            "therefore exploratory. Inner-selected strategies are the honest "
            "estimates of the complete selection procedures."
        ),
    }

    evaluation.to_csv(
        comparison_dir / "per_family_metrics.csv",
        index=False,
    )
    summary.to_csv(comparison_dir / "quality_summary.csv", index=False)
    ci.to_csv(comparison_dir / "quality_spearman_ci.csv", index=False)
    comparisons.to_csv(
        comparison_dir / "paired_comparisons.csv",
        index=False,
    )
    feature_counts.to_csv(
        comparison_dir / "feature_selection_counts.csv",
        index=False,
    )
    architecture_counts.to_csv(
        comparison_dir / "architecture_selection_counts.csv",
        index=False,
    )
    runtime.to_csv(comparison_dir / "runtime_estimates.csv", index=False)
    (comparison_dir / "interpretation.json").write_text(
        json.dumps(
            interpretation,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )
    )
    _save_plot(
        summary,
        ci,
        comparisons,
        comparison_dir / "sa_feature_search_80.png",
    )
    return {
        "evaluation": evaluation,
        "summary": summary,
        "ci": ci,
        "comparisons": comparisons,
        "feature_counts": feature_counts,
        "architecture_counts": architecture_counts,
        "runtime": runtime,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-root", type=Path, required=True)
    parser.add_argument("--baseline-metrics", type=Path, required=True)
    parser.add_argument("--baseline-runtime", type=Path, required=True)
    args = parser.parse_args()
    result = summarize_sa_feature_search(
        args.search_root,
        args.baseline_metrics,
        args.baseline_runtime,
    )
    shown = result["summary"][
        result["summary"]["method_name"].isin(METHOD_LABELS)
    ]
    print(shown.to_string(index=False))
    print()
    print(
        result["comparisons"][
            result["comparisons"]["metric"].eq("spearman")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
