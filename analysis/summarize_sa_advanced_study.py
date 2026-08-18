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


PCA128 = "sa_feature__centered_pca_128_augmented"
PCA256 = "sa_feature__centered_pca_256_augmented"
CURRENT_PCA = "sa_amplify_120m_student_pca_control"
ORIGINAL_SA = "sa_amplify_120m_full_geometry"
ESMC = "esmc_300m_full_geometry"
CLUSTER = "clustering_end_to_end_nested_threshold"
LIBRARY = "sa_library__inner_selected"
RANKING = "sa_ranking__inner_selected"
GRAPH = "sa_graph__inner_selected"
MULTILAYER = "sa_multilayer__inner_selected"
LAST_LAYER = "sa_multilayer__layer_24"
RANKING_MLP = "sa_ranking__independent_mlp"
RANKING_DEEPSETS = "sa_ranking__contextual_deepsets"
HIST_GB = "sa_library__hist_gradient_boosting"
GRADIENT_GB = "sa_library__gradient_boosting"
EXTRA_TREES = "sa_library__extra_trees"

LABELS = {
    ESMC: "ESM-C 300M",
    PCA256: "SaAMPLIFY PCA-256",
    PCA128: "SaAMPLIFY PCA-128",
    CURRENT_PCA: "Прежний centered-PCA",
    ORIGINAL_SA: "SaAMPLIFY исходная",
    CLUSTER: "Кластеринг + MAFFT",
    LIBRARY: "Ансамбль деревьев",
    RANKING: "Ranking loss",
    GRAPH: "Локальная graph network",
    MULTILAYER: "Inner-selected слои",
    LAST_LAYER: "Слой 24 (контроль)",
    RANKING_MLP: "Ranking MLP",
    RANKING_DEEPSETS: "Ranking DeepSets",
    HIST_GB: "HistGradientBoosting",
    GRADIENT_GB: "GradientBoosting",
    EXTRA_TREES: "ExtraTrees",
    "sa_multilayer__layer_6": "Слой 6",
    "sa_multilayer__layer_12": "Слой 12",
    "sa_multilayer__layer_18": "Слой 18",
    "sa_multilayer__mean_all_layers": "Среднее 6/12/18/24",
    "sa_multilayer__mean_last_two_layers": "Среднее 18/24",
    "sa_multilayer__concat_all_layers": "Объединение 6/12/18/24",
    "sa_multilayer__concat_last_two_layers": "Объединение 18/24",
}


def _spearman_ci(evaluation: pd.DataFrame) -> pd.DataFrame:
    records = []
    for method_name, group in evaluation.groupby("method_name"):
        mean, low, high = bootstrap_mean_ci(
            group["spearman"].to_numpy(dtype=np.float64),
            seed=42,
        )
        records.append(
            {
                "method_name": method_name,
                "n_families": int(group["spearman"].notna().sum()),
                "spearman_mean": mean,
                "ci_2.5": low,
                "ci_97.5": high,
            }
        )
    return pd.DataFrame(records).sort_values(
        "spearman_mean",
        ascending=False,
    )


def _comparison_table(evaluation: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        (HIST_GB, PCA128),
        (GRADIENT_GB, PCA128),
        (EXTRA_TREES, PCA128),
        (LIBRARY, PCA128),
        (RANKING_MLP, PCA128),
        (RANKING_MLP, CURRENT_PCA),
        (RANKING_DEEPSETS, PCA128),
        (RANKING, PCA128),
        (GRAPH, PCA128),
        (GRAPH, CURRENT_PCA),
        (HIST_GB, CURRENT_PCA),
        ("sa_multilayer__concat_last_two_layers", LAST_LAYER),
        ("sa_multilayer__concat_all_layers", LAST_LAYER),
        (MULTILAYER, LAST_LAYER),
        (MULTILAYER, PCA128),
        (RANKING, GRAPH),
        (RANKING, LIBRARY),
    )
    methods = set(evaluation["method_name"])
    return pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                first,
                second,
                metric=metric,
            )
            for first, second in comparisons
            if first in methods and second in methods
            for metric in METRIC_NAMES
        ]
    )


def _predictor_runtime(evaluation: pd.DataFrame) -> pd.DataFrame:
    if "forward_seconds_single" not in evaluation:
        return pd.DataFrame()
    result = (
        evaluation.dropna(subset=["forward_seconds_single"])
        .groupby("method_name", as_index=False)
        .agg(
            n_families=("FAM", "nunique"),
            predictor_seconds_80_families=(
                "forward_seconds_single",
                "sum",
            ),
            predictor_milliseconds_median_family=(
                "forward_seconds_single",
                lambda value: 1000.0 * float(np.median(value)),
            ),
        )
    )
    return result.sort_values("predictor_seconds_80_families")


def _save_plot(
    summary: pd.DataFrame,
    ci: pd.DataFrame,
    comparisons: pd.DataFrame,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    main_methods = [
        ESMC,
        PCA128,
        RANKING,
        GRAPH,
        LIBRARY,
        ORIGINAL_SA,
        CLUSTER,
    ]
    main = summary[summary["method_name"].isin(main_methods)].copy()
    main["order"] = main["method_name"].map(
        {name: index for index, name in enumerate(main_methods)}
    )
    main = main.sort_values("order", ascending=False).merge(
        ci[["method_name", "ci_2.5", "ci_97.5"]],
        on="method_name",
    )
    axes[0].barh(
        main["method_name"].map(LABELS),
        main["spearman_mean"],
        color=[
            "#376795" if name in (PCA128, RANKING, GRAPH, LIBRARY) else "#9aa8b3"
            for name in main["method_name"]
        ],
    )
    axes[0].errorbar(
        main["spearman_mean"],
        np.arange(len(main)),
        xerr=np.vstack(
            [
                main["spearman_mean"] - main["ci_2.5"],
                main["ci_97.5"] - main["spearman_mean"],
            ]
        ),
        fmt="none",
        capsize=3,
        color="#202020",
    )
    axes[0].set_title("Новые модели и контрольные методы")
    axes[0].set_xlabel("Macro Spearman")
    axes[0].grid(axis="x", alpha=0.2)

    layer_methods = [
        "sa_multilayer__layer_6",
        "sa_multilayer__layer_12",
        "sa_multilayer__layer_18",
        LAST_LAYER,
        "sa_multilayer__mean_all_layers",
        "sa_multilayer__mean_last_two_layers",
        "sa_multilayer__concat_all_layers",
        "sa_multilayer__concat_last_two_layers",
        MULTILAYER,
    ]
    layer = summary[summary["method_name"].isin(layer_methods)].copy()
    layer["order"] = layer["method_name"].map(
        {name: index for index, name in enumerate(layer_methods)}
    )
    layer = layer.sort_values("order", ascending=False)
    axes[1].barh(
        layer["method_name"].map(LABELS),
        layer["spearman_mean"],
        color=[
            "#7b4f9d" if name == MULTILAYER else "#a98ac1"
            for name in layer["method_name"]
        ],
    )
    axes[1].set_title("Отдельные слои и их объединения")
    axes[1].set_xlabel("Macro Spearman")
    axes[1].grid(axis="x", alpha=0.2)

    delta = comparisons[
        comparisons["metric"].eq("spearman")
        & (
            comparisons["second"].eq(PCA128)
            | comparisons["second"].eq(LAST_LAYER)
        )
    ].copy()
    delta["label"] = [
        (
            f"{LABELS.get(first, first)} − "
            f"{LABELS.get(second, second)}"
        )
        for first, second in zip(
            delta["first"],
            delta["second"],
            strict=True,
        )
    ]
    delta = delta.sort_values("mean_delta")
    axes[2].axvline(0.0, color="#202020", linewidth=1)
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
        color="#c06a3d",
        capsize=4,
    )
    axes[2].set_yticks(np.arange(len(delta)), delta["label"])
    axes[2].set_title("Парные различия")
    axes[2].set_xlabel("Δ macro Spearman")
    axes[2].grid(axis="x", alpha=0.2)

    figure.suptitle(
        "SaAMPLIFY: ансамбли, ranking loss, graph network и слои",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    advanced_root: str | Path,
    multilayer_root: str | Path,
    baseline_per_family_path: str | Path,
    multilayer_runtime_path: str | Path,
    output_dir: str | Path,
    normalized_multilayer_root: str | Path | None = None,
) -> dict[str, pd.DataFrame | dict]:
    advanced_root = Path(advanced_root)
    multilayer_root = Path(multilayer_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    advanced = pd.read_csv(
        advanced_root / "nested_cv_evaluation.csv"
    )
    multilayer = pd.read_csv(
        multilayer_root / "nested_cv_evaluation.csv"
    )
    normalization_sensitivity = pd.DataFrame()
    if normalized_multilayer_root is not None:
        normalized = pd.read_csv(
            Path(normalized_multilayer_root)
            / "nested_cv_evaluation.csv"
        )
        records = []
        for method_name in sorted(
            set(multilayer["method_name"])
            & set(normalized["method_name"])
        ):
            pair = (
                multilayer[
                    multilayer["method_name"].eq(method_name)
                ][["FAM", "spearman"]]
                .rename(columns={"spearman": "raw_spearman"})
                .merge(
                    normalized[
                        normalized["method_name"].eq(method_name)
                    ][["FAM", "spearman"]].rename(
                        columns={"spearman": "normalized_spearman"}
                    ),
                    on="FAM",
                    how="inner",
                )
            )
            difference = (
                pair["raw_spearman"]
                - pair["normalized_spearman"]
            ).to_numpy()
            mean, low, high = bootstrap_mean_ci(
                difference,
                seed=42,
            )
            records.append(
                {
                    "method_name": method_name,
                    "n_families": len(pair),
                    "raw_spearman_mean": pair["raw_spearman"].mean(),
                    "normalized_spearman_mean": pair[
                        "normalized_spearman"
                    ].mean(),
                    "raw_minus_normalized_delta": mean,
                    "ci_2.5": low,
                    "ci_97.5": high,
                }
            )
        normalization_sensitivity = pd.DataFrame(records)
    baseline = pd.read_csv(baseline_per_family_path)
    evaluation = pd.concat(
        [baseline, advanced, multilayer],
        ignore_index=True,
        sort=False,
    )
    if evaluation.groupby(["method_name", "FAM"]).size().gt(1).any():
        raise AssertionError("Method/family rows must be unique")
    summary = aggregate_evaluation(evaluation)
    ci = _spearman_ci(evaluation)
    comparisons = _comparison_table(evaluation)
    runtime = _predictor_runtime(
        pd.concat([advanced, multilayer], ignore_index=True, sort=False)
    )
    multilayer_runtime = json.loads(
        Path(multilayer_runtime_path).read_text()
    )
    selection_counts = pd.concat(
        [
            pd.read_csv(advanced_root / "nested_cv_library_selected.csv")
            .query("selected_overall == True")
            .assign(search_family="library")[
                ["outer_fold", "method_name", "search_family"]
            ],
            pd.read_csv(advanced_root / "nested_cv_ranking_selected.csv")
            .query("selected_overall == True")
            .assign(search_family="ranking")[
                ["outer_fold", "method_name", "search_family"]
            ],
            pd.read_csv(advanced_root / "nested_cv_graph_selected.csv")
            .assign(search_family="graph")[
                ["outer_fold", "method_name", "search_family"]
            ],
            pd.read_csv(multilayer_root / "nested_cv_selection.csv")
            .assign(search_family="multilayer")[
                ["outer_fold", "method_name", "search_family"]
            ],
        ],
        ignore_index=True,
    )
    interpretation = {
        "quality_population": "80 fixed original-train families",
        "protocol": "five grouped outer folds with inner-only selection",
        "advanced_search_families": [
            "HistGradientBoosting / GradientBoosting / ExtraTrees",
            "independent MLP / contextual DeepSets with four ranking losses",
            "local kNN graph network with k=5/10/20 and one/two message layers",
        ],
        "multilayer_candidates": [
            "layers 6, 12, 18, 24",
            "mean of all selected layers",
            "mean of layers 18 and 24",
            "PCA-slice concatenation of all layers",
            "PCA-slice concatenation of layers 18 and 24",
        ],
        "multilayer_embedding_seconds_80_families": multilayer_runtime[
            "embedding_compute_seconds"
        ],
        "multilayer_embedding_extraction": (
            "all four layers captured in one SaAMPLIFY forward pass"
        ),
        "outer_test_used_for_selection": False,
        "old_validation_or_test_used": False,
    }
    evaluation.to_csv(
        output_dir / "per_family_metrics.csv.gz",
        index=False,
        compression="gzip",
    )
    summary.to_csv(output_dir / "quality_summary.csv", index=False)
    ci.to_csv(output_dir / "quality_spearman_ci.csv", index=False)
    comparisons.to_csv(
        output_dir / "paired_comparisons.csv",
        index=False,
    )
    runtime.to_csv(
        output_dir / "predictor_runtime.csv",
        index=False,
    )
    selection_counts.to_csv(
        output_dir / "selected_configurations.csv",
        index=False,
    )
    if not normalization_sensitivity.empty:
        normalization_sensitivity.to_csv(
            output_dir / "layer_normalization_sensitivity.csv",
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
        summary,
        ci,
        comparisons,
        output_dir / "sa_advanced_multilayer_80.png",
    )
    return {
        "evaluation": evaluation,
        "summary": summary,
        "ci": ci,
        "comparisons": comparisons,
        "runtime": runtime,
        "selections": selection_counts,
        "normalization_sensitivity": normalization_sensitivity,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--advanced-root", type=Path, required=True)
    parser.add_argument("--multilayer-root", type=Path, required=True)
    parser.add_argument("--baseline-per-family", type=Path, required=True)
    parser.add_argument("--multilayer-runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--normalized-multilayer-root",
        type=Path,
    )
    args = parser.parse_args()
    result = summarize(
        args.advanced_root,
        args.multilayer_root,
        args.baseline_per_family,
        args.multilayer_runtime,
        args.output,
        args.normalized_multilayer_root,
    )
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
