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


ESMC = "ridge_a10_pca_density"
UNSUPERVISED = "unsupervised_inverse_density"
STANDARD = "sa_full__standard_mlp"
LIBRARY = "sa_full__library_inner_selected"
RANKING = "sa_full__ranking_inner_selected"
GRAPH = "sa_full__graph_inner_selected"
LAYER_SELECTED = "sa_full_layer__validation_selected"
LAYER_24 = "sa_full_layer__layer_24"
CONCAT_18_24 = "sa_full_layer__concat_last_two_layers"

LABELS = {
    ESMC: "ESM-C 300M",
    UNSUPERVISED: "Unsupervised density",
    STANDARD: "SaAMPLIFY standard MLP",
    LIBRARY: "SaAMPLIFY tree ensemble",
    RANKING: "SaAMPLIFY ranking-selected",
    GRAPH: "SaAMPLIFY graph network",
    LAYER_SELECTED: "SaAMPLIFY selected layers",
    LAYER_24: "SaAMPLIFY layer 24",
    CONCAT_18_24: "SaAMPLIFY layers 18+24",
    "sa_full__ranking_independent_mlp": "Ranking independent MLP",
    "sa_full__ranking_contextual_deepsets": "Ranking DeepSets",
    "sa_full__library_hist_gradient_boosting": "HistGradientBoosting",
    "sa_full__library_gradient_boosting": "GradientBoosting",
    "sa_full__library_extra_trees": "ExtraTrees",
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
                "n_families": int(group["FAM"].nunique()),
                "spearman_mean": mean,
                "ci_2.5": low,
                "ci_97.5": high,
            }
        )
    return pd.DataFrame(records).sort_values(
        "spearman_mean",
        ascending=False,
    )


def _comparisons(evaluation: pd.DataFrame) -> pd.DataFrame:
    pairs = (
        (STANDARD, ESMC),
        (LIBRARY, STANDARD),
        (RANKING, STANDARD),
        (GRAPH, STANDARD),
        (LAYER_SELECTED, LAYER_24),
        (CONCAT_18_24, LAYER_24),
        (LAYER_SELECTED, STANDARD),
        (LAYER_SELECTED, ESMC),
        (RANKING, ESMC),
        (GRAPH, LAYER_SELECTED),
        (GRAPH, ESMC),
        (STANDARD, LAYER_SELECTED),
        (LIBRARY, ESMC),
    )
    available = set(evaluation["method_name"])
    return pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                first,
                second,
                metric=metric,
            )
            for first, second in pairs
            if first in available and second in available
            for metric in METRIC_NAMES
        ]
    )


def _save_plot(
    summary: pd.DataFrame,
    ci: pd.DataFrame,
    comparisons: pd.DataFrame,
    output_path: Path,
) -> None:
    methods = (
        ESMC,
        STANDARD,
        RANKING,
        GRAPH,
        LIBRARY,
        LAYER_24,
        CONCAT_18_24,
        LAYER_SELECTED,
    )
    shown = summary[summary["method_name"].isin(methods)].merge(
        ci[["method_name", "ci_2.5", "ci_97.5"]],
        on="method_name",
        how="left",
    )
    shown["order"] = shown["method_name"].map(
        {name: index for index, name in enumerate(methods)}
    )
    shown = shown.sort_values("order", ascending=False)

    deltas = comparisons[
        comparisons["metric"].eq("spearman")
        & comparisons["first"].isin(
            (STANDARD, RANKING, GRAPH, LIBRARY, LAYER_SELECTED)
        )
    ].copy()
    deltas["label"] = [
        f"{LABELS.get(first, first)} − {LABELS.get(second, second)}"
        for first, second in zip(
            deltas["first"],
            deltas["second"],
            strict=True,
        )
    ]
    deltas = deltas.sort_values("mean_delta")

    figure, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    axes[0].barh(
        shown["method_name"].map(LABELS).fillna(shown["method_name"]),
        shown["spearman_mean"],
        color=[
            "#315d83" if name == ESMC else "#8a5a9f"
            for name in shown["method_name"]
        ],
    )
    axes[0].errorbar(
        shown["spearman_mean"],
        np.arange(len(shown)),
        xerr=np.vstack(
            (
                shown["spearman_mean"] - shown["ci_2.5"],
                shown["ci_97.5"] - shown["spearman_mean"],
            )
        ),
        fmt="none",
        color="#202020",
        capsize=3,
    )
    axes[0].set_title("Тестовые 60 семейств")
    axes[0].set_xlabel("Macro Spearman, 95% bootstrap CI")
    axes[0].grid(axis="x", alpha=0.2)

    axes[1].axvline(0.0, color="#202020", linewidth=1)
    axes[1].errorbar(
        deltas["mean_delta"],
        np.arange(len(deltas)),
        xerr=np.vstack(
            (
                deltas["mean_delta"] - deltas["ci_2.5"],
                deltas["ci_97.5"] - deltas["mean_delta"],
            )
        ),
        fmt="o",
        color="#bd603c",
        capsize=4,
    )
    axes[1].set_yticks(np.arange(len(deltas)), deltas["label"])
    axes[1].set_title("Парные различия на тех же семействах")
    axes[1].set_xlabel("Δ macro Spearman")
    axes[1].grid(axis="x", alpha=0.2)
    figure.suptitle(
        "SaAMPLIFY: полный фиксированный протокол 180/60/60",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    advanced_root: str | Path,
    multilayer_root: str | Path,
    original_result_dir: str | Path,
    embedding_summary_path: str | Path,
    output_dir: str | Path,
) -> dict:
    advanced_root = Path(advanced_root)
    multilayer_root = Path(multilayer_root)
    original_result_dir = Path(original_result_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    advanced = pd.read_csv(
        advanced_root / "test_new_methods_per_family.csv"
    )
    multilayer = pd.read_csv(
        multilayer_root / "test_new_methods_per_family.csv"
    )
    baseline = pd.read_csv(
        original_result_dir / "test_per_family_eval.csv"
    )
    evaluation = pd.concat(
        [baseline, advanced, multilayer],
        ignore_index=True,
        sort=False,
    )
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every method/family must occur exactly once")
    if not evaluation.groupby("method_name")["FAM"].nunique().eq(60).all():
        raise AssertionError("Every combined method must cover 60 families")
    summary = aggregate_evaluation(evaluation)
    ci = _spearman_ci(evaluation)
    comparisons = _comparisons(evaluation)

    runtime_parts = []
    for source, path in (
        ("advanced", advanced_root / "test_inference_runtime.csv"),
        ("multilayer", multilayer_root / "test_inference_runtime.csv"),
    ):
        frame = pd.read_csv(path)
        frame["source"] = source
        runtime_parts.append(frame)
    inference_runtime = pd.concat(
        runtime_parts,
        ignore_index=True,
        sort=False,
    ).drop_duplicates("method_name")
    embedding_summary = json.loads(
        Path(embedding_summary_path).read_text()
    )
    runtime_summary = {
        "embedding_model": embedding_summary["model_id"],
        "embedding_device": embedding_summary["device"],
        "embedding_dtype": embedding_summary["dtype"],
        "n_families": embedding_summary["n_families"],
        "n_sequences": embedding_summary["n_sequences"],
        "n_residues": embedding_summary["n_residues"],
        "four_layer_embedding_compute_seconds": embedding_summary[
            "embedding_compute_seconds"
        ],
        "four_layer_warm_pipeline_seconds": embedding_summary[
            "warm_raw_fasta_to_multilayer_embeddings_seconds"
        ],
    }
    interpretation = {
        "split": {"train": 180, "validation": 60, "test": 60},
        "selection": "validation only",
        "refit": "train plus validation, 240 families",
        "test": "60 families, read after both selection files were frozen",
        "test_is_historically_unseen": False,
        "reason": (
            "the same fixed test families were already evaluated in the "
            "original course-project results"
        ),
    }
    evaluation.to_csv(
        output_dir / "combined_test_per_family.csv",
        index=False,
    )
    summary.to_csv(output_dir / "quality_summary.csv", index=False)
    ci.to_csv(output_dir / "spearman_ci.csv", index=False)
    comparisons.to_csv(
        output_dir / "paired_comparisons.csv",
        index=False,
    )
    inference_runtime.to_csv(
        output_dir / "inference_runtime.csv",
        index=False,
    )
    (output_dir / "runtime_summary.json").write_text(
        json.dumps(runtime_summary, indent=2, default=json_default)
    )
    (output_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2)
    )
    _save_plot(
        summary,
        ci,
        comparisons,
        output_dir / "full_split_study.png",
    )
    return {
        "evaluation": evaluation,
        "summary": summary,
        "ci": ci,
        "comparisons": comparisons,
        "inference_runtime": inference_runtime,
        "runtime_summary": runtime_summary,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--advanced-root", type=Path, required=True)
    parser.add_argument("--multilayer-root", type=Path, required=True)
    parser.add_argument("--original-result-dir", type=Path, required=True)
    parser.add_argument("--embedding-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(
        args.advanced_root,
        args.multilayer_root,
        args.original_result_dir,
        args.embedding_summary,
        args.output,
    )
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
