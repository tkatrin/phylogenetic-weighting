from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.run_sa_seed_stability import (
    ESMC_METHOD,
    GRAPH_METHOD,
    STANDARD_METHOD,
)


LABELS = {
    GRAPH_METHOD: "Graph network",
    STANDARD_METHOD: "Standard MLP",
    ESMC_METHOD: "ESM-C 300M",
}


def _save_plot(
    per_seed: pd.DataFrame,
    comparisons: pd.DataFrame,
    output_path: Path,
) -> None:
    scores = per_seed[
        per_seed["method_name"].isin((GRAPH_METHOD, STANDARD_METHOD))
    ].pivot(index="seed", columns="method_name", values="spearman")
    graph_vs_standard = comparisons[
        comparisons["first"].eq(GRAPH_METHOD)
        & comparisons["second"].eq(STANDARD_METHOD)
        & comparisons["metric"].eq("spearman")
    ].iloc[0]
    seed_delta = scores[GRAPH_METHOD] - scores[STANDARD_METHOD]

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    for seed, row in scores.iterrows():
        axes[0].plot(
            [0, 1],
            [row[STANDARD_METHOD], row[GRAPH_METHOD]],
            marker="o",
            linewidth=1.5,
            alpha=0.75,
            label=f"seed {seed}",
        )
    axes[0].set_xticks(
        [0, 1],
        [LABELS[STANDARD_METHOD], LABELS[GRAPH_METHOD]],
    )
    axes[0].set_ylabel("Macro Spearman на test-60")
    axes[0].set_title("Одинаковые пять seed")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(ncol=2, fontsize=9)

    colors = [
        "#527ea3" if value >= 0 else "#bd603c"
        for value in seed_delta
    ]
    axes[1].bar(
        np.arange(len(seed_delta)),
        seed_delta,
        color=colors,
    )
    axes[1].axhline(0.0, color="#202020", linewidth=1)
    axes[1].axhline(
        graph_vs_standard["mean_delta"],
        color="#6b3f86",
        linestyle="--",
        linewidth=2,
        label="средняя разница",
    )
    axes[1].axhspan(
        graph_vs_standard["ci_2.5"],
        graph_vs_standard["ci_97.5"],
        color="#8a5a9f",
        alpha=0.18,
        label="95% hierarchical CI",
    )
    axes[1].set_xticks(
        np.arange(len(seed_delta)),
        [f"seed {seed}" for seed in seed_delta.index],
        rotation=25,
    )
    axes[1].set_ylabel("Graph − standard MLP, Δ Spearman")
    axes[1].set_title("Разность меняет знак между seed")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=9)
    figure.suptitle(
        "Устойчивость SaAMPLIFY-моделей к случайной инициализации",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(seed_root: str | Path) -> dict:
    seed_root = Path(seed_root)
    per_seed = pd.read_csv(seed_root / "per_seed_summary.csv")
    seed_summary = pd.read_csv(seed_root / "seed_summary.csv")
    comparisons = pd.read_csv(
        seed_root / "hierarchical_comparisons.csv"
    )
    runtime = pd.read_csv(seed_root / "fit_runtime.csv")
    graph_vs_standard = comparisons[
        comparisons["first"].eq(GRAPH_METHOD)
        & comparisons["second"].eq(STANDARD_METHOD)
    ].set_index("metric")
    graph_summary = seed_summary[
        seed_summary["method_name"].eq(GRAPH_METHOD)
    ].iloc[0]
    standard_summary = seed_summary[
        seed_summary["method_name"].eq(STANDARD_METHOD)
    ].iloc[0]
    interpretation = {
        "graph_spearman_mean": graph_summary["spearman_seed_mean"],
        "graph_spearman_seed_std": graph_summary["spearman_seed_std"],
        "standard_spearman_mean": standard_summary[
            "spearman_seed_mean"
        ],
        "standard_spearman_seed_std": standard_summary[
            "spearman_seed_std"
        ],
        "graph_minus_standard_spearman": graph_vs_standard.loc[
            "spearman",
            "mean_delta",
        ],
        "graph_minus_standard_spearman_ci": [
            graph_vs_standard.loc["spearman", "ci_2.5"],
            graph_vs_standard.loc["spearman", "ci_97.5"],
        ],
        "graph_minus_standard_neff_error": graph_vs_standard.loc[
            "neff_err",
            "mean_delta",
        ],
        "graph_minus_standard_neff_error_ci": [
            graph_vs_standard.loc["neff_err", "ci_2.5"],
            graph_vs_standard.loc["neff_err", "ci_97.5"],
        ],
        "conclusion": (
            "Graph and standard MLP are seed-stable and equivalent on "
            "Spearman. Graph robustly improves Neff, while standard MLP "
            "robustly improves MAE, RMSE, and JS."
        ),
        "primary_model_selection_changed": False,
    }
    runtime_summary = (
        runtime.groupby("method_name")["fit_seconds"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    runtime_summary.to_csv(
        seed_root / "fit_runtime_summary.csv",
        index=False,
    )
    (seed_root / "seed_stability_interpretation.json").write_text(
        json.dumps(interpretation, indent=2)
    )
    _save_plot(
        per_seed,
        comparisons,
        seed_root / "seed_stability.png",
    )
    return {
        "per_seed": per_seed,
        "seed_summary": seed_summary,
        "comparisons": comparisons,
        "runtime_summary": runtime_summary,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-root", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.seed_root)
    print(result["seed_summary"].to_string(index=False))
    print(json.dumps(result["interpretation"], indent=2))


if __name__ == "__main__":
    main()
