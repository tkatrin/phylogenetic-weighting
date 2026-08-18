from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.run_clustering_tree_wasserstein_comparison import (
    BEST_CLUSTERING,
    COMPONENT_CLUSTERING,
    ORACLE_CLUSTERING,
)
from analysis.run_phylogenetic_metric_reassessment import (
    CALIBRATED_GRAPH,
    CURRENT_GRAPH,
    UNIFORM,
    WEIGHT_FIRST_RESIDUAL,
)


DISPLAY_NAMES = {
    UNIFORM: "Uniform weights",
    CURRENT_GRAPH: "Current graph",
    CALIBRATED_GRAPH: "Calibrated graph",
    WEIGHT_FIRST_RESIDUAL: "Weight-first residual",
    BEST_CLUSTERING: "Best nested clustering",
    COMPONENT_CLUSTERING: "Connected components",
    ORACLE_CLUSTERING: "Per-family oracle*",
}
COLORS = {
    UNIFORM: "#94a3b8",
    CURRENT_GRAPH: "#64748b",
    CALIBRATED_GRAPH: "#2563eb",
    WEIGHT_FIRST_RESIDUAL: "#dc2626",
    BEST_CLUSTERING: "#059669",
    COMPONENT_CLUSTERING: "#84cc16",
    ORACLE_CLUSTERING: "#7c3aed",
}


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _summary_value(
    summary: pd.DataFrame,
    method: str,
    metric: str,
    column: str = "mean",
) -> float:
    row = summary[
        summary["method_name"].eq(method) & summary["metric"].eq(metric)
    ]
    if len(row) != 1:
        raise AssertionError(f"Missing unique {method}/{metric}")
    return float(row.iloc[0][column])


def _comparison(
    comparisons: pd.DataFrame,
    first: str,
    second: str,
    metric: str,
) -> pd.Series:
    row = comparisons[
        comparisons["first"].eq(first)
        & comparisons["second"].eq(second)
        & comparisons["metric"].eq(metric)
    ]
    if len(row) != 1:
        raise AssertionError(f"Missing comparison {first}/{second}/{metric}")
    return row.iloc[0]


def _save_plot(summary: pd.DataFrame, comparisons: pd.DataFrame, path: Path) -> None:
    primary = "normalized_tree_wasserstein"
    methods = [
        UNIFORM,
        COMPONENT_CLUSTERING,
        CURRENT_GRAPH,
        CALIBRATED_GRAPH,
        WEIGHT_FIRST_RESIDUAL,
        BEST_CLUSTERING,
        ORACLE_CLUSTERING,
    ]
    positions = np.arange(len(methods))
    values = np.asarray([_summary_value(summary, method, primary) for method in methods])
    low = values - np.asarray(
        [_summary_value(summary, method, primary, "ci_2.5") for method in methods]
    )
    high = np.asarray(
        [_summary_value(summary, method, primary, "ci_97.5") for method in methods]
    ) - values
    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    bars = axes[0, 0].bar(
        positions,
        values,
        color=[COLORS[method] for method in methods],
    )
    bars[-1].set_hatch("//")
    axes[0, 0].errorbar(
        positions,
        values,
        yerr=np.vstack([low, high]),
        fmt="none",
        color="black",
        capsize=3,
    )
    axes[0, 0].set_xticks(
        positions,
        [DISPLAY_NAMES[method] for method in methods],
        rotation=18,
        ha="right",
    )
    axes[0, 0].set_ylabel("Normalized tree-Wasserstein")
    axes[0, 0].set_title("Primary metric (lower is better)")
    axes[0, 0].grid(axis="y", alpha=0.25)

    comparison_methods = [CURRENT_GRAPH, CALIBRATED_GRAPH, WEIGHT_FIRST_RESIDUAL]
    deltas = []
    error_low = []
    error_high = []
    for method in comparison_methods:
        row = _comparison(comparisons, BEST_CLUSTERING, method, primary)
        delta = float(row["mean_delta"])
        deltas.append(delta)
        error_low.append(delta - float(row["ci_2.5"]))
        error_high.append(float(row["ci_97.5"]) - delta)
    axes[0, 1].errorbar(
        np.arange(len(comparison_methods)),
        deltas,
        yerr=np.vstack([error_low, error_high]),
        fmt="o",
        markersize=9,
        color=COLORS[BEST_CLUSTERING],
        capsize=5,
    )
    axes[0, 1].axhline(0, color="black", linewidth=1)
    axes[0, 1].set_xticks(
        np.arange(len(comparison_methods)),
        [f"Cluster − {DISPLAY_NAMES[method]}" for method in comparison_methods],
        rotation=15,
        ha="right",
    )
    axes[0, 1].set_ylabel("Paired difference")
    axes[0, 1].set_title("Tree-Wasserstein paired bootstrap")
    axes[0, 1].grid(axis="y", alpha=0.25)

    pareto_methods = [
        CURRENT_GRAPH,
        CALIBRATED_GRAPH,
        WEIGHT_FIRST_RESIDUAL,
        BEST_CLUSTERING,
    ]
    for method in pareto_methods:
        axes[1, 0].scatter(
            _summary_value(summary, method, "quantile_balanced_mae"),
            _summary_value(summary, method, primary),
            s=140,
            color=COLORS[method],
            label=DISPLAY_NAMES[method],
        )
    axes[1, 0].set_xlabel("Quantile-balanced MAE (lower is better)")
    axes[1, 0].set_ylabel("Normalized tree-Wasserstein")
    axes[1, 0].set_title("Phylogenetic quality versus tail accuracy")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    for method in pareto_methods:
        axes[1, 1].scatter(
            _summary_value(summary, method, "log_neff_error"),
            _summary_value(summary, method, primary),
            s=140,
            color=COLORS[method],
            label=DISPLAY_NAMES[method],
        )
    axes[1, 1].set_xlabel("Absolute log-Neff error (lower is better)")
    axes[1, 1].set_ylabel("Normalized tree-Wasserstein")
    axes[1, 1].set_title("Phylogenetic quality versus Neff")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    result_dir: str | Path,
    report_path: str | Path,
    rooting_summary_path: str | Path,
) -> dict:
    result_dir = Path(result_dir)
    report_path = Path(report_path)
    protocol = json.loads((result_dir / "protocol.json").read_text())
    metadata = json.loads((result_dir / "summary_metadata.json").read_text())
    if metadata["families_evaluated"] != 240 or metadata["current_test_was_used"]:
        raise AssertionError("A complete leakage-free development comparison is required")
    summary = pd.read_csv(result_dir / "metrics_summary.csv")
    comparisons = pd.read_csv(result_dir / "paired_comparisons.csv")
    selected = pd.read_csv(result_dir / "best_config_by_fold.csv")
    rooting = pd.read_csv(rooting_summary_path)
    plot_path = result_dir / "clustering_tree_wasserstein_comparison.png"
    _save_plot(summary, comparisons, plot_path)

    cluster_vs_residual = _comparison(
        comparisons,
        BEST_CLUSTERING,
        WEIGHT_FIRST_RESIDUAL,
        "normalized_tree_wasserstein",
    )
    cluster_vs_residual_mae = _comparison(
        comparisons,
        BEST_CLUSTERING,
        WEIGHT_FIRST_RESIDUAL,
        "mae",
    )
    cluster_vs_residual_tail = _comparison(
        comparisons,
        BEST_CLUSTERING,
        WEIGHT_FIRST_RESIDUAL,
        "quantile_balanced_mae",
    )
    cluster_vs_residual_neff = _comparison(
        comparisons,
        BEST_CLUSTERING,
        WEIGHT_FIRST_RESIDUAL,
        "log_neff_error",
    )
    methods = [
        UNIFORM,
        COMPONENT_CLUSTERING,
        CURRENT_GRAPH,
        CALIBRATED_GRAPH,
        WEIGHT_FIRST_RESIDUAL,
        BEST_CLUSTERING,
        ORACLE_CLUSTERING,
    ]
    rows = [
        "# Сильный кластерный baseline по Tree-Wasserstein",
        "",
        "## Главный результат",
        "",
        (
            "После nested-поиска способа идентичности, схемы весов, порога и "
            "степени калибровки кластеринг стал лучшим методом по основной "
            "филогенетической метрике."
        ),
        (
            f"Best clustering: **{_fmt(_summary_value(summary, BEST_CLUSTERING, 'normalized_tree_wasserstein'))}**; "
            f"weight-first residual: **{_fmt(_summary_value(summary, WEIGHT_FIRST_RESIDUAL, 'normalized_tree_wasserstein'))}**."
        ),
        (
            f"Cluster − residual: Δ **{_fmt(cluster_vs_residual['mean_delta'])}**, "
            f"95% CI [{_fmt(cluster_vs_residual['ci_2.5'])}; "
            f"{_fmt(cluster_vs_residual['ci_97.5'])}]."
        ),
        (
            "Это не общий победитель: кластеринг заметно хуже восстанавливает "
            "крайние веса и Neff. Вывод зависит от того, какая цель считается "
            "основной."
        ),
        "",
        "## Метрики",
        "",
        (
            "| Метод | Tree-Wasserstein ↓ | Tree skill ↑ | MAE ↓ | MAE skill ↑ | "
            "Balanced MAE ↓ | Log-Neff ↓ |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        rows.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_fmt(_summary_value(summary, method, 'normalized_tree_wasserstein'))} | "
            f"{_fmt(_summary_value(summary, method, 'tree_wasserstein_skill'))} | "
            f"{_fmt(_summary_value(summary, method, 'mae'))} | "
            f"{_fmt(_summary_value(summary, method, 'mae_skill'))} | "
            f"{_fmt(_summary_value(summary, method, 'quantile_balanced_mae'))} | "
            f"{_fmt(_summary_value(summary, method, 'log_neff_error'))} |"
        )
    rows.extend(
        [
            "",
            "`*` Oracle выбирает конфигурацию по истинным весам каждого outer-семейства и не является допустимым методом.",
            "",
            "## Что было выбрано внутри folds",
            "",
            (
                "Проверено "
                f"**{protocol['candidate_configs_per_family']}** конфигураций на семейство: "
                "две идентичности, три схемы весов, 21 порог и 12 степеней."
            ),
            "",
            "| Fold | Идентичность | Веса | Порог | Степень | Inner Tree-W |",
            "|---:|---|---|---:|---:|---:|",
        ]
    )
    for row in selected.itertuples(index=False):
        rows.append(
            f"| {int(row.outer_fold)} | {row.identity_mode} | "
            f"{row.weighting_mode} | {_fmt(row.threshold, 2)} | "
            f"{_fmt(row.power, 2)} | "
            f"{_fmt(row.normalized_tree_wasserstein_mean)} |"
        )
    rows.extend(
        [
            "",
            (
                "Во всех folds выиграла идентичность без позиций с гэпами. "
                "Веса были сильно сглажены степенью 0,25–0,50; это и объясняет, "
                "почему обычный connected-components baseline был значительно слабее."
            ),
            "",
            "## Парное сравнение с weight-first residual",
            "",
            "| Метрика | Cluster − residual | 95% CI | Вывод |",
            "|---|---:|---:|---|",
            (
                f"| Tree-Wasserstein | {_fmt(cluster_vs_residual['mean_delta'])} | "
                f"[{_fmt(cluster_vs_residual['ci_2.5'])}; {_fmt(cluster_vs_residual['ci_97.5'])}] | кластеринг лучше |"
            ),
            (
                f"| MAE | {_fmt(cluster_vs_residual_mae['mean_delta'])} | "
                f"[{_fmt(cluster_vs_residual_mae['ci_2.5'])}; {_fmt(cluster_vs_residual_mae['ci_97.5'])}] | кластеринг лучше |"
            ),
            (
                f"| Quantile-balanced MAE | {_fmt(cluster_vs_residual_tail['mean_delta'])} | "
                f"[{_fmt(cluster_vs_residual_tail['ci_2.5'])}; {_fmt(cluster_vs_residual_tail['ci_97.5'])}] | кластеринг хуже |"
            ),
            (
                f"| Log-Neff | {_fmt(cluster_vs_residual_neff['mean_delta'])} | "
                f"[{_fmt(cluster_vs_residual_neff['ci_2.5'])}; {_fmt(cluster_vs_residual_neff['ci_97.5'])}] | кластеринг хуже |"
            ),
            "",
            "## Насколько результат близок к пределу",
            "",
        ]
    )
    rooting_values = []
    for method in ("gsc94_as_is_vs_midpoint", "gsc94_first_leaf_vs_midpoint"):
        value = rooting[
            rooting["method_name"].eq(method)
            & rooting["metric"].eq("normalized_tree_wasserstein")
        ]["mean"]
        if len(value) != 1:
            raise AssertionError("Missing rooting variability")
        rooting_values.append(float(value.iloc[0]))
    rooting_mean = float(np.mean(rooting_values))
    cluster_primary = _summary_value(summary, BEST_CLUSTERING, "normalized_tree_wasserstein")
    rows.extend(
        [
            (
                f"Best nested clustering всё ещё имеет ошибку примерно в "
                f"**{_fmt(cluster_primary / rooting_mean, 1)} раза** выше наблюдаемой "
                "вариативности из-за rooting."
            ),
            (
                f"Недопустимый per-family oracle достигает "
                f"**{_fmt(_summary_value(summary, ORACLE_CLUSTERING, 'normalized_tree_wasserstein'))}**. "
                "Большой разрыв с nested-вариантом показывает, что оптимальная "
                "сила сглаживания зависит от семейства."
            ),
            "",
            "## Ограничения",
            "",
            (
                "Кластеринг получил PANDIT reference MSA — максимально благоприятный "
                "вход, связанный с построением эталонного дерева. Это осознанный "
                "best-case baseline, а не равенство входных условий с MSA-free моделью."
            ),
            (
                "Результат остаётся development outer-CV. Test-60 не использованы. "
                "Oracle приведён только как диагностическая граница."
            ),
            "",
            "## Научный вывод и следующий шаг",
            "",
            (
                "Если основной целью объявлен Tree-Wasserstein, текущая learned-модель "
                "пока не превосходит сильный кластерный baseline. Новый кандидат должен "
                "дать Tree-Wasserstein ниже 0,0792, одновременно не ухудшая tail MAE и Neff."
            ),
            (
                "Практически полезный следующий эксперимент — прямой tree-Wasserstein "
                "loss плюс tail/Neff constraints. Кластерные веса можно использовать как "
                "auxiliary teacher, сохраняя MSA-free применение модели."
            ),
        ]
    )
    report_path.write_text("\n".join(rows) + "\n")
    interpretation = {
        "valid_primary_winner": BEST_CLUSTERING,
        "best_clustering_primary": cluster_primary,
        "residual_primary": _summary_value(
            summary,
            WEIGHT_FIRST_RESIDUAL,
            "normalized_tree_wasserstein",
        ),
        "clustering_beats_residual_primary": bool(
            cluster_vs_residual["ci_97.5"] < 0
        ),
        "clustering_fails_tail_constraint": bool(
            cluster_vs_residual_tail["ci_2.5"] > 0
        ),
        "clustering_fails_neff_constraint": bool(
            cluster_vs_residual_neff["ci_2.5"] > 0
        ),
        "oracle_is_valid_comparator": False,
        "current_test_was_used": False,
    }
    (result_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2)
    )
    return interpretation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--rooting-summary", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.result_dir, args.report, args.rooting_summary),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
