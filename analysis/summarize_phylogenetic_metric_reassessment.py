from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.run_phylogenetic_metric_reassessment import (
    CALIBRATED_GRAPH,
    CURRENT_GRAPH,
    MODEL_METHODS,
    UNIFORM,
    WEIGHT_FIRST_RESIDUAL,
)


DISPLAY_NAMES = {
    UNIFORM: "Uniform weights",
    CURRENT_GRAPH: "Current graph",
    CALIBRATED_GRAPH: "Calibrated graph",
    WEIGHT_FIRST_RESIDUAL: "Weight-first residual",
    "gsc94_as_is_vs_midpoint": "GSC94 as-is vs midpoint",
    "gsc94_first_leaf_vs_midpoint": "GSC94 first-leaf vs midpoint",
}
COLORS = {
    UNIFORM: "#94a3b8",
    CURRENT_GRAPH: "#64748b",
    CALIBRATED_GRAPH: "#2563eb",
    WEIGHT_FIRST_RESIDUAL: "#dc2626",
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
        summary["method_name"].eq(method)
        & summary["metric"].eq(metric)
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


def _save_plots(
    summary: pd.DataFrame,
    rooting_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    methods = (UNIFORM, *MODEL_METHODS)
    positions = np.arange(len(methods))
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))

    metric = "normalized_tree_wasserstein"
    values = np.asarray(
        [_summary_value(summary, method, metric) for method in methods]
    )
    lower = values - np.asarray(
        [_summary_value(summary, method, metric, "ci_2.5") for method in methods]
    )
    upper = np.asarray(
        [_summary_value(summary, method, metric, "ci_97.5") for method in methods]
    ) - values
    axes[0, 0].bar(
        positions,
        values,
        color=[COLORS[method] for method in methods],
    )
    axes[0, 0].errorbar(
        positions,
        values,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        color="black",
        capsize=4,
    )
    axes[0, 0].set_xticks(
        positions,
        [DISPLAY_NAMES[method] for method in methods],
        rotation=15,
        ha="right",
    )
    axes[0, 0].set_ylabel("Normalized tree-Wasserstein")
    axes[0, 0].set_title("Primary phylogenetic metric (lower is better)")
    axes[0, 0].grid(axis="y", alpha=0.25)

    for method in MODEL_METHODS:
        axes[0, 1].scatter(
            _summary_value(summary, method, "quantile_balanced_mae"),
            _summary_value(summary, method, metric),
            s=130,
            color=COLORS[method],
            label=DISPLAY_NAMES[method],
        )
    axes[0, 1].set_xlabel("Quantile-balanced MAE (lower is better)")
    axes[0, 1].set_ylabel("Normalized tree-Wasserstein")
    axes[0, 1].set_title("Pareto trade-off")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend()

    width = 0.36
    tree_skill = [
        _summary_value(summary, method, "tree_wasserstein_skill")
        for method in methods
    ]
    mae_skill = [
        _summary_value(summary, method, "mae_skill")
        for method in methods
    ]
    axes[1, 0].bar(
        positions - width / 2,
        tree_skill,
        width=width,
        color="#22c55e",
        label="Tree-Wasserstein skill",
    )
    axes[1, 0].bar(
        positions + width / 2,
        mae_skill,
        width=width,
        color="#f59e0b",
        label="MAE skill",
    )
    axes[1, 0].axhline(0, color="black", linewidth=1)
    axes[1, 0].set_xticks(
        positions,
        [DISPLAY_NAMES[method] for method in methods],
        rotation=15,
        ha="right",
    )
    axes[1, 0].set_ylabel("Skill vs uniform")
    axes[1, 0].set_title("Improvement over the trivial predictor")
    axes[1, 0].legend()
    axes[1, 0].grid(axis="y", alpha=0.25)

    comparison_methods = [
        CURRENT_GRAPH,
        CALIBRATED_GRAPH,
        WEIGHT_FIRST_RESIDUAL,
        "gsc94_as_is_vs_midpoint",
        "gsc94_first_leaf_vs_midpoint",
    ]
    comparison_values = [
        _summary_value(summary, method, metric)
        if method in methods
        else _summary_value(rooting_summary, method, metric)
        for method in comparison_methods
    ]
    axes[1, 1].bar(
        np.arange(len(comparison_methods)),
        comparison_values,
        color=["#64748b", "#2563eb", "#dc2626", "#a855f7", "#c084fc"],
    )
    axes[1, 1].set_xticks(
        np.arange(len(comparison_methods)),
        [DISPLAY_NAMES[method] for method in comparison_methods],
        rotation=18,
        ha="right",
    )
    axes[1, 1].set_ylabel("Normalized tree-Wasserstein")
    axes[1, 1].set_title("Model error versus rooting variability")
    axes[1, 1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        output_dir / "phylogenetic_metric_reassessment.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def summarize(result_dir: str | Path, report_path: str | Path) -> dict:
    result_dir = Path(result_dir)
    report_path = Path(report_path)
    metadata = json.loads((result_dir / "summary_metadata.json").read_text())
    protocol = json.loads((result_dir / "protocol.json").read_text())
    if (
        metadata["families_evaluated"] != 240
        or metadata["reference_trees_verified"] != 240
        or metadata["current_test_was_used"]
    ):
        raise AssertionError("A complete leakage-free reassessment is required")
    summary = pd.read_csv(result_dir / "phylogenetic_metrics_summary.csv")
    comparisons = pd.read_csv(result_dir / "paired_comparisons.csv")
    rooting_summary = pd.read_csv(
        result_dir / "reference_rooting_variability_summary.csv"
    )
    _save_plots(summary, rooting_summary, result_dir)

    calibrated_tree = _comparison(
        comparisons,
        CALIBRATED_GRAPH,
        CURRENT_GRAPH,
        "normalized_tree_wasserstein",
    )
    residual_tree = _comparison(
        comparisons,
        WEIGHT_FIRST_RESIDUAL,
        CURRENT_GRAPH,
        "normalized_tree_wasserstein",
    )
    residual_vs_calibrated = _comparison(
        comparisons,
        WEIGHT_FIRST_RESIDUAL,
        CALIBRATED_GRAPH,
        "normalized_tree_wasserstein",
    )
    calibrated_quantile = _comparison(
        comparisons,
        CALIBRATED_GRAPH,
        CURRENT_GRAPH,
        "quantile_balanced_mae",
    )
    residual_quantile = _comparison(
        comparisons,
        WEIGHT_FIRST_RESIDUAL,
        CURRENT_GRAPH,
        "quantile_balanced_mae",
    )
    calibrated_neff = _comparison(
        comparisons,
        CALIBRATED_GRAPH,
        CURRENT_GRAPH,
        "log_neff_error",
    )
    residual_neff = _comparison(
        comparisons,
        WEIGHT_FIRST_RESIDUAL,
        CURRENT_GRAPH,
        "log_neff_error",
    )

    rows = [
        "# Переоценка моделей по филогенетически осмысленным метрикам",
        "",
        "## Короткий вывод",
        "",
        (
            "Новая основная метрика подтверждает, что calibrated graph и "
            "weight-first residual лучше current graph распределяют массу "
            "по эталонному дереву. Между двумя новыми вариантами различия нет."
        ),
        (
            f"Residual − current graph: Δ normalized tree-Wasserstein "
            f"**{_fmt(residual_tree['mean_delta'])}**, 95% CI "
            f"[{_fmt(residual_tree['ci_2.5'])}; "
            f"{_fmt(residual_tree['ci_97.5'])}]."
        ),
        (
            "Однако обе новые модели достоверно ухудшают quantile-balanced "
            "MAE. Поэтому по заранее сформулированному Pareto-правилу ни одна "
            "модель пока не является окончательным победителем."
        ),
        "",
        "## Метрики",
        "",
        (
            "| Метод | Tree-Wasserstein ↓ | Tree skill ↑ | MAE skill ↑ | "
            "Quantile-balanced MAE ↓ | Log-Neff error ↓ |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in (UNIFORM, *MODEL_METHODS):
        rows.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_fmt(_summary_value(summary, method, 'normalized_tree_wasserstein'))} | "
            f"{_fmt(_summary_value(summary, method, 'tree_wasserstein_skill'))} | "
            f"{_fmt(_summary_value(summary, method, 'mae_skill'))} | "
            f"{_fmt(_summary_value(summary, method, 'quantile_balanced_mae'))} | "
            f"{_fmt(_summary_value(summary, method, 'log_neff_error'))} |"
        )
    rows.extend(
        [
            "",
            "## Парные сравнения с current graph",
            "",
            "| Модель | Метрика | Δ | 95% CI | Решение |",
            "|---|---|---:|---:|---|",
        ]
    )
    comparisons_to_report = (
        (CALIBRATED_GRAPH, "tree-Wasserstein", calibrated_tree, "лучше"),
        (WEIGHT_FIRST_RESIDUAL, "tree-Wasserstein", residual_tree, "лучше"),
        (
            CALIBRATED_GRAPH,
            "quantile-balanced MAE",
            calibrated_quantile,
            "хуже",
        ),
        (
            WEIGHT_FIRST_RESIDUAL,
            "quantile-balanced MAE",
            residual_quantile,
            "хуже",
        ),
        (CALIBRATED_GRAPH, "log-Neff", calibrated_neff, "хуже"),
        (
            WEIGHT_FIRST_RESIDUAL,
            "log-Neff",
            residual_neff,
            "различие не подтверждено",
        ),
    )
    for method, metric_label, comparison, decision in comparisons_to_report:
        rows.append(
            f"| {DISPLAY_NAMES[method]} | {metric_label} | "
            f"{_fmt(comparison['mean_delta'])} | "
            f"[{_fmt(comparison['ci_2.5'])}; "
            f"{_fmt(comparison['ci_97.5'])}] | {decision} |"
        )
    rows.extend(
        [
            "",
            "## Uniform baseline",
            "",
            (
                "Все три модели достоверно лучше единичных весов. "
                f"Tree-Wasserstein skill: current graph "
                f"**{_fmt(_summary_value(summary, CURRENT_GRAPH, 'tree_wasserstein_skill'))}**, "
                f"calibrated graph "
                f"**{_fmt(_summary_value(summary, CALIBRATED_GRAPH, 'tree_wasserstein_skill'))}**, "
                f"residual "
                f"**{_fmt(_summary_value(summary, WEIGHT_FIRST_RESIDUAL, 'tree_wasserstein_skill'))}**."
            ),
            "",
            "## Вариативность эталона из-за rooting",
            "",
            (
                "| Вариант GSC94 относительно midpoint | "
                "Tree-Wasserstein | MAE | Quantile-balanced MAE | Log-Neff |"
            ),
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in (
        "gsc94_as_is_vs_midpoint",
        "gsc94_first_leaf_vs_midpoint",
    ):
        rows.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_fmt(_summary_value(rooting_summary, method, 'normalized_tree_wasserstein'))} | "
            f"{_fmt(_summary_value(rooting_summary, method, 'mae'))} | "
            f"{_fmt(_summary_value(rooting_summary, method, 'quantile_balanced_mae'))} | "
            f"{_fmt(_summary_value(rooting_summary, method, 'log_neff_error'))} |"
        )
    current_tree = _summary_value(
        summary,
        CURRENT_GRAPH,
        "normalized_tree_wasserstein",
    )
    rooting_tree = np.mean(
        [
            _summary_value(
                rooting_summary,
                "gsc94_as_is_vs_midpoint",
                "normalized_tree_wasserstein",
            ),
            _summary_value(
                rooting_summary,
                "gsc94_first_leaf_vs_midpoint",
                "normalized_tree_wasserstein",
            ),
        ]
    )
    rows.extend(
        [
            "",
            (
                f"Средняя ошибка current graph примерно в "
                f"**{_fmt(current_tree / rooting_tree, 1)} раза** больше "
                "наблюдаемой rooting-вариативности GSC94. Следовательно, "
                "модель ещё не приблизилась к уровню неопределённости эталона."
            ),
            (
                "Это только нижняя оценка шума: здесь не учтены bootstrap-деревья, "
                "другие выравнивания и повторная оценка длин ветвей."
            ),
            "",
            "## Интерпретация",
            "",
            (
                "Current graph и weight-first residual образуют Pareto-фронт. "
                "Residual лучше восстанавливает филогенетическое распределение "
                "массы и обычные веса, сохраняет Neff, но хуже работает с "
                "крайними весами. Current graph лучше сохраняет края, но хуже "
                "распределяет массу между ветвями дерева."
            ),
            (
                f"Residual и calibrated graph по tree-Wasserstein практически "
                f"равны: Δ {_fmt(residual_vs_calibrated['mean_delta'])}, 95% CI "
                f"[{_fmt(residual_vs_calibrated['ci_2.5'])}; "
                f"{_fmt(residual_vs_calibrated['ci_97.5'])}]."
            ),
            "",
            "## Следующий шаг",
            "",
            (
                "Следующее обучение следует проводить с дифференцируемым "
                "tree-Wasserstein loss по известным training-деревьям и "
                "отдельным quantile-balanced/tail loss. Дерево нужно только "
                "при обучении и оценке; применение модели останется MSA-free. "
                "Кандидат принимается только при улучшении tree-Wasserstein "
                "без ухудшения quantile-balanced MAE и log-Neff."
            ),
            "",
            "Текущие test-60 не использовались; результат остаётся development-CV.",
        ]
    )
    report_path.write_text("\n".join(rows) + "\n")
    interpretation = {
        "primary_metric": "normalized_tree_wasserstein",
        "best_primary_point_estimate": WEIGHT_FIRST_RESIDUAL,
        "residual_vs_calibrated_primary_difference": (
            residual_vs_calibrated.to_dict()
        ),
        "both_new_models_improve_primary_vs_current": bool(
            calibrated_tree["ci_97.5"] < 0
            and residual_tree["ci_97.5"] < 0
        ),
        "both_new_models_fail_quantile_constraint": bool(
            calibrated_quantile["ci_2.5"] > 0
            and residual_quantile["ci_2.5"] > 0
        ),
        "pareto_winner_exists": False,
        "current_test_was_used": False,
        "protocol": protocol,
    }
    (result_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2, default=float)
    )
    return interpretation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.result_dir, args.report),
            indent=2,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
