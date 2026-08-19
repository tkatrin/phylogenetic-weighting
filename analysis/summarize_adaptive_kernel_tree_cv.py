from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.run_adaptive_kernel_tree_cv import ENSEMBLE_METHOD
from analysis.run_clustering_tree_wasserstein_comparison import BEST_CLUSTERING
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
    ENSEMBLE_METHOD: "Adaptive kernel tree",
    BEST_CLUSTERING: "Best nested clustering",
}
COLORS = {
    UNIFORM: "#94a3b8",
    CURRENT_GRAPH: "#64748b",
    CALIBRATED_GRAPH: "#2563eb",
    WEIGHT_FIRST_RESIDUAL: "#dc2626",
    ENSEMBLE_METHOD: "#7c3aed",
    BEST_CLUSTERING: "#059669",
}
METHODS = tuple(DISPLAY_NAMES)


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


def _save_plot(
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    diagnostics: pd.DataFrame,
    path: Path,
) -> None:
    primary = "normalized_tree_wasserstein"
    positions = np.arange(len(METHODS))
    values = np.asarray(
        [_summary_value(summary, method, primary) for method in METHODS]
    )
    lower = values - np.asarray(
        [_summary_value(summary, method, primary, "ci_2.5") for method in METHODS]
    )
    upper = np.asarray(
        [_summary_value(summary, method, primary, "ci_97.5") for method in METHODS]
    ) - values

    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes[0, 0].bar(
        positions,
        values,
        color=[COLORS[method] for method in METHODS],
    )
    axes[0, 0].errorbar(
        positions,
        values,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        color="black",
        capsize=3,
    )
    axes[0, 0].set_xticks(
        positions,
        [DISPLAY_NAMES[method] for method in METHODS],
        rotation=18,
        ha="right",
    )
    axes[0, 0].set_ylabel("Normalized Tree-Wasserstein")
    axes[0, 0].set_title("Primary metric (lower is better)")
    axes[0, 0].grid(axis="y", alpha=0.25)

    comparison_methods = [CURRENT_GRAPH, CALIBRATED_GRAPH, WEIGHT_FIRST_RESIDUAL, BEST_CLUSTERING]
    deltas = []
    error_low = []
    error_high = []
    for method in comparison_methods:
        row = _comparison(comparisons, ENSEMBLE_METHOD, method, primary)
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
        color=COLORS[ENSEMBLE_METHOD],
        capsize=5,
    )
    axes[0, 1].axhline(0, color="black", linewidth=1)
    axes[0, 1].set_xticks(
        np.arange(len(comparison_methods)),
        [f"New - {DISPLAY_NAMES[method]}" for method in comparison_methods],
        rotation=15,
        ha="right",
    )
    axes[0, 1].set_ylabel("Paired family difference")
    axes[0, 1].set_title("Tree-Wasserstein paired bootstrap")
    axes[0, 1].grid(axis="y", alpha=0.25)

    pareto_methods = [CURRENT_GRAPH, CALIBRATED_GRAPH, WEIGHT_FIRST_RESIDUAL, ENSEMBLE_METHOD, BEST_CLUSTERING]
    for method in pareto_methods:
        axes[1, 0].scatter(
            _summary_value(summary, method, "quantile_balanced_mae"),
            _summary_value(summary, method, primary),
            s=150,
            color=COLORS[method],
            label=DISPLAY_NAMES[method],
        )
        axes[1, 1].scatter(
            _summary_value(summary, method, "log_neff_error"),
            _summary_value(summary, method, primary),
            s=150,
            color=COLORS[method],
            label=DISPLAY_NAMES[method],
        )
    axes[1, 0].set_xlabel("Quantile-balanced MAE (lower is better)")
    axes[1, 0].set_ylabel("Normalized Tree-Wasserstein")
    axes[1, 0].set_title("Tree geometry versus tail accuracy")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].set_xlabel("Absolute log-Neff error (lower is better)")
    axes[1, 1].set_ylabel("Normalized Tree-Wasserstein")
    axes[1, 1].set_title("Tree geometry versus Neff")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    averaged = diagnostics.groupby("FAM", as_index=False).mean(numeric_only=True)
    parameter_columns = [
        "threshold",
        "softness",
        "alpha",
        "bandwidth",
        "neighbor_mixture",
        "residual_scale",
    ]
    parameter_summary = averaged[parameter_columns].agg(["mean", "std", "min", "max"]).T
    parameter_summary.to_csv(path.parent / "learned_parameter_summary.csv")


def summarize(result_dir: str | Path, report_path: str | Path) -> dict:
    result_dir = Path(result_dir)
    report_path = Path(report_path)
    metadata = json.loads((result_dir / "summary_metadata.json").read_text())
    protocol = json.loads((result_dir / "protocol.json").read_text())
    if (
        metadata["families_evaluated"] != 240
        or metadata["complete_outer_folds"] != [0, 1, 2, 3, 4]
        or metadata["complete_seeds"] != [42, 43, 44, 45, 46]
        or metadata["current_test_was_used"]
    ):
        raise AssertionError("Full leakage-free 240-family result required")

    summary = pd.read_csv(result_dir / "tree_metrics_summary.csv")
    comparisons = pd.read_csv(result_dir / "paired_comparisons.csv")
    diagnostics = pd.read_csv(result_dir / "family_diagnostics.csv")
    runtime = pd.read_csv(result_dir / "outer_runtime.csv")
    selections = [
        json.loads(path.read_text())
        for path in sorted(result_dir.glob("fold_*/selection.json"))
    ]
    inner_runtime = pd.concat(
        [
            pd.read_csv(path)
            for path in sorted(result_dir.glob("fold_*/inner_training_runtime.csv"))
        ],
        ignore_index=True,
    )
    plot_path = result_dir / "adaptive_kernel_tree_cv.png"
    _save_plot(summary, comparisons, diagnostics, plot_path)

    new_vs_residual = _comparison(
        comparisons, ENSEMBLE_METHOD, WEIGHT_FIRST_RESIDUAL, "normalized_tree_wasserstein"
    )
    new_vs_cluster = _comparison(
        comparisons, ENSEMBLE_METHOD, BEST_CLUSTERING, "normalized_tree_wasserstein"
    )
    new_vs_residual_mae = _comparison(
        comparisons, ENSEMBLE_METHOD, WEIGHT_FIRST_RESIDUAL, "mae"
    )
    new_vs_residual_balanced = _comparison(
        comparisons, ENSEMBLE_METHOD, WEIGHT_FIRST_RESIDUAL, "quantile_balanced_mae"
    )
    new_vs_residual_neff = _comparison(
        comparisons, ENSEMBLE_METHOD, WEIGHT_FIRST_RESIDUAL, "log_neff_error"
    )
    selected_counts = pd.Series(
        [selection["selected_objective"] for selection in selections]
    ).value_counts()
    outer_training_seconds = float(runtime["training_seconds"].sum())
    inner_training_seconds = float(inner_runtime["training_seconds"].sum())
    mean_forward_seconds = float(
        diagnostics.groupby(["FAM", "seed"])["forward_seconds"].sum().mean()
    )
    averaged_diagnostics = diagnostics.groupby("FAM", as_index=False).mean(
        numeric_only=True
    )
    mean_alpha = float(averaged_diagnostics["alpha"].mean())
    mean_mixture = float(averaged_diagnostics["neighbor_mixture"].mean())
    mean_residual_scale = float(averaged_diagnostics["residual_scale"].mean())

    rows = [
        "# Adaptive kernel model, напрямую обученная под Tree-Wasserstein",
        "",
        "## Главный результат",
        "",
        (
            "Новая модель улучшила прежний weight-first residual по основной "
            "метрике, но не превзошла сильный кластерный baseline с reference MSA."
        ),
        (
            f"Adaptive kernel: **{_fmt(_summary_value(summary, ENSEMBLE_METHOD, 'normalized_tree_wasserstein'))}**; "
            f"weight-first residual: **{_fmt(_summary_value(summary, WEIGHT_FIRST_RESIDUAL, 'normalized_tree_wasserstein'))}**; "
            f"best clustering: **{_fmt(_summary_value(summary, BEST_CLUSTERING, 'normalized_tree_wasserstein'))}**."
        ),
        (
            f"New − residual: Δ **{_fmt(new_vs_residual['mean_delta'])}**, "
            f"95% CI [{_fmt(new_vs_residual['ci_2.5'])}; {_fmt(new_vs_residual['ci_97.5'])}]."
        ),
        (
            f"New − clustering: Δ **+{_fmt(new_vs_cluster['mean_delta'])}**, "
            f"95% CI [{_fmt(new_vs_cluster['ci_2.5'])}; {_fmt(new_vs_cluster['ci_97.5'])}]."
        ),
        "",
        "## Почему выбрана эта архитектура",
        "",
        (
            "Победивший baseline был основан на локальной плотности соседей, поэтому "
            "наиболее содержательное продолжение — не ещё один универсальный MLP/GNN, "
            "а его дифференцируемый аналог. Модель для каждого семейства обучаемо "
            "выбирает порог, мягкость, ширину RBF-ядра, степень обратной плотности и "
            "смесь двух оценок плотности. Небольшая residue-aware голова добавляет "
            "центрированную поправку."
        ),
        (
            "Функция потерь использует замкнутую формулу Tree-Wasserstein по ветвям "
            "PANDIT-дерева. Дерево требуется только при обучении; при применении нужны "
            "только SaAMPLIFY-эмбеддинги и семейство последовательностей."
        ),
        "",
        "## Метрики на 240 outer-held-out development-семействах",
        "",
        "| Метод | Tree-W ↓ | Tree skill ↑ | MAE ↓ | Balanced MAE ↓ | Log-Neff ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        rows.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_fmt(_summary_value(summary, method, 'normalized_tree_wasserstein'))} | "
            f"{_fmt(_summary_value(summary, method, 'tree_wasserstein_skill'))} | "
            f"{_fmt(_summary_value(summary, method, 'mae'))} | "
            f"{_fmt(_summary_value(summary, method, 'quantile_balanced_mae'))} | "
            f"{_fmt(_summary_value(summary, method, 'log_neff_error'))} |"
        )
    rows.extend(
        [
            "",
            "## Цена улучшения",
            "",
            (
                f"Обычный MAE относительно residual изменился на {_fmt(new_vs_residual_mae['mean_delta'])} "
                f"(95% CI [{_fmt(new_vs_residual_mae['ci_2.5'])}; {_fmt(new_vs_residual_mae['ci_97.5'])}])."
            ),
            (
                f"Quantile-balanced MAE ухудшился на +{_fmt(new_vs_residual_balanced['mean_delta'])} "
                f"(95% CI [{_fmt(new_vs_residual_balanced['ci_2.5'])}; {_fmt(new_vs_residual_balanced['ci_97.5'])}]), "
                f"а log-Neff — на +{_fmt(new_vs_residual_neff['mean_delta'])} "
                f"(95% CI [{_fmt(new_vs_residual_neff['ci_2.5'])}; {_fmt(new_vs_residual_neff['ci_97.5'])}])."
            ),
            (
                "Следовательно, это лучший из проверенных learned-методов именно для "
                "Tree-Wasserstein, но не универсальный победитель по всем свойствам весов."
            ),
            "",
            "## Nested-CV и воспроизводимость",
            "",
            "| Fold | Выбранная цель | Эпохи | Inner score |",
            "|---:|---|---:|---:|",
        ]
    )
    for selection in selections:
        rows.append(
            f"| {selection['outer_fold']} | {selection['selected_objective']} | "
            f"{selection['selected_epochs']} | {_fmt(selection['selection_score'])} |"
        )
    rows.extend(
        [
            "",
            (
                f"Сбалансированная цель выбрана в {int(selected_counts.get('balanced', 0))}/5 folds, "
                f"основная — в {int(selected_counts.get('primary', 0))}/5. "
                "Выбор цели и числа эпох выполнен только на inner-validation."
            ),
            (
                f"Средняя обученная степень обратной плотности: {_fmt(mean_alpha, 3)}, "
                f"средняя доля порогового ядра: {_fmt(mean_mixture, 3)}. Это согласуется "
                "с ранее найденным сильным сглаживанием кластерных весов. Масштаб "
                f"residue-aware поправки достиг {_fmt(mean_residual_scale, 3)} при верхней "
                "границе 0,500, то есть это ограничение оказалось активным."
            ),
            (
                f"Обучение голов: inner-поиск {_fmt(inner_training_seconds / 60, 1)} мин, "
                f"25 outer-моделей {_fmt(outer_training_seconds / 60, 1)} мин на Apple GPU. "
                f"Средний forward одной головы на семейство — {_fmt(mean_forward_seconds * 1000, 2)} мс "
                "без времени SaAMPLIFY."
            ),
            "",
            "## Ограничения",
            "",
            "- Это повторное исследование на development-240; test-60 намеренно не тронуты.",
            "- Архитектура была выбрана после просмотра прошлых результатов, поэтому окончательное подтверждение нужно делать на новых семействах.",
            "- Кластеринг получает reference MSA, а learned-модель его не получает; это сильное преимущество baseline.",
            "- Для инференса всё ещё нужно сначала получить SaAMPLIFY-эмбеддинги; приведённое время относится только к обученной голове.",
            "",
            "## Вывод",
            "",
            (
                "Гипотеза подтвердилась частично: дифференцируемая модель локальной "
                "плотности лучше прежней нейросети согласует массу с деревом. Но разрыв "
                "до MSA-кластеринга не закрыт, а улучшение Tree-Wasserstein сопровождается "
                "ухудшением хвостовых весов и Neff. Следующий честный шаг — не продолжать "
                "перебирать архитектуры на этих 240 семействах, а зафиксировать модель и "
                "сравнить её с кластерингом на новых внешних семействах."
            ),
        ]
    )
    report_path.write_text("\n".join(rows) + "\n")

    interpretation = {
        "model": ENSEMBLE_METHOD,
        "primary_metric": "normalized_tree_wasserstein",
        "new_value": _summary_value(summary, ENSEMBLE_METHOD, "normalized_tree_wasserstein"),
        "residual_value": _summary_value(summary, WEIGHT_FIRST_RESIDUAL, "normalized_tree_wasserstein"),
        "clustering_value": _summary_value(summary, BEST_CLUSTERING, "normalized_tree_wasserstein"),
        "new_minus_residual": float(new_vs_residual["mean_delta"]),
        "new_minus_residual_ci": [float(new_vs_residual["ci_2.5"]), float(new_vs_residual["ci_97.5"])],
        "new_minus_clustering": float(new_vs_cluster["mean_delta"]),
        "new_minus_clustering_ci": [float(new_vs_cluster["ci_2.5"]), float(new_vs_cluster["ci_97.5"])],
        "development_families": metadata["families_evaluated"],
        "test_was_used": metadata["current_test_was_used"],
        "verdict": "best learned Tree-Wasserstein, but clustering remains better",
        "protocol": protocol,
    }
    (result_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2, ensure_ascii=False)
    )
    return interpretation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.result_dir, args.report), indent=2))


if __name__ == "__main__":
    main()
