from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.phylo_local import bootstrap_mean_ci, paired_bootstrap
from analysis.phylogenetic_weight_metrics import PHYLOGENETIC_METRIC_NAMES
from analysis.run_adaptive_kernel_tree_cv import ENSEMBLE_METHOD as ADAPTIVE
from analysis.run_clustering_tree_wasserstein_comparison import BEST_CLUSTERING
from analysis.run_multiscale_hierarchy_tree_cv import ENSEMBLE_METHOD as MULTISCALE
from analysis.run_phylogenetic_metric_reassessment import (
    CALIBRATED_GRAPH,
    CURRENT_GRAPH,
    UNIFORM,
    WEIGHT_FIRST_RESIDUAL,
)


DISPLAY_NAMES = {
    UNIFORM: "Uniform",
    CURRENT_GRAPH: "Current graph",
    CALIBRATED_GRAPH: "Calibrated graph",
    WEIGHT_FIRST_RESIDUAL: "Weight-first residual",
    ADAPTIVE: "Adaptive kernel",
    MULTISCALE: "Multiscale hierarchy",
    BEST_CLUSTERING: "Best clustering + MSA",
}
COLORS = {
    UNIFORM: "#94a3b8",
    CURRENT_GRAPH: "#64748b",
    CALIBRATED_GRAPH: "#2563eb",
    WEIGHT_FIRST_RESIDUAL: "#dc2626",
    ADAPTIVE: "#7c3aed",
    MULTISCALE: "#ea580c",
    BEST_CLUSTERING: "#059669",
}
METHODS = tuple(DISPLAY_NAMES)


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _value(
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


def _aggregate(evaluation: pd.DataFrame) -> pd.DataFrame:
    records = []
    for method, group in evaluation.groupby("method_name", sort=False):
        for metric in PHYLOGENETIC_METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(values, n_boot=8000, seed=42)
            records.append(
                {
                    "method_name": method,
                    "metric": metric,
                    "n_families": len(values),
                    "mean": mean,
                    "median": float(np.median(values)),
                    "ci_2.5": low,
                    "ci_97.5": high,
                }
            )
    return pd.DataFrame(records)


def _save_plot(
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    confirmatory: pd.DataFrame,
    target_components: pd.DataFrame,
    learned_components: np.ndarray,
    path: Path,
) -> None:
    primary = "normalized_tree_wasserstein"
    positions = np.arange(len(METHODS))
    values = np.asarray([_value(summary, method, primary) for method in METHODS])
    low = values - np.asarray(
        [_value(summary, method, primary, "ci_2.5") for method in METHODS]
    )
    high = np.asarray(
        [_value(summary, method, primary, "ci_97.5") for method in METHODS]
    ) - values
    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes[0, 0].bar(
        positions, values, color=[COLORS[method] for method in METHODS]
    )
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
        [DISPLAY_NAMES[method] for method in METHODS],
        rotation=18,
        ha="right",
    )
    axes[0, 0].set_ylabel("Normalized Tree-Wasserstein")
    axes[0, 0].set_title("All 240 development families")
    axes[0, 0].grid(axis="y", alpha=0.25)

    opponents = [WEIGHT_FIRST_RESIDUAL, ADAPTIVE, BEST_CLUSTERING]
    deltas = []
    error_low = []
    error_high = []
    for opponent in opponents:
        row = _comparison(comparisons, MULTISCALE, opponent, primary)
        delta = float(row["mean_delta"])
        deltas.append(delta)
        error_low.append(delta - float(row["ci_2.5"]))
        error_high.append(float(row["ci_97.5"]) - delta)
    axes[0, 1].errorbar(
        np.arange(len(opponents)),
        deltas,
        yerr=np.vstack([error_low, error_high]),
        fmt="o",
        markersize=9,
        capsize=5,
        color=COLORS[MULTISCALE],
    )
    axes[0, 1].axhline(0, color="black", linewidth=1)
    axes[0, 1].set_xticks(
        np.arange(len(opponents)),
        [f"New - {DISPLAY_NAMES[method]}" for method in opponents],
        rotation=15,
        ha="right",
    )
    axes[0, 1].set_ylabel("Paired family difference")
    axes[0, 1].set_title("Full paired bootstrap; lower is better")
    axes[0, 1].grid(axis="y", alpha=0.25)

    confirmation_methods = [WEIGHT_FIRST_RESIDUAL, ADAPTIVE, MULTISCALE, BEST_CLUSTERING]
    confirmation_values = [
        _value(confirmatory, method, primary) for method in confirmation_methods
    ]
    axes[1, 0].bar(
        np.arange(len(confirmation_methods)),
        confirmation_values,
        color=[COLORS[method] for method in confirmation_methods],
    )
    axes[1, 0].set_xticks(
        np.arange(len(confirmation_methods)),
        [DISPLAY_NAMES[method] for method in confirmation_methods],
        rotation=16,
        ha="right",
    )
    axes[1, 0].set_ylabel("Normalized Tree-Wasserstein")
    axes[1, 0].set_title("Folds 1-4 only; pilot fold excluded")
    axes[1, 0].grid(axis="y", alpha=0.25)

    target = target_components["macro_family_mass_fraction"].to_numpy()
    x = np.arange(len(target))
    width = 0.38
    axes[1, 1].bar(x - width / 2, target, width, label="True GSC decomposition")
    axes[1, 1].bar(
        x + width / 2,
        learned_components,
        width,
        label="Learned component gate",
        color=COLORS[MULTISCALE],
    )
    axes[1, 1].set_xticks(
        x,
        ["terminal", "2", "4", "16", "64", "all"],
        rotation=15,
    )
    axes[1, 1].set_ylabel("Mean family mass fraction")
    axes[1, 1].set_title("Target hierarchy versus learned allocation")
    axes[1, 1].legend()
    axes[1, 1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(
    result_dir: str | Path,
    signal_dir: str | Path,
    report_path: str | Path,
) -> dict:
    result_dir = Path(result_dir)
    signal_dir = Path(signal_dir)
    report_path = Path(report_path)
    metadata = json.loads((result_dir / "summary_metadata.json").read_text())
    protocol = json.loads((result_dir / "protocol.json").read_text())
    if (
        metadata["families_evaluated"] != 240
        or metadata["complete_outer_folds"] != [0, 1, 2, 3, 4]
        or metadata["complete_seeds"] != [42, 43, 44, 45, 46]
        or metadata["current_test_was_used"]
    ):
        raise AssertionError("Complete leakage-controlled result required")
    summary = pd.read_csv(result_dir / "tree_metrics_summary.csv")
    comparisons = pd.read_csv(result_dir / "paired_comparisons.csv")
    evaluation = pd.read_csv(result_dir / "tree_metrics_per_family.csv")
    diagnostics = pd.read_csv(result_dir / "family_diagnostics.csv")
    assignments = pd.read_csv(result_dir / "nested_cv_family_folds.csv")
    fold_map = assignments[assignments["role"].eq("outer_test")][
        ["FAM", "outer_fold"]
    ]
    evaluation = evaluation.merge(fold_map, on="FAM", validate="many_to_one")
    confirmation_evaluation = evaluation[evaluation["outer_fold"].ne(0)].copy()
    confirmatory = _aggregate(confirmation_evaluation)
    confirmatory.to_csv(result_dir / "confirmatory_folds_1_4_summary.csv", index=False)
    confirmatory_pairs = pd.DataFrame(
        [
            paired_bootstrap(
                confirmation_evaluation,
                MULTISCALE,
                second,
                metric,
                n_boot=8000,
                seed=42,
            )
            for second in (WEIGHT_FIRST_RESIDUAL, ADAPTIVE, BEST_CLUSTERING)
            for metric in PHYLOGENETIC_METRIC_NAMES
        ]
    )
    confirmatory_pairs.to_csv(
        result_dir / "confirmatory_folds_1_4_comparisons.csv", index=False
    )

    target_components = pd.read_csv(signal_dir / "gsc_component_summary.csv")
    cumulative = pd.read_csv(
        signal_dir / "gsc_cumulative_component_metrics_summary.csv"
    )
    signal_correlations = pd.read_csv(signal_dir / "signal_correlation_summary.csv")
    diagnostic_family_mean = diagnostics.groupby("FAM", as_index=False).mean(
        numeric_only=True
    )
    component_columns = ["terminal_mass_fraction"] + [
        f"scale_{index}_fraction" for index in range(5)
    ]
    learned_components = diagnostic_family_mean[component_columns].mean().to_numpy()
    plot_path = result_dir / "multiscale_hierarchy_tree_cv.png"
    _save_plot(
        summary,
        comparisons,
        confirmatory,
        target_components,
        learned_components,
        plot_path,
    )

    new_vs_adaptive = _comparison(
        comparisons, MULTISCALE, ADAPTIVE, "normalized_tree_wasserstein"
    )
    new_vs_residual = _comparison(
        comparisons, MULTISCALE, WEIGHT_FIRST_RESIDUAL, "normalized_tree_wasserstein"
    )
    new_vs_adaptive_balanced = _comparison(
        comparisons, MULTISCALE, ADAPTIVE, "quantile_balanced_mae"
    )
    new_vs_adaptive_neff = _comparison(
        comparisons, MULTISCALE, ADAPTIVE, "log_neff_error"
    )
    confirmation_vs_adaptive = _comparison(
        confirmatory_pairs, MULTISCALE, ADAPTIVE, "normalized_tree_wasserstein"
    )
    rows = [
        "# Пересмотр архитектуры под GSC94 и Tree-Wasserstein",
        "",
        "## Исправление предыдущего вывода",
        "",
        (
            "Adaptive-kernel была разумным продолжением лучшего кластерного baseline, "
            "но оснований называть её архитектурно оптимальной не было. Она описывает "
            "плотность на одном эффективном масштабе, тогда как GSC94 рекурсивно "
            "распределяет длины ветвей снизу вверх."
        ),
        "",
        "## Что следует из первичных работ",
        "",
        (
            "1. Gerstein, Sonnhammer и Chothia задают именно рекурсивное дерево-взвешивание: "
            "длина каждой следующей ветви распределяется между потомками пропорционально "
            "уже накопленным весам. Это многоуровневая, а не однопороговая операция."
        ),
        (
            "2. Исследование PLM-филогении 2025 года показывает, что pooled embeddings "
            "лучше сохраняют широкие, чем тонкие отношения, а полезный сигнал локализован "
            "в небольшом family-dependent подмножестве координат."
        ),
        (
            "3. Работа 2026 года показывает, что fixed-size vectors теряют существенную "
            "часть топологии, residue-level сопоставление помогает топологии, но даже "
            "тогда PLM-расстояния ненадёжно воспроизводят длины ветвей."
        ),
        (
            "4. Set Transformer и DiffPool обосновывают соответственно permutation-aware "
            "взаимодействия и обучаемую иерархию, но сами по себе не задают правильную "
            "GSC-рекурсию. Поэтому новая модель использует более узкое биологическое "
            "индуктивное смещение."
        ),
        "",
        "Источники:",
        "",
        "- https://pubmed.ncbi.nlm.nih.gov/8120887/",
        "- https://academic.oup.com/bib/article/26/1/bbaf047/8030578",
        "- https://pubmed.ncbi.nlm.nih.gov/42310357/",
        "- https://proceedings.mlr.press/v97/lee19d.html",
        "- https://papers.nips.cc/paper_files/paper/2018/hash/e77dbaf6759253c7c6d0efc5690369c7-Abstract.html",
        "",
        "## Какие сигналы действительно образуют GSC94",
        "",
        "| Компонент дерева | Средняя доля веса | Медианная доля |",
        "|---|---:|---:|",
    ]
    for row in target_components.itertuples(index=False):
        rows.append(
            f"| {row.component} | {_fmt(row.macro_family_mass_fraction)} | "
            f"{_fmt(row.median_family_mass_fraction)} |"
        )
    rows.extend(
        [
            "",
            "Терминальные ветви дают основную массу, но малые внутренние клады необходимы для точного распределения:",
            "",
            "| Доступные истинные уровни | Tree-W ↓ | MAE ↓ |",
            "|---|---:|---:|",
        ]
    )
    cumulative_labels = [
        "terminal",
        "+ descendants 2",
        "+ descendants 3–4",
        "+ descendants 5–16",
        "+ descendants 17–64",
        "+ descendants 65+",
    ]
    for label, row in zip(cumulative_labels, cumulative.itertuples(index=False), strict=True):
        rows.append(
            f"| {label} | {_fmt(row.normalized_tree_wasserstein)} | {_fmt(row.mae)} |"
        )
    nearest = signal_correlations.set_index("signal").loc[
        "embedding_nearest_distance", "macro_spearman"
    ]
    finest_density = signal_correlations.set_index("signal").loc[
        "embedding_inverse_density_q10", "macro_spearman"
    ]
    rows.extend(
        [
            "",
            (
                f"На held-out геометрии ближайшее PLM-расстояние имеет macro Spearman "
                f"только {_fmt(nearest)}, а лучшая одиночная inverse-density — "
                f"{_fmt(finest_density)}. Следовательно, архитектура может правильнее "
                "скомпоновать наблюдаемый сигнал, но не может восстановить отсутствующие "
                "длины ветвей."
            ),
            "",
            "## Новая модель",
            "",
            (
                "Модель начинает терминальную массу с ближайшего расстояния, строит "
                "permutation-equivariant мягкие клады размеров 2, 4, 16, 64 и всё "
                "семейство, рекурсивно делит branch mass пропорционально массе более "
                "тонкого уровня и смешивает шесть аддитивных распределений."
            ),
            (
                "Признаки, PCA, расстояния, loss, optimizer, seeds, objective и число "
                "эпох не менялись. Последние два параметра скопированы из уже завершённого "
                "adaptive-kernel inner-selection; новая модель по ним не настраивалась."
            ),
            "",
            "## Результат на всех 240 development-семействах",
            "",
            "| Метод | Tree-W ↓ | Tree skill ↑ | MAE ↓ | Balanced MAE ↓ | Log-Neff ↓ |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in METHODS:
        rows.append(
            f"| {DISPLAY_NAMES[method]} | {_fmt(_value(summary, method, 'normalized_tree_wasserstein'))} | "
            f"{_fmt(_value(summary, method, 'tree_wasserstein_skill'))} | "
            f"{_fmt(_value(summary, method, 'mae'))} | "
            f"{_fmt(_value(summary, method, 'quantile_balanced_mae'))} | "
            f"{_fmt(_value(summary, method, 'log_neff_error'))} |"
        )
    rows.extend(
        [
            "",
            (
                f"Multiscale − adaptive: Δ Tree-W {_fmt(new_vs_adaptive['mean_delta'])}, "
                f"95% CI [{_fmt(new_vs_adaptive['ci_2.5'])}; {_fmt(new_vs_adaptive['ci_97.5'])}]."
            ),
            (
                f"Multiscale − residual: Δ Tree-W {_fmt(new_vs_residual['mean_delta'])}, "
                f"95% CI [{_fmt(new_vs_residual['ci_2.5'])}; {_fmt(new_vs_residual['ci_97.5'])}]."
            ),
            (
                f"Относительно adaptive-kernel новая модель улучшила balanced MAE на "
                f"{_fmt(new_vs_adaptive_balanced['mean_delta'])} (95% CI "
                f"[{_fmt(new_vs_adaptive_balanced['ci_2.5'])}; {_fmt(new_vs_adaptive_balanced['ci_97.5'])}]) "
                f"и log-Neff на {_fmt(new_vs_adaptive_neff['mean_delta'])} (95% CI "
                f"[{_fmt(new_vs_adaptive_neff['ci_2.5'])}; {_fmt(new_vs_adaptive_neff['ci_97.5'])}])."
            ),
            (
                f"При этом learned gate отдал терминальному компоненту в среднем "
                f"{_fmt(learned_components[0])} массы при истинной средней доле "
                f"{_fmt(target_components.iloc[0]['macro_family_mass_fraction'])}. "
                "Иерархические компоненты, полученные из PLM-геометрии, не смогли "
                "заменить настоящие внутренние ветви."
            ),
            "",
            "## Чувствительность результата без пилотного fold 0",
            "",
            (
                "Fold 0 использовался для пилотной отладки механизма, поэтому отдельно "
                "показаны 192 семейства из folds 1–4. Это не независимая внешняя "
                "валидация: агрегированное разложение GSC94 изучалось на всех 240 "
                "development-семействах, хотя ошибки новой модели на folds 1–4 при "
                "выборе устройства не просматривались."
            ),
            (
                f"Multiscale: {_fmt(_value(confirmatory, MULTISCALE, 'normalized_tree_wasserstein'))}; "
                f"adaptive: {_fmt(_value(confirmatory, ADAPTIVE, 'normalized_tree_wasserstein'))}; "
                f"Δ {_fmt(confirmation_vs_adaptive['mean_delta'])}, 95% CI "
                f"[{_fmt(confirmation_vs_adaptive['ci_2.5'])}; {_fmt(confirmation_vs_adaptive['ci_97.5'])}]."
            ),
            "",
            "## Вывод",
            "",
            (
                "Новая архитектура ближе к механизму GSC94, но проверенная гипотеза дала "
                "отрицательный результат по основной метрике. Adaptive-kernel остаётся "
                "лучшим learned-методом по Tree-Wasserstein; multiscale-модель лучше "
                "сохраняет хвосты и Neff, но хуже размещает массу на дереве. Это согласуется "
                "с литературным ограничением: pooled PLM-векторы ненадёжно кодируют "
                "длины ветвей. При запрете менять входной сигнал оснований для дальнейшего "
                "усложнения predictor нет. Следующий содержательный эксперимент должен "
                "улучшать источник парных эволюционных расстояний — например, обучать "
                "residue-aligned distance model — и лишь затем применять иерархическую "
                "GSC-голову."
            ),
            "",
            "## Ограничения контролируемого сравнения",
            "",
            "- Objective и число эпох намеренно скопированы у adaptive-kernel, поэтому новая модель не получила отдельной настройки; это изолирует архитектуру, но может быть для неё не оптимально.",
            "- Fold 0 использовался для пилотов, а агрегированная структура GSC94 изучалась на development-240; окончательное подтверждение возможно только на новых семействах.",
            "- Вывод относится к неизменным pooled SaAMPLIFY-признакам, а не ко всем возможным residue-level представлениям.",
        ]
    )
    report_path.write_text("\n".join(rows) + "\n")
    interpretation = {
        "model": MULTISCALE,
        "controlled_change": protocol["controlled_change"],
        "full_tree_wasserstein": _value(summary, MULTISCALE, "normalized_tree_wasserstein"),
        "adaptive_tree_wasserstein": _value(summary, ADAPTIVE, "normalized_tree_wasserstein"),
        "full_delta_vs_adaptive": float(new_vs_adaptive["mean_delta"]),
        "full_delta_vs_adaptive_ci": [
            float(new_vs_adaptive["ci_2.5"]),
            float(new_vs_adaptive["ci_97.5"]),
        ],
        "folds_1_4_tree_wasserstein": _value(
            confirmatory, MULTISCALE, "normalized_tree_wasserstein"
        ),
        "folds_1_4_delta_vs_adaptive": float(
            confirmation_vs_adaptive["mean_delta"]
        ),
        "folds_1_4_delta_vs_adaptive_ci": [
            float(confirmation_vs_adaptive["ci_2.5"]),
            float(confirmation_vs_adaptive["ci_97.5"]),
        ],
        "test_was_used": False,
    }
    (result_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2)
    )
    return interpretation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--signal-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.result_dir, args.signal_dir, args.report), indent=2
        )
    )


if __name__ == "__main__":
    main()
