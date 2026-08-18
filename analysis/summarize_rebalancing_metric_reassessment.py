from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.run_rebalancing_metric_reassessment import (
    ADAPTIVE_KERNEL,
    CALIBRATED_GRAPH,
    CLUSTERING_BEST,
    CLUSTERING_ORACLE,
    CURRENT_GRAPH,
    MULTISCALE_HIERARCHY,
    UNIFORM,
    WEIGHT_FIRST_RESIDUAL,
)


DISPLAY_NAMES = {
    UNIFORM: "Uniform",
    CURRENT_GRAPH: "Current graph",
    CALIBRATED_GRAPH: "Calibrated graph",
    WEIGHT_FIRST_RESIDUAL: "Weight-first residual",
    ADAPTIVE_KERNEL: "Adaptive kernel",
    MULTISCALE_HIERARCHY: "Multiscale hierarchy",
    CLUSTERING_BEST: "Best clustering + MSA",
    CLUSTERING_ORACLE: "Clustering oracle (diagnostic)",
}
METHODS = tuple(DISPLAY_NAMES)
COLORS = {
    UNIFORM: "#94a3b8",
    CURRENT_GRAPH: "#64748b",
    CALIBRATED_GRAPH: "#2563eb",
    WEIGHT_FIRST_RESIDUAL: "#dc2626",
    ADAPTIVE_KERNEL: "#7c3aed",
    MULTISCALE_HIERARCHY: "#ea580c",
    CLUSTERING_BEST: "#059669",
    CLUSTERING_ORACLE: "#0f766e",
}


def _fmt(value: float, digits: int = 5) -> str:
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
) -> dict[str, float]:
    direct = comparisons[
        comparisons["first"].eq(first)
        & comparisons["second"].eq(second)
        & comparisons["metric"].eq(metric)
    ]
    sign = 1.0
    row = direct
    if row.empty:
        row = comparisons[
            comparisons["first"].eq(second)
            & comparisons["second"].eq(first)
            & comparisons["metric"].eq(metric)
        ]
        sign = -1.0
    if len(row) != 1:
        raise AssertionError(f"Missing comparison {first}/{second}/{metric}")
    record = row.iloc[0]
    endpoints = sorted(
        [sign * float(record["ci_2.5"]), sign * float(record["ci_97.5"])]
    )
    return {
        "mean_delta": sign * float(record["mean_delta"]),
        "ci_2.5": endpoints[0],
        "ci_97.5": endpoints[1],
    }


def _tail_value(
    tails: pd.DataFrame,
    method: str,
    metric: str,
    column: str,
) -> float:
    row = tails[
        tails["method_name"].eq(method) & tails["metric"].eq(metric)
    ]
    if len(row) != 1:
        raise AssertionError(f"Missing tail {method}/{metric}")
    return float(row.iloc[0][column])


def _save_plot(
    summary: pd.DataFrame,
    tails: pd.DataFrame,
    path: Path,
) -> None:
    methods = METHODS
    positions = np.arange(len(methods))
    values = np.asarray(
        [_value(summary, method, "phylogenetic_z2") for method in methods]
    )
    low = values - np.asarray(
        [
            _value(summary, method, "phylogenetic_z2", "ci_2.5")
            for method in methods
        ]
    )
    high = np.asarray(
        [
            _value(summary, method, "phylogenetic_z2", "ci_97.5")
            for method in methods
        ]
    ) - values

    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes[0, 0].bar(
        positions,
        values,
        color=[COLORS[method] for method in methods],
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
        [DISPLAY_NAMES[method] for method in methods],
        rotation=20,
        ha="right",
    )
    axes[0, 0].set_ylabel("Phylogenetic Z2 (lower is better)")
    axes[0, 0].set_title("Primary rebalancing metric; development-240")
    axes[0, 0].grid(axis="y", alpha=0.25)

    skills = [
        _value(summary, method, "phylogenetic_z2_skill")
        for method in methods
    ]
    axes[0, 1].bar(
        positions,
        skills,
        color=[COLORS[method] for method in methods],
    )
    axes[0, 1].axhline(0, color="black", linewidth=1)
    axes[0, 1].set_xticks(
        positions,
        [DISPLAY_NAMES[method] for method in methods],
        rotation=20,
        ha="right",
    )
    axes[0, 1].set_ylabel("Family-macro skill versus uniform")
    axes[0, 1].set_title("Fraction of trivial rebalancing error removed")
    axes[0, 1].grid(axis="y", alpha=0.25)

    honest = [
        CURRENT_GRAPH,
        CALIBRATED_GRAPH,
        WEIGHT_FIRST_RESIDUAL,
        ADAPTIVE_KERNEL,
        MULTISCALE_HIERARCHY,
        CLUSTERING_BEST,
    ]
    for method in honest:
        axes[1, 0].scatter(
            _value(summary, method, "log_neff_error"),
            _value(summary, method, "phylogenetic_z2"),
            s=130,
            color=COLORS[method],
            label=DISPLAY_NAMES[method],
        )
    axes[1, 0].set_xlabel("Absolute log Neff ratio error")
    axes[1, 0].set_ylabel("Phylogenetic Z2")
    axes[1, 0].set_title("No single method dominates both balance criteria")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=8)

    tail_methods = [
        UNIFORM,
        ADAPTIVE_KERNEL,
        MULTISCALE_HIERARCHY,
        CLUSTERING_BEST,
        CLUSTERING_ORACLE,
    ]
    tail_positions = np.arange(len(tail_methods))
    q95 = [
        _tail_value(tails, method, "phylogenetic_z2", "q95")
        for method in tail_methods
    ]
    cvar = [
        _tail_value(tails, method, "phylogenetic_z2", "cvar95")
        for method in tail_methods
    ]
    width = 0.37
    axes[1, 1].bar(
        tail_positions - width / 2,
        q95,
        width,
        label="95th percentile",
        color="#60a5fa",
    )
    axes[1, 1].bar(
        tail_positions + width / 2,
        cvar,
        width,
        label="Mean of worst 5% (CVaR95)",
        color="#f97316",
    )
    axes[1, 1].set_xticks(
        tail_positions,
        [DISPLAY_NAMES[method] for method in tail_methods],
        rotation=18,
        ha="right",
    )
    axes[1, 1].set_ylabel("Phylogenetic Z2")
    axes[1, 1].set_title("Catastrophic-family guardrail")
    axes[1, 1].legend()
    axes[1, 1].grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def summarize(result_dir: str | Path, report_path: str | Path) -> dict:
    result_dir = Path(result_dir)
    report_path = Path(report_path)
    metadata = json.loads((result_dir / "summary_metadata.json").read_text())
    protocol = json.loads((result_dir / "protocol.json").read_text())
    if (
        metadata["families_evaluated"] != 240
        or metadata["current_test_was_used"]
        or not metadata["predictions_were_frozen"]
    ):
        raise AssertionError("A complete leakage-free reassessment is required")

    summary = pd.read_csv(result_dir / "metrics_summary.csv")
    comparisons = pd.read_csv(result_dir / "paired_comparisons.csv")
    tails = pd.read_csv(result_dir / "tail_summary.csv")
    winners = pd.read_csv(result_dir / "family_winners.csv")
    rooting = pd.read_csv(
        result_dir / "reference_rooting_variability_summary.csv"
    )
    plot_path = result_dir / "rebalancing_metric_reassessment.png"
    _save_plot(summary, tails, plot_path)

    cluster_vs_adaptive = _comparison(
        comparisons, CLUSTERING_BEST, ADAPTIVE_KERNEL, "phylogenetic_z2"
    )
    adaptive_vs_multiscale = _comparison(
        comparisons,
        ADAPTIVE_KERNEL,
        MULTISCALE_HIERARCHY,
        "phylogenetic_z2",
    )
    cluster_neff_vs_adaptive = _comparison(
        comparisons, CLUSTERING_BEST, ADAPTIVE_KERNEL, "log_neff_error"
    )
    cluster_weighted_vs_adaptive = _comparison(
        comparisons,
        CLUSTERING_BEST,
        ADAPTIVE_KERNEL,
        "representation_weighted_rmse",
    )
    rooting_z2 = float(
        rooting[rooting["metric"].eq("phylogenetic_z2")]["mean"].mean()
    )

    lines = [
        "# Метрика качества для задачи выравнивания представленности",
        "",
        "## Решение",
        "",
        (
            "Основной метрикой следует сделать **phylogenetic Z2** Эванса—Матсена, "
            "а не точность порядка весов и не обычную MAE. Она сравнивает массу "
            "предсказанных и эталонных весов во всех кладах дерева, возводит ошибку "
            "массы клады в квадрат и умножает её на длину ветви. Поэтому небольшая "
            "перестановка массы между близкими белками почти не влияет на результат, "
            "а крупная ошибка в представлении отдельной линии штрафуется сильно."
        ),
        "",
        (
            "Для ветви e с длиной l_e, кладой C_e, эталонным распределением p и "
            "предсказанным q использована нормированная форма:"
        ),
        "",
        "```text",
        "Z2(p, q) = sqrt[ sum_e l_e * (p(C_e) - q(C_e))^2 / sum_e l_e ]",
        "```",
        "",
        (
            "Идеальная модель имеет Z2 = 0. Это именно филогенетическая L2/Z2-"
            "метрика, а не Wasserstein-2. В качестве заранее зафиксированной проверки "
            "чувствительности посчитана Z4; она ещё сильнее выделяет большие ошибки."
        ),
        "",
        "Первичные источники:",
        "",
        (
            "- Evans & Matsen, *The phylogenetic Kantorovich–Rubinstein metric*: "
            "https://arxiv.org/abs/1005.1699"
        ),
        (
            "- Gerstein, Sonnhammer & Chothia, исходная цель GSC94 — исправление "
            "неравной представленности: https://pubmed.ncbi.nlm.nih.gov/8120887/"
        ),
        "",
        "## Результаты на замороженных out-of-fold предсказаниях",
        "",
        (
            "Использованы все 240 development-семейств (train-180 + validation-60). "
            "Текущие test-60 не открывались; модели не переобучались."
        ),
        "",
        (
            "| Метод | Z2 ↓ | Skill к uniform ↑ | Z4 ↓ | "
            "Target-mass RMSE ↓ | Log-Neff ↓ |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    table_methods = [
        UNIFORM,
        CURRENT_GRAPH,
        CALIBRATED_GRAPH,
        WEIGHT_FIRST_RESIDUAL,
        ADAPTIVE_KERNEL,
        MULTISCALE_HIERARCHY,
        CLUSTERING_BEST,
        CLUSTERING_ORACLE,
    ]
    for method in table_methods:
        lines.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_fmt(_value(summary, method, 'phylogenetic_z2'))} | "
            f"{_fmt(_value(summary, method, 'phylogenetic_z2_skill'), 3)} | "
            f"{_fmt(_value(summary, method, 'phylogenetic_z4'))} | "
            f"{_fmt(_value(summary, method, 'representation_weighted_rmse'), 3)} | "
            f"{_fmt(_value(summary, method, 'log_neff_error'), 3)} |"
        )
    lines.extend(
        [
            "",
            (
                "Лучший честный результат по новой основной метрике даёт clustering "
                f"+ MSA: разница с adaptive-kernel {_fmt(cluster_vs_adaptive['mean_delta'])}, "
                f"95% CI [{_fmt(cluster_vs_adaptive['ci_2.5'])}; "
                f"{_fmt(cluster_vs_adaptive['ci_97.5'])}]. Среди MSA-free моделей "
                "лучшей остаётся adaptive-kernel."
            ),
            (
                f"Adaptive-kernel лучше multiscale на {_fmt(abs(adaptive_vs_multiscale['mean_delta']))} "
                f"Z2, 95% CI [{_fmt(adaptive_vs_multiscale['ci_2.5'])}; "
                f"{_fmt(adaptive_vs_multiscale['ci_97.5'])}]. Тот же порядок методов "
                "сохраняется при Z4, поэтому вывод не создан несколькими небольшими "
                "ошибками."
            ),
            "",
            "## Почему победителя всё ещё нельзя выбирать по одному числу",
            "",
            (
                "Clustering лучше размещает массу по дереву, но заметно хуже "
                f"восстанавливает Neff: Δ log-Neff к adaptive {_fmt(cluster_neff_vs_adaptive['mean_delta'], 3)}, "
                f"95% CI [{_fmt(cluster_neff_vs_adaptive['ci_2.5'], 3)}; "
                f"{_fmt(cluster_neff_vs_adaptive['ci_97.5'], 3)}]. По ошибке, "
                "взвешенной целевой массой редких белков, разница между ними не "
                f"подтверждена: Δ {_fmt(cluster_weighted_vs_adaptive['mean_delta'], 3)}, "
                f"95% CI [{_fmt(cluster_weighted_vs_adaptive['ci_2.5'], 3)}; "
                f"{_fmt(cluster_weighted_vs_adaptive['ci_97.5'], 3)}]."
            ),
            (
                "По отдельным семействам честный clustering имеет минимальный Z2 в "
                f"{int(winners.loc[winners['method_name'].eq(CLUSTERING_BEST), 'families_won'].iloc[0])} "
                "из 240 случаев. Однако его максимальная ошибка семейства выше, чем "
                "у adaptive-kernel; поэтому нужно отдельно контролировать среднюю "
                "ошибку худших 5% семейств (CVaR95), а не только macro-mean."
            ),
            (
                f"Средний Z2 adaptive-kernel примерно в {_fmt(_value(summary, ADAPTIVE_KERNEL, 'phylogenetic_z2') / rooting_z2, 1)} "
                "раза выше наблюдаемой вариативности эталонных GSC94-весов из-за "
                "rooting. До уровня неопределённости эталона модель ещё не дошла."
            ),
            "",
            "## Новый протокол оценки",
            "",
            "1. **Основная метрика:** macro-family phylogenetic Z2; меньше лучше, идеал 0.",
            "2. **Катастрофические случаи:** CVaR95 семейного Z2.",
            (
                "3. **Редкие/недопредставленные белки:** RMSE конкретных весов, "
                "взвешенная целевой массой белка."
            ),
            "4. **Глобальная сила балансирования:** абсолютная ошибка log-Neff.",
            (
                "5. **Диагностика, не критерий выбора:** прежний Tree-Wasserstein/Z1, "
                "обычная RMSE и корреляция рангов."
            ),
            (
                "Кандидат принимается только при парном улучшении Z2 с 95% CI ниже "
                "нуля и без подтверждённого ухудшения трёх ограничений выше. Пороги "
                "и коэффициенты выбираются только во внутреннем grouped-CV; test-60 "
                "не используется."
            ),
            "",
            "## Ближайший шаг для обучения",
            "",
            (
                "Следующую модель нужно обучать на квадрате Z2 — сумме "
                "branch-length-weighted квадратов ошибок массы клад — вместе с "
                "target-mass RMSE и log-Neff loss. Корень Z2 во время обучения не "
                "нужен: его удаление не меняет оптимум и даёт более устойчивый "
                "градиент. Сначала следует переобучить один фиксированный "
                "adaptive-kernel baseline с новым loss и сравнить его с сохранённым "
                "adaptive-kernel в том же grouped 5-fold × 5-seed протоколе."
            ),
            "",
            "## Ограничения",
            "",
            (
                "- Z2 всё равно зависит от качества эталонного дерева и длин ветвей; "
                "вариативность rooting измерена, но bootstrap деревьев пока нет."
            ),
            (
                "- Target-mass RMSE намеренно возвращает часть чувствительности к "
                "конкретным большим весам; она используется только как ограничение."
            ),
            (
                "- Clustering oracle выбирает конфигурацию с доступом к целям каждого "
                "семейства и показан только как недостижимый диагностический ориентир."
            ),
        ]
    )
    report_path.write_text("\n".join(lines) + "\n")
    interpretation = {
        "primary_metric": "phylogenetic_z2",
        "primary_ideal": 0.0,
        "best_honest_overall_primary": CLUSTERING_BEST,
        "best_msa_free_primary": ADAPTIVE_KERNEL,
        "single_winner_under_guardrails": False,
        "current_test_was_used": False,
        "protocol": protocol,
    }
    (result_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2)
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
