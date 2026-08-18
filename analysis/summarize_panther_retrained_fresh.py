from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.evaluate_panther_fresh_holdout import METHOD
from analysis.run_panther_external_study import (
    HENIKOFF,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
    STANDARD_CLUSTERING,
    UNIFORM,
)


LABELS = {
    METHOD: "SaAMPLIFY adaptive\nPANTHER-800",
    UNIFORM: "Равные веса",
    HENIKOFF: "Henikoff",
    STANDARD_CLUSTERING: "Кластеризация 0,8",
    PANDIT_FROZEN_CLUSTERING: "Кластеризация PANDIT",
    PANTHER_SELECTED_CLUSTERING: "Кластеризация PANTHER-val",
}
METHOD_ORDER = (
    UNIFORM,
    HENIKOFF,
    STANDARD_CLUSTERING,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
    METHOD,
)
TABLE_METRICS = (
    "phylogenetic_z2",
    "phylogenetic_z4",
    "rmse",
    "representation_weighted_rmse",
    "normalized_tree_wasserstein",
    "log_neff_error",
)


def _value(summary: pd.DataFrame, method: str, metric: str, column: str = "mean") -> float:
    selected = summary[
        summary["method_name"].eq(method) & summary["metric"].eq(metric)
    ]
    if len(selected) != 1:
        raise AssertionError(f"Missing unique summary row for {method}/{metric}")
    return float(selected.iloc[0][column])


def _comparison(
    comparisons: pd.DataFrame, baseline: str, metric: str
) -> pd.Series:
    selected = comparisons[
        comparisons["first"].eq(baseline)
        & comparisons["second"].eq(METHOD)
        & comparisons["metric"].eq(metric)
    ]
    if len(selected) != 1:
        raise AssertionError(f"Missing comparison for {baseline}/{metric}")
    return selected.iloc[0]


def _conclusion(delta: pd.Series, baseline_label: str) -> str:
    mean = float(delta["mean_delta"])
    low = float(delta["ci_2.5"])
    high = float(delta["ci_97.5"])
    if low > 0:
        verdict = f"модель статистически лучше {baseline_label}"
    elif high < 0:
        verdict = f"модель статистически хуже {baseline_label}"
    else:
        verdict = f"различие модели и {baseline_label} статистически неустойчиво"
    return (
        f"По парному bootstrap {verdict}: среднее «baseline − model» "
        f"= {mean:+.6f} [{low:+.6f}; {high:+.6f}]."
    )


def _plot(
    selection: pd.DataFrame,
    summary: pd.DataFrame,
    by_size: pd.DataFrame,
    output_path: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)

    objective = selection.sort_values("selection_score")
    colors = ["#2a9d8f" if value else "#9aa0a6" for value in objective["selected"]]
    axes[0, 0].bar(objective["objective"], objective["selection_score"], color=colors)
    axes[0, 0].set_ylabel("Validation selection score ↓")
    axes[0, 0].set_title("Выбор функции потерь только на validation-200")
    for index, value in enumerate(objective["selection_score"]):
        axes[0, 0].text(index, value, f"{value:.4f}", ha="center", va="bottom")

    methods = list(METHOD_ORDER)
    means = [_value(summary, method, "phylogenetic_z2") for method in methods]
    lows = [_value(summary, method, "phylogenetic_z2", "ci_2.5") for method in methods]
    highs = [_value(summary, method, "phylogenetic_z2", "ci_97.5") for method in methods]
    x = np.arange(len(methods))
    axes[0, 1].errorbar(
        x,
        means,
        yerr=[np.asarray(means) - lows, np.asarray(highs) - means],
        fmt="o",
        capsize=4,
        color="#264653",
    )
    axes[0, 1].set_xticks(x, [LABELS[method] for method in methods], rotation=28, ha="right")
    axes[0, 1].set_ylabel("Macro phylogenetic Z2 ↓")
    axes[0, 1].set_title("Единственная оценка на новых 200 семействах")

    ratio_metrics = (
        "phylogenetic_z2",
        "phylogenetic_z4",
        "rmse",
        "representation_weighted_rmse",
        "normalized_tree_wasserstein",
    )
    baselines = (HENIKOFF, STANDARD_CLUSTERING, PANDIT_FROZEN_CLUSTERING, PANTHER_SELECTED_CLUSTERING)
    ratios = np.asarray(
        [
            [
                _value(summary, METHOD, metric) / _value(summary, baseline, metric)
                for metric in ratio_metrics
            ]
            for baseline in baselines
        ]
    )
    image = axes[1, 0].imshow(ratios, cmap="RdYlGn_r", vmin=0.7, vmax=1.3, aspect="auto")
    axes[1, 0].set_xticks(
        range(len(ratio_metrics)),
        ["Z2", "Z4", "RMSE", "repr.-RMSE", "Tree-W"],
        rotation=25,
        ha="right",
    )
    axes[1, 0].set_yticks(range(len(baselines)), [LABELS[value] for value in baselines])
    axes[1, 0].set_title("Ошибка модели / ошибка baseline (<1 лучше)")
    for row in range(ratios.shape[0]):
        for column in range(ratios.shape[1]):
            axes[1, 0].text(column, row, f"{ratios[row, column]:.2f}", ha="center", va="center")
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04)

    selected = by_size[
        by_size["metric"].eq("phylogenetic_z2")
        & by_size["method_name"].isin((METHOD, HENIKOFF, PANTHER_SELECTED_CLUSTERING))
    ].copy()
    strata = ["2-24", "25-49", "50-99", "100-249", "250-499", "500+"]
    for method, marker in ((METHOD, "o"), (HENIKOFF, "s"), (PANTHER_SELECTED_CLUSTERING, "^")):
        values = selected[selected["method_name"].eq(method)].set_index("size_stratum")
        axes[1, 1].plot(
            strata,
            [values.loc[item, "mean"] if item in values.index else np.nan for item in strata],
            marker=marker,
            label=LABELS[method].replace("\n", " "),
        )
    axes[1, 1].set_ylabel("Macro Z2 ↓")
    axes[1, 1].set_xlabel("Размер семейства")
    axes[1, 1].set_title("Устойчивость по размеру семейства")
    axes[1, 1].tick_params(axis="x", rotation=25)
    axes[1, 1].legend()

    figure.suptitle("Переобученная SaAMPLIFY-модель: честная внешняя проверка", fontsize=16)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def summarize_panther_retrained_fresh(
    dataset_dir: str | Path,
    training_dir: str | Path,
    evaluation_dir: str | Path,
    output_report: str | Path,
) -> dict:
    dataset_dir = Path(dataset_dir)
    training_dir = Path(training_dir)
    evaluation_dir = Path(evaluation_dir)
    output_report = Path(output_report)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv")
    selection = pd.read_csv(training_dir / "validation_objective_selection.csv")
    summary = pd.read_csv(evaluation_dir / "metrics_summary.csv")
    comparisons = pd.read_csv(evaluation_dir / "paired_error_comparisons.csv")
    by_size = pd.read_csv(evaluation_dir / "metrics_by_size_stratum.csv")
    runtime = json.loads((evaluation_dir / "runtime_summary.json").read_text())
    protocol = json.loads((evaluation_dir / "protocol.json").read_text())
    chosen = selection.loc[selection["selected"]].iloc[0]

    classical = [
        method
        for method in METHOD_ORDER
        if method not in {METHOD, UNIFORM}
    ]
    best_baseline = min(classical, key=lambda method: _value(summary, method, "phylogenetic_z2"))
    primary_delta = _comparison(comparisons, best_baseline, "phylogenetic_z2")
    uniform_delta = _comparison(comparisons, UNIFORM, "phylogenetic_z2")
    panther_z2_delta = _comparison(
        comparisons, PANTHER_SELECTED_CLUSTERING, "phylogenetic_z2"
    )
    panther_representation_delta = _comparison(
        comparisons,
        PANTHER_SELECTED_CLUSTERING,
        "representation_weighted_rmse",
    )
    panther_balanced_delta = _comparison(
        comparisons, PANTHER_SELECTED_CLUSTERING, "quantile_balanced_mae"
    )
    panther_neff_delta = _comparison(
        comparisons, PANTHER_SELECTED_CLUSTERING, "log_neff_error"
    )
    henikoff_balanced_delta = _comparison(
        comparisons, HENIKOFF, "quantile_balanced_mae"
    )
    henikoff_neff_delta = _comparison(comparisons, HENIKOFF, "log_neff_error")
    henikoff_rmse_delta = _comparison(comparisons, HENIKOFF, "rmse")
    model_rank = sorted(METHOD_ORDER, key=lambda method: _value(summary, method, "phylogenetic_z2")).index(METHOD) + 1

    validation_rows = "\n".join(
        f"| {row.objective} | {int(row.selected_epochs)} | {row.selection_score:.6f} | "
        f"{row.normalized_tree_wasserstein:.6f} | {'да' if row.selected else ''} |"
        for row in selection.sort_values("selection_score").itertuples(index=False)
    )
    result_rows = []
    for method in METHOD_ORDER:
        mean = _value(summary, method, "phylogenetic_z2")
        low = _value(summary, method, "phylogenetic_z2", "ci_2.5")
        high = _value(summary, method, "phylogenetic_z2", "ci_97.5")
        result_rows.append(
            f"| {LABELS[method].replace(chr(10), ' ')} | {mean:.6f} [{low:.6f}; {high:.6f}] | "
            f"{_value(summary, method, 'phylogenetic_z4'):.4f} | "
            f"{_value(summary, method, 'rmse'):.4f} | "
            f"{_value(summary, method, 'representation_weighted_rmse'):.4f} | "
            f"{_value(summary, method, 'normalized_tree_wasserstein'):.4f} | "
            f"{_value(summary, method, 'log_neff_error'):.4f} |"
        )

    figure_path = output_report.with_name("panther_retrained_fresh_holdout.png")
    _plot(selection, summary, by_size, figure_path)
    model_z2 = _value(summary, METHOD, "phylogenetic_z2")
    best_z2 = _value(summary, best_baseline, "phylogenetic_z2")
    report = f"""# Переобученная модель: финальная проверка на новых PANTHER-семействах

## Результат шага

Зафиксированная adaptive-kernel архитектура переобучена на 800 PANTHER-семействах и один раз проверена на 200 новых семействах. Новая выборка продолжает прежнюю замороженную случайную перестановку каталога: ранги {protocol['sampling_rank_min']}–{protocol['sampling_rank_max']}; совпадающих ID с первой тысячей и точных совпадений последовательностей — 0. В ней {int(manifest['ANO'].sum()):,} последовательности, медианный размер семейства {manifest['ANO'].median():.1f}, максимум {int(manifest['ANO'].max())}.

Старые раскрытые test-200 не участвовали ни в выборе функции потерь, ни в повторном обучении. Предсказания новой модели были сохранены до вычисления GSC94-ответов. Новые 200 после этого эксперимента считаются раскрытыми и больше не могут использоваться для настройки.

## Что было выбрано на validation-200

| Objective | Эпох | Selection score ↓ | Норм. Tree-W ↓ | Выбрано |
|---|---:|---:|---:|:---:|
{validation_rows}

Выбран objective **{chosen['objective']}**, {int(chosen['selected_epochs'])} эпох. Затем все преобразования признаков были заново обучены только на объединённых train+validation 800, и независимо обучены пять seed 42–46. Их нормированные веса усредняются без дополнительной калибровки.

## Единственная оценка на fresh test-200

| Метод | Macro Z2, 95% bootstrap CI | Z4 | RMSE | Repr.-weighted RMSE | Норм. Tree-W | Абс. log-ошибка Neff |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(result_rows)}

По Z2 модель занимает место {model_rank} из {len(METHOD_ORDER)} практических методов: {model_z2:.6f}. Лучший классический baseline — {LABELS[best_baseline].replace(chr(10), ' ')} с {best_z2:.6f}. {_conclusion(primary_delta, LABELS[best_baseline].replace(chr(10), ' '))} Доля семейств, где ошибка модели ниже этого baseline, равна {float(primary_delta['win_rate']):.1%}.

С наиболее сильной кластеризацией PANTHER-val различия по Z2 также нет: «кластеризация − модель» = {float(panther_z2_delta['mean_delta']):+.6f} [{float(panther_z2_delta['ci_2.5']):+.6f}; {float(panther_z2_delta['ci_97.5']):+.6f}]. Однако модель статистически лучше неё по representation-weighted RMSE на {float(panther_representation_delta['mean_delta']):.4f} [{float(panther_representation_delta['ci_2.5']):.4f}; {float(panther_representation_delta['ci_97.5']):.4f}], quantile-balanced MAE на {float(panther_balanced_delta['mean_delta']):.4f} [{float(panther_balanced_delta['ci_2.5']):.4f}; {float(panther_balanced_delta['ci_97.5']):.4f}] и абсолютной log-ошибке Neff на {float(panther_neff_delta['mean_delta']):.4f} [{float(panther_neff_delta['ci_2.5']):.4f}; {float(panther_neff_delta['ci_97.5']):.4f}]. То есть преимущество модели проявляется именно в крупных ошибках для важных недопредставленных последовательностей и в общем объёме эффективной выборки, хотя средняя филогенетическая Z2 не улучшилась.

С Henikoff наблюдается компромисс: модель хуже по обычному RMSE («Henikoff − model» = {float(henikoff_rmse_delta['mean_delta']):+.4f} [{float(henikoff_rmse_delta['ci_2.5']):+.4f}; {float(henikoff_rmse_delta['ci_97.5']):+.4f}]), но лучше по quantile-balanced MAE на {float(henikoff_balanced_delta['mean_delta']):.4f} [{float(henikoff_balanced_delta['ci_2.5']):.4f}; {float(henikoff_balanced_delta['ci_97.5']):.4f}] и log-ошибке Neff на {float(henikoff_neff_delta['mean_delta']):.4f} [{float(henikoff_neff_delta['ci_2.5']):.4f}; {float(henikoff_neff_delta['ci_97.5']):.4f}]. Поэтому назвать один метод безусловно лучшим нельзя: вывод зависит от того, считаем ли мы главной Z2/среднюю точность или защиту от крупных ошибок веса.

По сравнению с равными весами {_conclusion(uniform_delta, 'равных весов').removeprefix('По парному bootstrap ')} Это проверяет, действительно ли метод выполняет базовую функцию устранения избыточности, а не только воспроизводит средний масштаб весов.

![Результаты финальной проверки]({figure_path.resolve()})

## Время применения

На {int(protocol['sequences']):,} сырых последовательностях вычисление SaAMPLIFY-эмбеддингов заняло {float(runtime['sa_embedding_compute_seconds']):.1f} с, а признаки и ансамбль пяти голов — {float(runtime['adaptive_head_total_seconds']):.1f} с. Henikoff по уже готовым PANTHER-выравниваниям занял {float(runtime['henikoff_from_supplied_msa_seconds']):.1f} с; все заранее зафиксированные варианты кластеризации — {float(runtime['all_frozen_clustering_predictions_from_supplied_msa_seconds']):.1f} с.

Это не полностью симметричное сравнение от сырых последовательностей: для классических методов время построения MSA не включено, потому что PANTHER уже предоставляет выравнивания. Для нейросети время идёт от сырых последовательностей до эмбеддингов и весов, но не включает установку, загрузку checkpoint и однократную загрузку модели в память.

## Научный вывод и ограничения

Этот эксперимент отделяет два вопроса: перенос с PANDIT и обучение в целевой популяции PANTHER. Его результат можно использовать как честную оценку зафиксированного метода, но не как материал для следующего подбора архитектуры на тех же 200 семействах. PANTHER остаётся выборкой референсных геномов и готовых деревьев; она не представляет естественное изобилие всех белков и не проверяет чувствительность к ошибкам самостоятельно построенного дерева.

Следующий корректный шаг — зафиксировать этот результат в работе как внешний benchmark. Если потребуется менять архитектуру после анализа ошибок, нужно открыть новый development-корпус, а следующую оценку проводить ещё на одной заранее скрытой выборке (например, Pfam с единым протоколом построения деревьев), не переиспользуя эти fresh-200 для выбора.
"""
    output_report.write_text(report)
    compact = {
        "selected_objective": str(chosen["objective"]),
        "selected_epochs": int(chosen["selected_epochs"]),
        "model_z2": model_z2,
        "best_classical_method": best_baseline,
        "best_classical_z2": best_z2,
        "baseline_minus_model_z2": float(primary_delta["mean_delta"]),
        "ci_2.5": float(primary_delta["ci_2.5"]),
        "ci_97.5": float(primary_delta["ci_97.5"]),
        "model_z2_rank": model_rank,
    }
    output_report.with_suffix(".json").write_text(
        json.dumps(compact, indent=2, ensure_ascii=False)
    )
    return compact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize final PANTHER evaluation")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize_panther_retrained_fresh(
        args.dataset_dir, args.training_dir, args.evaluation_dir, args.output_report
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
