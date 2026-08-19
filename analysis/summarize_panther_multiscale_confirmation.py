from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.refit_panther_multiscale_final import METHOD
from analysis.run_panther_external_study import (
    HENIKOFF,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
    STANDARD_CLUSTERING,
    UNIFORM,
)


LABELS = {
    METHOD: "SaAMPLIFY multiscale",
    UNIFORM: "Равные веса",
    HENIKOFF: "Henikoff",
    STANDARD_CLUSTERING: "Кластеризация 0,8",
    PANDIT_FROZEN_CLUSTERING: "Кластеризация PANDIT",
    PANTHER_SELECTED_CLUSTERING: "Кластеризация PANTHER-val",
}
METHODS = (
    UNIFORM,
    HENIKOFF,
    STANDARD_CLUSTERING,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
    METHOD,
)
PRIMARY_METRICS = (
    "representation_weighted_rmse",
    "quantile_balanced_mae",
    "log_neff_error",
    "phylogenetic_z2",
    "normalized_tree_wasserstein",
)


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
    baseline: str,
    metric: str,
) -> pd.Series:
    row = comparisons[
        comparisons["first"].eq(baseline)
        & comparisons["second"].eq(METHOD)
        & comparisons["metric"].eq(metric)
    ]
    if len(row) != 1:
        raise AssertionError(f"Missing comparison {baseline}/{metric}")
    return row.iloc[0]


def _plot(
    development_selection: pd.DataFrame,
    development_summary: pd.DataFrame,
    confirmation_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)

    ax = axes[0, 0]
    for row in development_selection.itertuples(index=False):
        ax.scatter(
            row.phylogenetic_z2,
            row.representation_weighted_rmse,
            s=130,
            label=row.variant.replace("_arch__", " / ").replace("_loss", ""),
        )
    ensemble = development_summary[
        development_summary["method_name"].eq(
            "multiscale_or_selected__robust_seed_ensemble"
        )
    ].iloc[0]
    ax.scatter(
        ensemble.phylogenetic_z2,
        ensemble.representation_weighted_rmse,
        marker="*",
        s=260,
        color="#d62828",
        label="выбранный ансамбль 5 seed",
    )
    ax.axvline(
        float(development_selection["z2_gate"].iloc[0]),
        color="black",
        linestyle="--",
        label="5% Z2-порог",
    )
    ax.set_xlabel("Validation Z2 ↓")
    ax.set_ylabel("Validation repr.-weighted RMSE ↓")
    ax.set_title("Development-абляция: architecture × loss")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    means = [_value(confirmation_summary, method, "phylogenetic_z2") for method in METHODS]
    lows = [
        _value(confirmation_summary, method, "phylogenetic_z2", "ci_2.5")
        for method in METHODS
    ]
    highs = [
        _value(confirmation_summary, method, "phylogenetic_z2", "ci_97.5")
        for method in METHODS
    ]
    x = np.arange(len(METHODS))
    ax.errorbar(
        x,
        means,
        yerr=[np.asarray(means) - lows, np.asarray(highs) - means],
        fmt="o",
        capsize=4,
        color="#264653",
    )
    ax.set_xticks(x, [LABELS[value] for value in METHODS], rotation=27, ha="right")
    ax.set_ylabel("Confirmation macro Z2 ↓")
    ax.set_title("Независимые новые 200 семейств")

    ax = axes[1, 0]
    baselines = (HENIKOFF, PANTHER_SELECTED_CLUSTERING)
    ratios = np.asarray(
        [
            [
                _value(confirmation_summary, METHOD, metric)
                / _value(confirmation_summary, baseline, metric)
                for metric in PRIMARY_METRICS
            ]
            for baseline in baselines
        ]
    )
    image = ax.imshow(ratios, cmap="RdYlGn_r", vmin=0.7, vmax=1.3, aspect="auto")
    ax.set_xticks(
        range(len(PRIMARY_METRICS)),
        ["repr.-RMSE", "Q-balanced", "log-Neff", "Z2", "Tree-W"],
        rotation=24,
        ha="right",
    )
    ax.set_yticks(range(len(baselines)), [LABELS[value] for value in baselines])
    ax.set_title("Ошибка модели / ошибка baseline (<1 лучше)")
    for row in range(ratios.shape[0]):
        for column in range(ratios.shape[1]):
            ax.text(column, row, f"{ratios[row, column]:.2f}", ha="center", va="center")
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    strata = (
        ("mae_zero", "нулевые"),
        ("mae_low_positive", "малые"),
        ("mae_middle_positive", "средние"),
        ("mae_high_positive", "большие"),
    )
    x = np.arange(len(strata))
    width = 0.25
    for offset, method in enumerate((HENIKOFF, PANTHER_SELECTED_CLUSTERING, METHOD)):
        ax.bar(
            x + (offset - 1) * width,
            [_value(confirmation_summary, method, metric) for metric, _ in strata],
            width,
            label=LABELS[method],
        )
    ax.set_xticks(x, [label for _, label in strata])
    ax.set_ylabel("MAE внутри группы весов ↓")
    ax.set_title("Где именно уменьшается ошибка")
    ax.legend(fontsize=8)

    figure.suptitle("Многомасштабная модель: независимое подтверждение", fontsize=16)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def summarize_multiscale_confirmation(
    development_dir: str | Path,
    confirmation_dataset_dir: str | Path,
    confirmation_dir: str | Path,
    output_report: str | Path,
) -> dict:
    development_dir = Path(development_dir)
    confirmation_dataset_dir = Path(confirmation_dataset_dir)
    confirmation_dir = Path(confirmation_dir)
    output_report = Path(output_report)
    selection = pd.read_csv(
        development_dir / "architecture_objective_selection.csv"
    )
    development_summary = pd.read_csv(development_dir / "validation_summary.csv")
    summary = pd.read_csv(confirmation_dir / "metrics_summary.csv")
    comparisons = pd.read_csv(confirmation_dir / "paired_error_comparisons.csv")
    runtime = json.loads((confirmation_dir / "runtime_summary.json").read_text())
    protocol = json.loads((confirmation_dir / "protocol.json").read_text())
    manifest = pd.read_csv(confirmation_dataset_dir / "family_manifest.csv")

    best_classical = min(
        (HENIKOFF, PANTHER_SELECTED_CLUSTERING),
        key=lambda method: _value(summary, method, "representation_weighted_rmse"),
    )
    z2_reference = min(
        _value(summary, HENIKOFF, "phylogenetic_z2"),
        _value(summary, PANTHER_SELECTED_CLUSTERING, "phylogenetic_z2"),
    )
    model_z2 = _value(summary, METHOD, "phylogenetic_z2")
    z2_gate_passed = model_z2 <= 1.05 * z2_reference
    confirmation_passed = z2_gate_passed
    for baseline in (HENIKOFF, PANTHER_SELECTED_CLUSTERING):
        for metric in (
            "representation_weighted_rmse",
            "quantile_balanced_mae",
            "log_neff_error",
        ):
            comparison = _comparison(comparisons, baseline, metric)
            confirmation_passed &= float(comparison["ci_2.5"]) > 0

    selected = selection.loc[selection["selected"]].iloc[0]
    development_rows = "\n".join(
        f"| {row.variant} | {row.representation_weighted_rmse:.4f} | "
        f"{row.quantile_balanced_mae:.4f} | {row.log_neff_error:.4f} | "
        f"{row.phylogenetic_z2:.5f} | {int(row.selected_epochs)} | "
        f"{'да' if row.selected else ''} |"
        for row in selection.itertuples(index=False)
    )
    result_rows = []
    for method in METHODS:
        z2 = _value(summary, method, "phylogenetic_z2")
        low = _value(summary, method, "phylogenetic_z2", "ci_2.5")
        high = _value(summary, method, "phylogenetic_z2", "ci_97.5")
        result_rows.append(
            f"| {LABELS[method]} | {_value(summary, method, 'representation_weighted_rmse'):.4f} | "
            f"{_value(summary, method, 'quantile_balanced_mae'):.4f} | "
            f"{_value(summary, method, 'log_neff_error'):.4f} | "
            f"{z2:.6f} [{low:.6f}; {high:.6f}] | "
            f"{_value(summary, method, 'normalized_tree_wasserstein'):.4f} |"
        )

    comparison_lines = []
    for baseline in (HENIKOFF, PANTHER_SELECTED_CLUSTERING):
        values = []
        for metric in (
            "representation_weighted_rmse",
            "quantile_balanced_mae",
            "log_neff_error",
        ):
            row = _comparison(comparisons, baseline, metric)
            values.append(
                f"{metric}: {float(row['mean_delta']):+.4f} "
                f"[{float(row['ci_2.5']):+.4f}; {float(row['ci_97.5']):+.4f}]"
            )
        comparison_lines.append(
            f"- Против {LABELS[baseline]} (baseline − model; плюс означает преимущество модели): "
            + "; ".join(values)
            + "."
        )

    plot_path = output_report.with_name("panther_multiscale_confirmation.png")
    _plot(selection, development_summary, summary, plot_path)
    verdict = (
        "Критерий подтверждения выполнен"
        if confirmation_passed
        else "Критерий подтверждения полностью не выполнен"
    )
    report = f"""# Многомасштабная модель: выбор направления и независимое подтверждение

## Решение

Направлением улучшения выбрано **качество уравновешивания, а не скорость**. SaAMPLIFY-инференс остаётся дороже MAFFT с Henikoff/кластеризацией. Зато диагностический fresh-200 показал конкретный устранимый дефект старой архитектуры: она лучше классических методов на нулевых, малых и больших целевых весах, но хуже на средних. Поэтому признаки не менялись; один семейный kernel заменён на обучаемую смесь пяти масштабов плотности отдельно для каждой последовательности.

Henikoff использует разнообразие колонок готового MSA, поэтому соревноваться с ним без выравнивания разумно только в чётко определённой downstream-цели, а не в абстрактном «восстановлении всех весов» ([Henikoff & Henikoff, 1994](https://doi.org/10.1016/0022-2836(94)90032-9)). Возможность такого MSA-free подхода основана на том, что PLM-представления действительно несут эволюционный сигнал, хотя не являются готовой заменой филогенетической модели ([Do protein language models learn phylogeny?, 2025](https://doi.org/10.1093/bib/bbaf047)).

## Заранее зафиксированный критерий

- Основная метрика: representation-weighted RMSE — крупные ошибки по высоким GSC94-весам штрафуются квадратично и получают большую массу.
- Дополнительные требования: улучшить quantile-balanced MAE и абсолютную log-ошибку Neff относительно Henikoff и лучшей PANTHER-кластеризации.
- Ограничение: macro Z2 не хуже лучшего классического метода более чем на 5%.
- Первые fresh-200 использовались только как источник гипотезы. Выбор architecture × loss сделан на исходных train-600/validation-200. Подтверждение — следующие независимые 200 семейств, ранги {protocol['sampling_rank_min']}–{protocol['sampling_rank_max']}.

## Development-абляция

| Вариант | Repr.-RMSE ↓ | Q-balanced MAE ↓ | log-Neff ↓ | Z2 ↓ | Эпох | Выбран |
|---|---:|---:|---:|---:|---:|:---:|
{development_rows}

Выбран **{selected['variant']}**, {int(selected['selected_epochs'])} эпох. Новая robust-loss была отвергнута: она сильнее уменьшала tail-ошибки, но слишком ухудшала Z2. После усреднения пяти seed development-ансамбль получил repr.-RMSE {float(development_summary.loc[development_summary['method_name'].eq('multiscale_or_selected__robust_seed_ensemble'), 'representation_weighted_rmse'].iloc[0]):.4f} и Z2 {float(development_summary.loc[development_summary['method_name'].eq('multiscale_or_selected__robust_seed_ensemble'), 'phylogenetic_z2'].iloc[0]):.5f}.

## Независимое confirmation-200

В выборке {len(manifest)} семейств и {int(manifest['ANO'].sum()):,} последовательностей; медианный размер {manifest['ANO'].median():.1f}, максимум {int(manifest['ANO'].max())}. Пересечений с прежними 1 200 семействами и точных совпадений последовательностей нет.

| Метод | Repr.-RMSE ↓ | Q-balanced MAE ↓ | log-Neff ↓ | Macro Z2, 95% CI ↓ | Норм. Tree-W ↓ |
|---|---:|---:|---:|---:|---:|
{chr(10).join(result_rows)}

{chr(10).join(comparison_lines)}

**{verdict}.** Отношение Z2 модели к лучшему классическому результату равно {model_z2 / z2_reference:.3f}; допустимый максимум был 1,050. Лучший классический метод по основной tail-метрике — {LABELS[best_classical]}.

![Development и confirmation]({plot_path.resolve()})

## Время и границы утверждения

SaAMPLIFY-эмбеддинги заняли {float(runtime['sa_embedding_compute_seconds']):.1f} с, признаки и пять голов — {float(runtime['adaptive_head_total_seconds']):.1f} с. Henikoff по уже предоставленному MSA занял {float(runtime['henikoff_from_supplied_msa_seconds']):.1f} с, фиксированные кластерные варианты — {float(runtime['all_frozen_clustering_predictions_from_supplied_msa_seconds']):.1f} с. Время построения MSA для классических методов здесь не включено.

Даже при успешном подтверждении корректное утверждение ограничено: модель лучше классических методов по заранее выбранным метрикам уравновешивания и не хуже заданного допуска по Z2; она не быстрее и не обязана иметь меньшую обычную MAE для каждой последовательности. Confirmation-200 после этого отчёта раскрыт и больше не может использоваться для настройки.
"""
    output_report.write_text(report)
    compact = {
        "confirmation_passed": bool(confirmation_passed),
        "model_representation_weighted_rmse": _value(
            summary, METHOD, "representation_weighted_rmse"
        ),
        "model_z2": model_z2,
        "best_classical_z2": z2_reference,
        "z2_ratio": model_z2 / z2_reference,
        "selected_variant": str(selected["variant"]),
        "selected_epochs": int(selected["selected_epochs"]),
    }
    output_report.with_suffix(".json").write_text(
        json.dumps(compact, indent=2, ensure_ascii=False)
    )
    return compact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize multiscale confirmation")
    parser.add_argument("--development-dir", type=Path, required=True)
    parser.add_argument("--confirmation-dataset-dir", type=Path, required=True)
    parser.add_argument("--confirmation-dir", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize_multiscale_confirmation(
        args.development_dir,
        args.confirmation_dataset_dir,
        args.confirmation_dir,
        args.output_report,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
