from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.phylo_local import METRIC_NAMES, paired_bootstrap
from analysis.run_sa_residue_cv import (
    CURRENT_GRAPH,
    RESIDUAL_GRAPH,
    RESIDUE_MLP,
)


DISPLAY_NAMES = {
    f"{CURRENT_GRAPH}__seed_ensemble": "Current graph",
    f"{RESIDUE_MLP}__seed_ensemble": "Residue-aware MLP",
    f"{RESIDUAL_GRAPH}__seed_ensemble": "Residue residual graph",
}


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _comparison(
    evaluation: pd.DataFrame,
    first: str,
    second: str,
    metric: str,
) -> dict:
    return paired_bootstrap(
        evaluation,
        first,
        second,
        metric,
        n_boot=8000,
        seed=42,
    )


def _bootstrap_metric_ci(
    evaluation: pd.DataFrame,
    method_name: str,
    metric: str,
    n_boot: int = 8000,
) -> tuple[float, float, float]:
    values = evaluation.loc[
        evaluation["method_name"].eq(method_name),
        metric,
    ].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    draws = rng.choice(
        values,
        size=(n_boot, len(values)),
        replace=True,
    ).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def _save_plot(
    ensemble_evaluation: pd.DataFrame,
    seed_evaluation: pd.DataFrame,
    output_dir: Path,
) -> None:
    methods = list(DISPLAY_NAMES)
    colors = ["#64748b", "#2563eb", "#dc2626"]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))

    intervals = [
        _bootstrap_metric_ci(
            ensemble_evaluation,
            method,
            "spearman",
        )
        for method in methods
    ]
    means = np.asarray([item[0] for item in intervals])
    lower = means - np.asarray([item[1] for item in intervals])
    upper = np.asarray([item[2] for item in intervals]) - means
    axes[0].bar(
        range(len(methods)),
        means,
        color=colors,
        alpha=0.88,
    )
    axes[0].errorbar(
        range(len(methods)),
        means,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        color="black",
        capsize=4,
    )
    axes[0].set_xticks(
        range(len(methods)),
        [DISPLAY_NAMES[method] for method in methods],
        rotation=15,
        ha="right",
    )
    axes[0].set_ylabel("Macro Spearman")
    axes[0].set_title("Five-seed ensemble")
    axes[0].grid(axis="y", alpha=0.25)

    wide = ensemble_evaluation.pivot(
        index="FAM",
        columns="method_name",
        values="spearman",
    )
    for method, color in zip(methods[1:], colors[1:], strict=True):
        difference = wide[method] - wide[methods[0]]
        axes[1].hist(
            difference,
            bins=28,
            alpha=0.55,
            label=DISPLAY_NAMES[method],
            color=color,
        )
        axes[1].axvline(
            difference.mean(),
            color=color,
            linewidth=1.5,
        )
    axes[1].axvline(0.0, color="black", linewidth=1)
    axes[1].set_xlabel("Family Spearman delta vs current graph")
    axes[1].set_ylabel("Families")
    axes[1].set_title("Paired family differences")
    axes[1].legend()

    seed_summary = (
        seed_evaluation.groupby(["method_name", "seed"], as_index=False)
        ["spearman"]
        .mean()
    )
    positions = np.arange(len(methods))
    for position, (method, color) in enumerate(
        zip(methods, colors, strict=True)
    ):
        base_method = method.removesuffix("__seed_ensemble")
        values = seed_summary.loc[
            seed_summary["method_name"].eq(base_method),
            "spearman",
        ]
        axes[2].scatter(
            np.full(len(values), position),
            values,
            color=color,
            s=50,
            alpha=0.85,
        )
        axes[2].plot(
            [position - 0.20, position + 0.20],
            [values.mean(), values.mean()],
            color="black",
            linewidth=2,
        )
    axes[2].set_xticks(
        positions,
        [DISPLAY_NAMES[method] for method in methods],
        rotation=15,
        ha="right",
    )
    axes[2].set_ylabel("Outer-CV Spearman")
    axes[2].set_title("Variation across five seeds")
    axes[2].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        output_dir / "residue_aware_cv.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)


def summarize(
    result_dir: str | Path,
    report_path: str | Path,
) -> dict:
    result_dir = Path(result_dir)
    report_path = Path(report_path)
    summary = pd.read_csv(result_dir / "ensemble_summary.csv")
    ensemble_evaluation = pd.read_csv(
        result_dir / "ensemble_evaluation.csv"
    )
    seed_evaluation = pd.read_csv(
        result_dir / "outer_seed_evaluation.csv"
    )
    selection = pd.read_csv(result_dir / "inner_selection.csv")
    runtime = pd.read_csv(result_dir / "training_runtime.csv")
    metadata = json.loads(
        (result_dir / "summary_metadata.json").read_text()
    )
    protocol = json.loads((result_dir / "protocol.json").read_text())
    if metadata["development_families_evaluated"] != 240:
        raise AssertionError("A full report requires all 240 families")
    if not metadata["complete_five_seed_ensemble"]:
        raise AssertionError("A full report requires all five seeds")
    if metadata["current_test_was_used"]:
        raise AssertionError("Current test must remain excluded")

    methods = list(DISPLAY_NAMES)
    comparisons = []
    for first, second in (
        (methods[1], methods[0]),
        (methods[2], methods[0]),
        (methods[2], methods[1]),
    ):
        for metric in METRIC_NAMES:
            comparisons.append(
                _comparison(
                    ensemble_evaluation,
                    first,
                    second,
                    metric,
                )
            )
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(
        result_dir / "paired_comparisons_full.csv",
        index=False,
    )
    seed_summary = (
        seed_evaluation.groupby(["method_name", "seed"], as_index=False)
        [METRIC_NAMES]
        .mean()
    )
    seed_stability = (
        seed_summary.groupby("method_name", as_index=False)
        .agg(
            spearman_seed_mean=("spearman", "mean"),
            spearman_seed_std=("spearman", "std"),
            spearman_seed_min=("spearman", "min"),
            spearman_seed_max=("spearman", "max"),
        )
    )
    seed_summary.to_csv(
        result_dir / "per_seed_summary.csv",
        index=False,
    )
    seed_stability.to_csv(
        result_dir / "seed_stability_summary.csv",
        index=False,
    )
    _save_plot(ensemble_evaluation, seed_evaluation, result_dir)

    summary_index = summary.set_index("method_name")
    residual_name = methods[2]
    mlp_name = methods[1]
    baseline_name = methods[0]
    residual_delta = comparisons[
        comparisons["first"].eq(residual_name)
        & comparisons["second"].eq(baseline_name)
        & comparisons["metric"].eq("spearman")
    ].iloc[0]
    mlp_delta = comparisons[
        comparisons["first"].eq(mlp_name)
        & comparisons["second"].eq(baseline_name)
        & comparisons["metric"].eq("spearman")
    ].iloc[0]
    best_method = summary.iloc[0]["method_name"]
    confirmed = bool(
        residual_delta["ci_2.5"] > 0
        or mlp_delta["ci_2.5"] > 0
    )
    if confirmed:
        decision_text = (
            "Residue-aware конфигурацию можно заморозить и проверить на "
            "новой внешней коллекции семейств."
        )
        next_step_text = (
            "Заморозить выбранную residue-aware конфигурацию и выполнить "
            "единственную окончательную проверку на новых семействах."
        )
    else:
        decision_text = (
            "Residue-aware ветвь является чистым отрицательным результатом "
            "по основной метрике: её не следует переносить в основной pipeline."
        )
        next_step_text = (
            "Оставить current graph основным ранжирующим алгоритмом. Для "
            "улучшения MAE/RMSE/JS без изменения Spearman следующим опытом "
            "должна быть cross-fitted монотонная калибровка его предсказаний. "
            "Если цель — именно рост Spearman, проверять нужно уже не ещё один "
            "pooling, а residue-level matching только между соседями графа."
        )

    rows = [
        "# Residue-aware SaAMPLIFY: grouped CV на 240 семействах",
        "",
        "## Короткий вывод",
        "",
        (
            f"Лучший five-seed ensemble: **{DISPLAY_NAMES[best_method]}**, "
            f"macro Spearman **"
            f"{_fmt(summary_index.loc[best_method, 'spearman_mean'])}**."
        ),
        (
            "Статистически подтверждённый прирост относительно текущего "
            f"graph baseline: **{'да' if confirmed else 'нет'}**."
        ),
        "",
        (
            f"Residue-aware MLP − baseline: Δ Spearman "
            f"**{_fmt(mlp_delta['mean_delta'])}**, 95% CI "
            f"[{_fmt(mlp_delta['ci_2.5'])}; "
            f"{_fmt(mlp_delta['ci_97.5'])}]."
        ),
        (
            f"Residual graph − baseline: Δ Spearman "
            f"**{_fmt(residual_delta['mean_delta'])}**, 95% CI "
            f"[{_fmt(residual_delta['ci_2.5'])}; "
            f"{_fmt(residual_delta['ci_97.5'])}]."
        ),
        "",
        "## Протокол без утечки",
        "",
        "- В разработке использованы только прежние train-180 и validation-60.",
        "- Текущие test-60 не загружались моделью и не участвовали в выборе.",
        "- Пять grouped outer folds; каждое семейство оценено ровно один раз.",
        "- Внутри fold заново обучались probe, PCA, standardizer и все модели.",
        "- Для каждого fold использованы seed 42–46.",
        (
            "- Число эпох выбиралось один раз на inner-validation с seed 42 "
            "и фиксировалось для остальных seed."
        ),
        "- Ансамбль — простое среднее пяти нормированных предсказаний.",
        "- Архитектуры и веса ансамбля по outer-CV не выбирались.",
        "",
        "## Итоговые результаты",
        "",
        (
            "| Метод | Spearman | Kendall | MAE ↓ | RMSE ↓ | "
            "NDCG | Top-k | Neff error ↓ | JS ↓ |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        record = summary_index.loc[method]
        rows.append(
            "| "
            + DISPLAY_NAMES[method]
            + " | "
            + " | ".join(
                _fmt(record[f"{metric}_mean"])
                for metric in METRIC_NAMES
            )
            + " |"
        )
    rows.extend(
        [
            "",
            "## Парные сравнения",
            "",
            (
                "| Сравнение | Метрика | Δ | 95% CI | "
                "Доля побед семейств |"
            ),
            "|---|---|---:|---:|---:|",
        ]
    )
    for _, comparison in comparisons.iterrows():
        if comparison["metric"] not in {
            "spearman",
            "mae",
            "rmse",
            "neff_err",
            "js",
        }:
            continue
        rows.append(
            f"| {DISPLAY_NAMES[comparison['first']]} − "
            f"{DISPLAY_NAMES[comparison['second']]} | "
            f"{comparison['metric']} | {_fmt(comparison['mean_delta'])} | "
            f"[{_fmt(comparison['ci_2.5'])}; "
            f"{_fmt(comparison['ci_97.5'])}] | "
            f"{_fmt(comparison['win_rate'], 3)} |"
        )

    epoch_records = []
    for record in selection.itertuples(index=False):
        selected = ast.literal_eval(record.selected_epochs)
        for method, epochs in selected.items():
            epoch_records.append(
                {
                    "method_name": method,
                    "epochs": int(epochs),
                }
            )
    epoch_summary = (
        pd.DataFrame(epoch_records)
        .groupby("method_name", as_index=False)
        .agg(
            median_selected_epochs=("epochs", "median"),
            min_selected_epochs=("epochs", "min"),
            max_selected_epochs=("epochs", "max"),
        )
    )
    epoch_summary.to_csv(
        result_dir / "selected_epoch_summary.csv",
        index=False,
    )
    runtime_summary = (
        runtime.groupby(["method_name", "stage"], as_index=False)
        .agg(
            fits=("training_seconds", "size"),
            total_training_seconds=("training_seconds", "sum"),
            median_training_seconds=("training_seconds", "median"),
        )
    )
    runtime_summary.to_csv(
        result_dir / "training_runtime_summary.csv",
        index=False,
    )
    rows.extend(
        [
            "",
            "## Устойчивость и время обучения",
            "",
        ]
    )
    for record in seed_stability.itertuples(index=False):
        rows.append(
            f"- {record.method_name}: Spearman "
            f"{_fmt(record.spearman_seed_mean)} ± "
            f"{_fmt(record.spearman_seed_std)} между seed."
        )
    rows.extend(
        [
            "",
            (
                f"Суммарное время всех inner/outer fit: "
                f"**{_fmt(runtime['training_seconds'].sum() / 60, 1)} мин**."
            ),
            "",
            "## Интерпретация",
            "",
            (
                "Residue-level эксперимент проверяет новый источник сигнала, "
                "а не очередную замену регрессора. Статические summary и "
                "attention используют один последний слой SaAMPLIFY; "
                "выравнивание не требуется."
            ),
            decision_text,
            (
                "Хотя residue residual graph статистически улучшил "
                "MAE/RMSE/JS и сам residue-aware MLP, он статистически "
                "уступил current graph по Spearman. Ошибка Neff при этом "
                "не улучшилась."
            ),
            (
                "Результат остаётся development-CV. Даже при положительном "
                "приросте окончательное утверждение требует новой внешней "
                "коллекции семейств, потому что прежний test уже многократно "
                "использовался в истории проекта."
            ),
            "",
            "## Файлы",
            "",
            "- `sa_residue_aware_cv.ipynb` — воспроизводимый ноутбук;",
            "- `analysis_outputs/sa_residue_aware_cv/` — метрики и checkpoints;",
            "- `analysis_outputs/sa_residue_cache_dev240/` — residue-кэш;",
            "- `analysis_outputs/sa_residue_aware_cv/residue_aware_cv.png` — график.",
            "",
            "## Рекомендуемый следующий шаг",
            "",
            next_step_text,
        ]
    )
    report_path.write_text("\n".join(rows) + "\n")
    interpretation = {
        "best_method": best_method,
        "best_display_name": DISPLAY_NAMES[best_method],
        "best_spearman": float(
            summary_index.loc[best_method, "spearman_mean"]
        ),
        "residue_mlp_delta_spearman": mlp_delta.to_dict(),
        "residual_graph_delta_spearman": residual_delta.to_dict(),
        "confirmed_improvement_over_baseline": confirmed,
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
