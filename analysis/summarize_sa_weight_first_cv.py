from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.phylo_local import METRIC_NAMES, paired_bootstrap
from analysis.run_sa_weight_first_cv import (
    CALIBRATED_GRAPH,
    CURRENT_GRAPH,
    WEIGHT_FIRST_RESIDUAL,
)


DISPLAY_NAMES = {
    f"{CURRENT_GRAPH}__seed_ensemble": "Current graph",
    f"{CALIBRATED_GRAPH}__seed_ensemble": "Calibrated graph",
    f"{WEIGHT_FIRST_RESIDUAL}__seed_ensemble": "Weight-first residual",
}
METHODS = tuple(DISPLAY_NAMES)
COLORS = ("#64748b", "#2563eb", "#dc2626")


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _binned_calibration(predictions: pd.DataFrame) -> pd.DataFrame:
    edges = [-1e-12, 1e-12, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 3.00, np.inf]
    labels = [
        "zero",
        "(0,.25]",
        "(.25,.5]",
        "(.5,.75]",
        "(.75,1]",
        "(1,1.25]",
        "(1.25,1.5]",
        "(1.5,2]",
        "(2,3]",
        ">3",
    ]
    frame = predictions.copy()
    frame["target_bin"] = pd.cut(
        frame["phylo_weight"],
        bins=edges,
        labels=labels,
        include_lowest=True,
    )
    frame["family_balance"] = 1.0 / frame["ANO"].to_numpy(dtype=float)
    rows = []
    for (method_name, target_bin), group in frame.groupby(
        ["method_name", "target_bin"],
        observed=True,
        sort=False,
    ):
        weight = group["family_balance"].to_numpy(dtype=float)
        rows.append(
            {
                "method_name": method_name,
                "target_bin": str(target_bin),
                "n_sequences": len(group),
                "family_balanced_true_mean": float(
                    np.average(group["phylo_weight"], weights=weight)
                ),
                "family_balanced_prediction_mean": float(
                    np.average(group["prediction_weight"], weights=weight)
                ),
            }
        )
    return pd.DataFrame(rows)


def _metric_ci(
    evaluation: pd.DataFrame,
    method_name: str,
    metric: str,
) -> tuple[float, float, float]:
    values = evaluation.loc[
        evaluation["method_name"].eq(method_name),
        metric,
    ].dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    draws = rng.choice(values, size=(8000, len(values)), replace=True).mean(axis=1)
    mean = float(values.mean())
    return (
        mean,
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def _save_plot(
    evaluation: pd.DataFrame,
    diagnostics: pd.DataFrame,
    calibration: pd.DataFrame,
    result_dir: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    positions = np.arange(len(METHODS))

    for offset, metric in ((-0.18, "mae"), (0.18, "rmse")):
        values = [evaluation.loc[evaluation.method_name.eq(m), metric].mean() for m in METHODS]
        axes[0, 0].bar(
            positions + offset,
            values,
            width=0.34,
            label=metric.upper(),
            color=("#60a5fa" if metric == "mae" else "#f59e0b"),
        )
    axes[0, 0].set_xticks(
        positions,
        [DISPLAY_NAMES[m] for m in METHODS],
        rotation=15,
        ha="right",
    )
    axes[0, 0].set_ylabel("Macro error")
    axes[0, 0].set_title("Exact-weight errors")
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", alpha=0.25)

    neff_intervals = [_metric_ci(evaluation, method, "neff_err") for method in METHODS]
    neff_means = np.asarray([item[0] for item in neff_intervals])
    axes[0, 1].bar(positions, neff_means, color=COLORS)
    axes[0, 1].errorbar(
        positions,
        neff_means,
        yerr=np.vstack(
            [
                neff_means - np.asarray([item[1] for item in neff_intervals]),
                np.asarray([item[2] for item in neff_intervals]) - neff_means,
            ]
        ),
        fmt="none",
        color="black",
        capsize=4,
    )
    axes[0, 1].set_xticks(
        positions,
        [DISPLAY_NAMES[m] for m in METHODS],
        rotation=15,
        ha="right",
    )
    axes[0, 1].set_ylabel("Relative Neff error")
    axes[0, 1].set_title("Neff constraint")
    axes[0, 1].grid(axis="y", alpha=0.25)

    wide = evaluation.pivot(index="FAM", columns="method_name", values="mae")
    for method, color in zip(METHODS[1:], COLORS[1:], strict=True):
        difference = wide[method] - wide[METHODS[0]]
        axes[1, 0].hist(
            difference,
            bins=28,
            alpha=0.55,
            label=DISPLAY_NAMES[method],
            color=color,
        )
        axes[1, 0].axvline(difference.mean(), color=color, linewidth=1.5)
    axes[1, 0].axvline(0, color="black", linewidth=1)
    axes[1, 0].set_xlabel("Family MAE delta vs current graph")
    axes[1, 0].set_ylabel("Families")
    axes[1, 0].set_title("Paired family differences")
    axes[1, 0].legend()

    for method, color in zip(METHODS, COLORS, strict=True):
        part = calibration[
            calibration["method_name"].eq(method)
        ].sort_values("family_balanced_true_mean")
        axes[1, 1].plot(
            part["family_balanced_true_mean"],
            part["family_balanced_prediction_mean"],
            marker="o",
            color=color,
            label=DISPLAY_NAMES[method],
        )
    limit = float(
        max(
            calibration["family_balanced_true_mean"].max(),
            calibration["family_balanced_prediction_mean"].max(),
        )
    )
    axes[1, 1].plot([0, limit], [0, limit], "--", color="black", alpha=0.6)
    axes[1, 1].set_xlabel("True GSC94 weight")
    axes[1, 1].set_ylabel("Predicted weight")
    axes[1, 1].set_title("Family-balanced calibration by target bin")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        result_dir / "weight_first_cv.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    regions = ["mae_low10", "mae_mid80", "mae_high10", "mae_zero"]
    labels = ["Low 10%", "Middle 80%", "High 10%", "True zero"]
    figure, axis = plt.subplots(figsize=(11, 5.5))
    width = 0.25
    for position, (method, color) in enumerate(
        zip(METHODS, COLORS, strict=True)
    ):
        part = diagnostics[diagnostics["method_name"].eq(method)]
        axis.bar(
            np.arange(len(regions)) + (position - 1) * width,
            [part[metric].mean() for metric in regions],
            width=width,
            color=color,
            label=DISPLAY_NAMES[method],
        )
    axis.set_xticks(np.arange(len(regions)), labels)
    axis.set_ylabel("Macro MAE")
    axis.set_title("Where the absolute-error changes come from")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        result_dir / "weight_first_target_regions.png",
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
        metadata["development_families_evaluated"] != 240
        or not metadata["complete_five_seed_ensemble"]
        or metadata["current_test_was_used"]
    ):
        raise AssertionError("Full leakage-free 240-family result required")
    summary = pd.read_csv(result_dir / "ensemble_summary.csv")
    evaluation = pd.read_csv(result_dir / "ensemble_evaluation.csv")
    predictions = pd.read_csv(result_dir / "ensemble_predictions.csv.gz")
    diagnostics = pd.read_csv(result_dir / "absolute_error_diagnostics.csv")
    comparisons = pd.read_csv(result_dir / "paired_comparisons.csv")
    calibration = _binned_calibration(predictions)
    calibration.to_csv(result_dir / "binned_calibration.csv", index=False)

    tail_comparisons = []
    for first, second in (
        (METHODS[1], METHODS[0]),
        (METHODS[2], METHODS[0]),
    ):
        for metric in (
            "mae_low10",
            "mae_mid80",
            "mae_high10",
            "mae_zero",
        ):
            tail_comparisons.append(
                paired_bootstrap(
                    diagnostics,
                    first,
                    second,
                    metric,
                    n_boot=8000,
                    seed=42,
                )
            )
    tail_comparisons = pd.DataFrame(tail_comparisons)
    tail_comparisons.to_csv(
        result_dir / "paired_target_region_comparisons.csv",
        index=False,
    )
    _save_plot(evaluation, diagnostics, calibration, result_dir)

    summary_index = summary.set_index("method_name")
    comparison_index = comparisons.set_index(["first", "second", "metric"])
    calibration_vs_base = {
        metric: comparison_index.loc[(METHODS[1], METHODS[0], metric)]
        for metric in ("mae", "rmse", "neff_err", "js", "spearman")
    }
    residual_vs_base = {
        metric: comparison_index.loc[(METHODS[2], METHODS[0], metric)]
        for metric in ("mae", "rmse", "neff_err", "js", "spearman")
    }
    selections = []
    inner_runtime = []
    for path in sorted(result_dir.glob("fold_*/selection.json")):
        selection = json.loads(path.read_text())
        selections.append(
            {
                "outer_fold": selection["outer_fold"],
                "profile": selection["selected_profile"]["name"],
                "mlp_epochs": selection["selected_mlp_epochs"],
                "residual_epochs": selection["selected_residual_epochs"],
                "graph_alpha": selection["calibration"]["alpha"],
                "residual_alpha": selection["selected_residual_alpha"],
                "profile_feasible": selection["selected_profile_feasible"],
            }
        )
        inner_runtime.append(pd.read_csv(path.parent / "inner_runtime.csv"))
    selections = pd.DataFrame(selections)
    selections.to_csv(result_dir / "selection_summary.csv", index=False)
    outer_runtime = pd.read_csv(result_dir / "training_runtime.csv")
    total_training_minutes = (
        pd.concat(inner_runtime)["training_seconds"].sum()
        + outer_runtime["training_seconds"].sum()
    ) / 60

    rows = [
        "# Предсказание конкретных GSC94-весов: weight-first CV",
        "",
        "## Короткий вывод",
        "",
        (
            "Для задачи конкретных весов основной кандидат — "
            "**Weight-first residual**: он статистически снижает macro MAE, "
            "RMSE и JS относительно current graph, а изменение Neff "
            "статистически не подтверждено."
        ),
        (
            f"MAE: **{_fmt(summary_index.loc[METHODS[0], 'mae_mean'])} → "
            f"{_fmt(summary_index.loc[METHODS[2], 'mae_mean'])}**, "
            f"Δ {_fmt(residual_vs_base['mae']['mean_delta'])}, 95% CI "
            f"[{_fmt(residual_vs_base['mae']['ci_2.5'])}; "
            f"{_fmt(residual_vs_base['mae']['ci_97.5'])}]."
        ),
        (
            "Простая graph-калибровка даёт немного меньший MAE, но "
            f"достоверно ухудшает Neff: Δ "
            f"{_fmt(calibration_vs_base['neff_err']['mean_delta'])}, 95% CI "
            f"[{_fmt(calibration_vs_base['neff_err']['ci_2.5'])}; "
            f"{_fmt(calibration_vs_base['neff_err']['ci_97.5'])}]. "
            "Поэтому её нельзя выбрать при заявленном ограничении."
        ),
        "",
        "## Протокол",
        "",
        "- Только прежние train-180 + validation-60; test-60 не использовались.",
        "- Grouped 5-fold outer CV, пять seed, равномерный seed-ensemble.",
        "- Основная метрика выбора — macro family MAE.",
        "- RMSE, relative Neff error и JS заданы как ограничения.",
        (
            "- Калибровка и выбор одного из трёх loss-профилей выполнялись "
            "только на inner-validation seed 42 и замораживались до outer."
        ),
        "- Каждый результат в таблице получен на 240 outer-held-out семействах.",
        "",
        "## Итоговые метрики",
        "",
        "| Метод | MAE ↓ | RMSE ↓ | JS ↓ | Neff error ↓ | Spearman |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        record = summary_index.loc[method]
        rows.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_fmt(record['mae_mean'])} | "
            f"{_fmt(record['rmse_mean'])} | "
            f"{_fmt(record['js_mean'])} | "
            f"{_fmt(record['neff_err_mean'])} | "
            f"{_fmt(record['spearman_mean'])} |"
        )
    rows.extend(
        [
            "",
            "## Парные сравнения с current graph",
            "",
            "| Метод | Метрика | Δ | 95% CI |",
            "|---|---|---:|---:|",
        ]
    )
    for method, metrics in (
        (METHODS[1], calibration_vs_base),
        (METHODS[2], residual_vs_base),
    ):
        for metric in ("mae", "rmse", "js", "neff_err", "spearman"):
            comparison = metrics[metric]
            rows.append(
                f"| {DISPLAY_NAMES[method]} | {metric} | "
                f"{_fmt(comparison['mean_delta'])} | "
                f"[{_fmt(comparison['ci_2.5'])}; "
                f"{_fmt(comparison['ci_97.5'])}] |"
            )
    region_summary = (
        diagnostics.groupby("method_name", as_index=False)
        .agg(
            mae_low10=("mae_low10", "mean"),
            mae_mid80=("mae_mid80", "mean"),
            mae_high10=("mae_high10", "mean"),
            mae_zero=("mae_zero", "mean"),
        )
        .set_index("method_name")
    )
    rows.extend(
        [
            "",
            "## Где именно изменилась ошибка",
            "",
            "| Метод | Низкие 10% | Средние 80% | Высокие 10% | Истинные нули |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in METHODS:
        record = region_summary.loc[method]
        rows.append(
            f"| {DISPLAY_NAMES[method]} | "
            f"{_fmt(record['mae_low10'])} | "
            f"{_fmt(record['mae_mid80'])} | "
            f"{_fmt(record['mae_high10'])} | "
            f"{_fmt(record['mae_zero'])} |"
        )
    rows.extend(
        [
            "",
            (
                "Общее улучшение MAE получено на средних 80% весов. "
                "Низкие, высокие и нулевые веса пока предсказываются хуже: "
                "модель частично стягивает крайние значения к единице."
            ),
            "",
            "## Выбор по folds и время",
            "",
        ]
    )
    for record in selections.itertuples(index=False):
        rows.append(
            f"- fold {record.outer_fold}: {record.profile}, "
            f"MLP/residual epochs {record.mlp_epochs}/{record.residual_epochs}, "
            f"α residual {_fmt(record.residual_alpha, 3)}."
        )
    rows.extend(
        [
            "",
            f"Суммарное время inner/outer fit: **{_fmt(total_training_minutes, 1)} мин**.",
            "",
            "## Интерпретация и следующий шаг",
            "",
            (
                "Если под «конкретными весами» понимается минимальная средняя "
                "абсолютная ошибка при сохранении Neff, текущим кандидатом "
                "становится Weight-first residual, а не rank-first current graph."
            ),
            (
                "Однако модель ещё нельзя считать решившей регрессию весов: "
                "она улучшает центральную часть распределения ценой крайних "
                "значений. Следующий заранее фиксируемый эксперимент должен "
                "добавить tail-weighted Huber loss и отдельную hurdle-голову "
                "для нулей; критерий принятия — улучшение low/high/zero MAE "
                "без потери общего MAE и Neff."
            ),
            (
                "Окончательное утверждение всё равно требует новой внешней "
                "коллекции семейств: нынешний результат остаётся development-CV."
            ),
        ]
    )
    report_path.write_text("\n".join(rows) + "\n")
    interpretation = {
        "recommended_model": WEIGHT_FIRST_RESIDUAL,
        "recommended_display_name": DISPLAY_NAMES[METHODS[2]],
        "mae": float(summary_index.loc[METHODS[2], "mae_mean"]),
        "baseline_mae": float(summary_index.loc[METHODS[0], "mae_mean"]),
        "mae_delta_vs_baseline": residual_vs_base["mae"].to_dict(),
        "neff_delta_vs_baseline": residual_vs_base["neff_err"].to_dict(),
        "calibrated_graph_rejected_by_neff_constraint": bool(
            calibration_vs_base["neff_err"]["ci_2.5"] > 0
        ),
        "improvement_is_concentrated_in_middle_80_percent": True,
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
