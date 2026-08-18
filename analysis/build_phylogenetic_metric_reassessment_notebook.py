from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def build_notebook(output_path: str | Path, execute: bool = False) -> Path:
    output_path = Path(output_path)
    notebook = nbformat.v4.new_notebook()
    notebook["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook["metadata"]["language_info"] = {
        "name": "python",
        "version": "3",
    }
    notebook["cells"] = [
        nbformat.v4.new_markdown_cell(
            """# Переоценка предсказаний филогенетических весов

Ноутбук повторно оценивает уже сохранённые outer-CV предсказания и не обучает
модели. Основная метрика — нормированный tree-Wasserstein (эквивалент
нормированного weighted UniFrac для распределений на листьях эталонного
дерева). Дополнительно проверяются выигрыш MAE относительно единичных весов,
ошибка Neff и ошибки в разных областях целевого распределения.

В анализ входят только 240 development-семейств. Старые test-60 не используются."""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import subprocess

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
PREDICTIONS = ROOT / "analysis_outputs/sa_weight_first_cv/ensemble_predictions.csv.gz"
ROWS = ROOT / "analysis_outputs/full_split_300/full_300_rows.csv.gz"
PANDIT = Path("data/Pandit17.0.gz")
RESULTS = ROOT / "analysis_outputs/phylogenetic_metric_reassessment"
REPORT = ROOT / "PHYLOGENETIC_METRIC_REASSESSMENT_RU.md"

# Пересчёт быстрый, но выключен, чтобы выполненная версия ноутбука не меняла файлы.
RUN_REASSESSMENT = False
assert PREDICTIONS.exists() and ROWS.exists()
assert RESULTS.exists() and REPORT.exists()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. Протокол

Каждое семейство оценивается как одна независимая единица. Доверительные
интервалы получены парным bootstrap по семействам. Положительный skill означает
улучшение относительно стандартного варианта «один вес на последовательность»."""
        ),
        nbformat.v4.new_code_cell(
            """if RUN_REASSESSMENT:
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.run_phylogenetic_metric_reassessment",
            "--predictions", str(PREDICTIONS),
            "--rows", str(ROWS),
            "--pandit", str(PANDIT),
            "--output", str(RESULTS),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.summarize_phylogenetic_metric_reassessment",
            "--result-dir", str(RESULTS),
            "--report", str(REPORT),
        ],
        cwd=ROOT,
        check=True,
    )

protocol = json.loads((RESULTS / "protocol.json").read_text())
display(pd.Series(protocol, name="value").to_frame())"""
        ),
        nbformat.v4.new_markdown_cell("## 2. Средние метрики по 240 семействам"),
        nbformat.v4.new_code_cell(
            """summary = pd.read_csv(RESULTS / "phylogenetic_metrics_summary.csv")
metrics = [
    "normalized_tree_wasserstein",
    "tree_wasserstein_skill",
    "mae_skill",
    "quantile_balanced_mae",
    "log_neff_error",
]
table = (
    summary[summary["metric"].isin(metrics)]
    .pivot(index="method_name", columns="metric", values="mean")
    .reindex(columns=metrics)
)
display(table.round(4))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 3. Парные сравнения

В таблице `first − second`. Для ошибок отрицательная разница означает улучшение,
для skill — положительная. Интервал, не пересекающий ноль, считается
подтверждённым различием."""
        ),
        nbformat.v4.new_code_cell(
            """comparisons = pd.read_csv(RESULTS / "paired_comparisons.csv")
key_metrics = [
    "normalized_tree_wasserstein",
    "tree_wasserstein_skill",
    "mae_skill",
    "quantile_balanced_mae",
    "log_neff_error",
]
display(
    comparisons[comparisons["metric"].isin(key_metrics)][
        ["first", "second", "metric", "mean_delta", "ci_2.5", "ci_97.5", "win_rate"]
    ].round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 4. Ошибки в разных областях весов"),
        nbformat.v4.new_code_cell(
            """region_metrics = [
    "mae_zero",
    "mae_low_positive",
    "mae_middle_positive",
    "mae_high_positive",
]
region_table = (
    summary[summary["metric"].isin(region_metrics)]
    .pivot(index="method_name", columns="metric", values="mean")
    .reindex(columns=region_metrics)
)
display(region_table.round(4))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 5. Насколько стабилен сам эталон

Целевые GSC94-веса зависят от корня дерева. Ниже midpoint-эталон сравнивается
с двумя альтернативными вариантами rooting. Это нижняя оценка шума разметки:
она не включает неопределённость выравнивания, топологии и длин ветвей."""
        ),
        nbformat.v4.new_code_cell(
            """rooting = pd.read_csv(
    RESULTS / "reference_rooting_variability_summary.csv"
)
display(
    rooting[rooting["metric"].isin(
        ["normalized_tree_wasserstein", "mae", "quantile_balanced_mae", "log_neff_error"]
    )]
    .pivot(index="method_name", columns="metric", values="mean")
    .round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Общая визуализация"),
        nbformat.v4.new_code_cell(
            """display(
    Image(filename=str(RESULTS / "phylogenetic_metric_reassessment.png"))
)"""
        ),
        nbformat.v4.new_markdown_cell("## 7. Итоговая интерпретация"),
        nbformat.v4.new_code_cell(
            """interpretation = json.loads(
    (RESULTS / "interpretation.json").read_text()
)
display(pd.Series({
    "Обе новые модели улучшают основную метрику": interpretation[
        "both_new_models_improve_primary_vs_current"
    ],
    "Обе нарушают ограничение по крайним весам": interpretation[
        "both_new_models_fail_quantile_constraint"
    ],
    "Есть единственный Pareto-победитель": interpretation[
        "pareto_winner_exists"
    ],
    "Использованы test-60": interpretation["current_test_was_used"],
}))
display(Markdown(REPORT.read_text()))"""
        ),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output_path)
    if execute:
        client = NotebookClient(
            notebook,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(output_path.parent)}},
        )
        client.execute(cwd=output_path.parent)
        nbformat.write(notebook, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    print(build_notebook(args.output, args.execute))


if __name__ == "__main__":
    main()
