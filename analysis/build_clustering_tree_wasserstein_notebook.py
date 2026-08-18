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
            """# Сильный кластерный baseline по Tree-Wasserstein

На тех же 240 outer-held-out development-семействах сравниваются frozen
предсказания learned-моделей и максимально благоприятный кластерный baseline.

Кластеринг получает PANDIT reference MSA. Конфигурация выбирается только на
inner-validation: способ считать идентичность, схема весов, порог и степень
сглаживания. Test-60 не используются."""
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
FOLDS = ROOT / "analysis_outputs/sa_weight_first_cv/nested_cv_family_folds.csv"
PANDIT = Path("data/Pandit17.0.gz")
RESULTS = ROOT / "analysis_outputs/clustering_tree_wasserstein"
ROOTING = ROOT / "analysis_outputs/phylogenetic_metric_reassessment/reference_rooting_variability_summary.csv"
REPORT = ROOT / "CLUSTERING_TREE_WASSERSTEIN_RU.md"

RUN_EXPENSIVE = False
assert PREDICTIONS.exists() and ROWS.exists() and FOLDS.exists()
assert RESULTS.exists() and ROOTING.exists() and REPORT.exists()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. Протокол

Полный поиск повторно выключен: выполненная версия показывает сохранённые
результаты. При необходимости флаг можно переключить вручную."""
        ),
        nbformat.v4.new_code_cell(
            """if RUN_EXPENSIVE:
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.run_clustering_tree_wasserstein_comparison",
            "--predictions", str(PREDICTIONS),
            "--rows", str(ROWS),
            "--folds", str(FOLDS),
            "--pandit", str(PANDIT),
            "--output", str(RESULTS),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.summarize_clustering_tree_wasserstein",
            "--result-dir", str(RESULTS),
            "--report", str(REPORT),
            "--rooting-summary", str(ROOTING),
        ],
        cwd=ROOT,
        check=True,
    )

protocol = json.loads((RESULTS / "protocol.json").read_text())
display(pd.Series(protocol, name="value").to_frame())"""
        ),
        nbformat.v4.new_markdown_cell("## 2. Выбранная конфигурация в каждом fold"),
        nbformat.v4.new_code_cell(
            """selected = pd.read_csv(RESULTS / "best_config_by_fold.csv")
display(selected.round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 3. Итоговые метрики"),
        nbformat.v4.new_code_cell(
            """summary = pd.read_csv(RESULTS / "metrics_summary.csv")
metrics = [
    "normalized_tree_wasserstein",
    "tree_wasserstein_skill",
    "mae",
    "mae_skill",
    "quantile_balanced_mae",
    "log_neff_error",
]
display(
    summary[summary["metric"].isin(metrics)]
    .pivot(index="method_name", columns="metric", values="mean")
    .reindex(columns=metrics)
    .round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 4. Парные bootstrap-сравнения

Здесь показано `best clustering − model`. Для ошибок отрицательная разница
означает преимущество кластеринга."""
        ),
        nbformat.v4.new_code_cell(
            """comparisons = pd.read_csv(RESULTS / "paired_comparisons.csv")
key_metrics = [
    "normalized_tree_wasserstein",
    "mae",
    "quantile_balanced_mae",
    "log_neff_error",
]
display(
    comparisons[
        comparisons["first"].eq("clustering_best_nested_tree_wasserstein")
        & comparisons["metric"].isin(key_metrics)
    ][["first", "second", "metric", "mean_delta", "ci_2.5", "ci_97.5", "win_rate"]]
    .round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 5. Ошибки по областям целевых весов"),
        nbformat.v4.new_code_cell(
            """regions = [
    "mae_zero",
    "mae_low_positive",
    "mae_middle_positive",
    "mae_high_positive",
]
display(
    summary[summary["metric"].isin(regions)]
    .pivot(index="method_name", columns="metric", values="mean")
    .reindex(columns=regions)
    .round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Визуализация"),
        nbformat.v4.new_code_cell(
            """display(
    Image(filename=str(RESULTS / "clustering_tree_wasserstein_comparison.png"))
)"""
        ),
        nbformat.v4.new_markdown_cell("## 7. Итоговая интерпретация"),
        nbformat.v4.new_code_cell(
            """interpretation = json.loads((RESULTS / "interpretation.json").read_text())
display(pd.Series(interpretation))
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
