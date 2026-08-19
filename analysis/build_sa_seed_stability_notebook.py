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
            """# Устойчивость SaAMPLIFY-моделей: пять seed

Проверяются две уже зафиксированные модели полного эксперимента:

- standard MLP, 5 эпох;
- graph network, k=10, два message-passing слоя, 8 эпох.

Используются одинаковые seed 42–46. Признаки, PCA, evolutionary probe,
standardizer, архитектуры и число эпох не выбираются повторно. Модели
переобучаются на 240 семействах и оцениваются на фиксированных test-60."""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
RESULTS = ROOT / "analysis_outputs" / "sa_seed_stability_full_split"
assert RESULTS.exists()"""
        ),
        nbformat.v4.new_markdown_cell("## 1. Результаты каждого seed"),
        nbformat.v4.new_code_cell(
            """per_seed = pd.read_csv(RESULTS / "per_seed_summary.csv")
spearman = per_seed.pivot(
    index="seed", columns="method_name", values="spearman"
)
spearman["graph_minus_mlp"] = (
    spearman["sa_seed__graph_network"]
    - spearman["sa_seed__standard_mlp"]
)
display(spearman.round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 2. Среднее и разброс между seed"),
        nbformat.v4.new_code_cell(
            """seed_summary = pd.read_csv(RESULTS / "seed_summary.csv")
columns = [
    "method_name", "n_seeds",
    "spearman_seed_mean", "spearman_seed_std",
    "spearman_seed_min", "spearman_seed_max",
    "mae_seed_mean", "rmse_seed_mean",
    "neff_err_seed_mean", "js_seed_mean",
]
display(seed_summary[columns].round(4))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 3. Иерархический bootstrap

В каждом bootstrap-повторе перевыбираются и seed, и семейства. Это учитывает
две наблюдаемые причины вариативности вместо обычного bootstrap только по
семействам."""
        ),
        nbformat.v4.new_code_cell(
            """comparisons = pd.read_csv(
    RESULTS / "hierarchical_comparisons.csv"
)
graph_vs_mlp = comparisons[
    comparisons["first"].eq("sa_seed__graph_network")
    & comparisons["second"].eq("sa_seed__standard_mlp")
]
display(
    graph_vs_mlp[
        ["metric", "mean_delta", "ci_2.5", "ci_97.5",
         "seed_delta_std", "seed_delta_min", "seed_delta_max"]
    ].round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 4. Сравнение с ESM-C"),
        nbformat.v4.new_code_cell(
            """display(
    comparisons[
        comparisons["metric"].eq("spearman")
        & comparisons["second"].eq("ridge_a10_pca_density")
    ][
        ["first", "second", "mean_delta", "ci_2.5", "ci_97.5"]
    ].round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 5. Время обучения и применения"),
        nbformat.v4.new_code_cell(
            """display(
    pd.read_csv(RESULTS / "fit_runtime_summary.csv").round(3)
)
runtime = pd.read_csv(RESULTS / "inference_runtime.csv")
display(
    runtime.groupby("method_name").agg(
        median_seconds_per_family=(
            "median_seconds_per_family", "median"
        ),
        mean_seconds_for_60_families=(
            "seconds_for_60_families", "mean"
        ),
    ).round(6)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Визуализация"),
        nbformat.v4.new_code_cell(
            """display(Image(filename=str(RESULTS / "seed_stability.png")))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## Вывод

- Graph и standard MLP устойчивы к инициализации.
- Различие Spearman между ними не подтверждено.
- Graph устойчиво лучше по Neff.
- Standard MLP устойчиво лучше по MAE, RMSE и JS.
- Обе модели устойчиво превосходят ESM-C.

Multi-seed анализ не разрешает выбирать новый вариант по test. Он уточняет
профиль уже зафиксированных моделей. Следующий строгий шаг — внешняя проверка
на ранее не использовавшихся семействах."""
        ),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output_path)
    if execute:
        client = NotebookClient(
            notebook,
            timeout=600,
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
