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
            """# SaAMPLIFY на всей выборке: протокол 180/60/60

Этот ноутбук показывает уже рассчитанные результаты полного эксперимента:

- 180 семейств для обучения;
- 60 семейств только для выбора признаков, архитектуры и числа эпох;
- переобучение выбранных конфигураций на 180 + 60 = 240 семействах;
- однократная итоговая оценка на фиксированных 60 test-семействах.

Во время подбора test-веса были заменены пропусками. Сам test не является
исторически новым: эти 60 семейств уже использовались в исходной курсовой,
поэтому результат следует называть строгим сравнением на фиксированном test,
а не новой внешней репликацией."""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
DATA = ROOT / "analysis_outputs" / "full_split_300"
LAYERS = ROOT / "analysis_outputs" / "sa_multilayer_full_split"
ADVANCED = ROOT / "analysis_outputs" / "sa_advanced_full_split"
SUMMARY = ROOT / "analysis_outputs" / "sa_full_split_summary"

assert DATA.exists() and LAYERS.exists() and ADVANCED.exists() and SUMMARY.exists()"""
        ),
        nbformat.v4.new_markdown_cell("## 1. Проверка разбиения"),
        nbformat.v4.new_code_cell(
            """rows = pd.read_csv(DATA / "full_300_rows.csv.gz")
split_audit = (
    rows.groupby("split")
    .agg(families=("FAM", "nunique"), sequences=("FAM", "size"))
)
display(split_audit)
print("Максимальное число split для одного семейства:",
      rows.groupby("FAM")["split"].nunique().max())
print("Всего семейств:", rows["FAM"].nunique())
print("Всего последовательностей:", len(rows))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 2. Что было выбрано на validation

В таблицах ниже нет test-метрик. Сначала сравнивались восемь вариантов слоёв,
затем библиотечные ансамбли, функции ranking-loss, independent/contextual
архитектуры и параметры локального kNN-графа."""
        ),
        nbformat.v4.new_code_cell(
            """layer_search = pd.read_csv(LAYERS / "validation_layer_search.csv")
display(
    layer_search[
        ["layer_candidate", "selected_epochs", "inner_validation_spearman"]
    ].sort_values("inner_validation_spearman", ascending=False)
)
with open(LAYERS / "selection_frozen_before_test.json") as stream:
    layer_selection = json.load(stream)
print("Выбранный слой:", layer_selection["selected"]["layer_candidate"])"""
        ),
        nbformat.v4.new_code_cell(
            """library = pd.read_csv(ADVANCED / "validation_library_selected.csv")
ranking = pd.read_csv(ADVANCED / "validation_ranking_selected.csv")
graph = pd.read_csv(ADVANCED / "validation_graph_selected.csv")
display(library)
display(ranking)
display(graph)"""
        ),
        nbformat.v4.new_markdown_cell("## 3. Итоговые test-метрики"),
        nbformat.v4.new_code_cell(
            """quality = pd.read_csv(SUMMARY / "quality_summary.csv")
columns = [
    "method_name", "n_families", "spearman_mean", "kendall_mean",
    "mae_mean", "rmse_mean", "ndcg_k_mean", "topk_mean",
    "neff_err_mean", "js_mean",
]
display(quality[columns].round(4))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 4. Парные интервалы

Разность считается внутри каждого из тех же 60 семейств, затем строится
bootstrap-интервал для среднего различия. Интервал, не пересекающий ноль,
считается свидетельством устойчивого различия на этом фиксированном test."""
        ),
        nbformat.v4.new_code_cell(
            """comparisons = pd.read_csv(SUMMARY / "paired_comparisons.csv")
display(
    comparisons[comparisons["metric"].eq("spearman")][
        ["first", "second", "n_families", "mean_delta",
         "ci_2.5", "ci_97.5", "win_rate"]
    ].round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 5. Время"),
        nbformat.v4.new_code_cell(
            """with open(SUMMARY / "runtime_summary.json") as stream:
    embedding_runtime = json.load(stream)
display(pd.DataFrame([embedding_runtime]))
display(pd.read_csv(SUMMARY / "inference_runtime.csv").round(6))"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Общая визуализация"),
        nbformat.v4.new_code_cell(
            """display(Image(filename=str(SUMMARY / "full_split_study.png")))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## Как интерпретировать

Основным считается macro Spearman по семействам. MAE/RMSE/JS показывают
калибровку абсолютных весов, Neff error — качество эффективного размера
семейства. Победа только по одной вторичной метрике не означает общей победы
модели.

Этот эксперимент заменяет предварительную оценку на 80 семействах как
основной результат разработки. Для окончательной публикационной проверки
всё равно нужен новый набор семейств, который не участвовал ни в курсовой,
ни в текущем цикле разработки."""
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
