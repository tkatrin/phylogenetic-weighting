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
            """# Residue-aware SaAMPLIFY: честный grouped-CV

Сравниваются три заранее зафиксированных варианта:

1. текущая graph network;
2. residue-aware MLP;
3. residue-aware MLP с небольшой residual graph-поправкой.

Разработка проводится только на прежних train-180 и validation-60. Текущие
test-60 исключены. Для каждой архитектуры используются пять одинаковых seed,
а финальное предсказание является простым средним без подбора весов."""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import ast
import json
import subprocess
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
ROWS = ROOT / "analysis_outputs/full_split_300/full_300_rows.csv.gz"
FASTAS = ROOT / "analysis_outputs/full_split_300/raw_fastas"
MEAN_EMBEDDINGS = (
    ROOT / "analysis_outputs/sa_multilayer_full300/embeddings/layer_24"
)
RESIDUE_CACHE = ROOT / "analysis_outputs/sa_residue_cache_dev240"
RESULTS = ROOT / "analysis_outputs/sa_residue_aware_cv"
PANDIT = Path("data/Pandit17.0.gz")

RUN_EXPENSIVE = False
assert ROWS.exists() and FASTAS.exists() and MEAN_EMBEDDINGS.exists()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. Извлечение residue-level представлений

Каждый residue-вектор последнего слоя SaAMPLIFY проецируется фиксированной
Gaussian-проекцией 640→128. Проекция не обучается на данных и потому не
создаёт утечки. Сохраняются все projected residue-векторы, а также mean,
standard deviation и средние N/middle/C-сегментов.

Эта ячейка дорогая и по умолчанию не запускается повторно."""
        ),
        nbformat.v4.new_code_cell(
            """if RUN_EXPENSIVE:
    subprocess.run(
        [
            str(ROOT / ".venv-endtoend/bin/python"),
            "-m", "analysis.run_sa_residue_embeddings",
            "--rows", str(ROWS),
            "--raw-fasta-dir", str(FASTAS),
            "--output", str(RESIDUE_CACHE),
            "--cache-dir", str(ROOT / ".hf-cache-amplify"),
            "--device", "mps",
            "--dtype", "bfloat16",
            "--reuse",
        ],
        cwd=ROOT,
        check=True,
    )

cache_summary = json.loads(
    (RESIDUE_CACHE / "residue_embedding_runtime_summary.json").read_text()
)
display(pd.Series(cache_summary, name="value").to_frame())"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 2. Grouped 5-fold CV × 5 seed

В каждом outer fold заново обучаются evolutionary-distance probe, PCA,
standardizer и модели. Inner-validation один раз выбирает число эпох,
которое затем фиксируется для всех пяти seed. Outer-family не участвует в
обучении преобразований или модели."""
        ),
        nbformat.v4.new_code_cell(
            """if RUN_EXPENSIVE:
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.run_sa_residue_cv",
            "--rows", str(ROWS),
            "--embedding-dir", str(MEAN_EMBEDDINGS),
            "--residue-store-dir", str(RESIDUE_CACHE),
            "--pandit", str(PANDIT),
            "--output", str(RESULTS),
            "--device", "mps",
            "--folds", "0", "1", "2", "3", "4",
            "--seeds", "42", "43", "44", "45", "46",
            "--reuse",
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.summarize_sa_residue_cv",
            "--result-dir", str(RESULTS),
            "--report", str(ROOT / "SA_RESIDUE_AWARE_CV_RU.md"),
        ],
        cwd=ROOT,
        check=True,
    )

protocol = json.loads((RESULTS / "protocol.json").read_text())
display(pd.Series(protocol, name="value").to_frame())"""
        ),
        nbformat.v4.new_markdown_cell("## 3. Основные метрики ансамблей"),
        nbformat.v4.new_code_cell(
            """summary = pd.read_csv(RESULTS / "ensemble_summary.csv")
display(summary.round(4))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 4. Парные различия

Bootstrap перевыбирает outer-family. Для MAE, RMSE, Neff error и JS
отрицательная разница означает улучшение."""
        ),
        nbformat.v4.new_code_cell(
            """comparisons = pd.read_csv(
    RESULTS / "paired_comparisons_full.csv"
)
display(
    comparisons[
        comparisons["metric"].isin(
            ["spearman", "mae", "rmse", "neff_err", "js"]
        )
    ].round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 5. Устойчивость между seed"),
        nbformat.v4.new_code_cell(
            """display(
    pd.read_csv(RESULTS / "seed_stability_summary.csv").round(4)
)
selection = pd.read_csv(RESULTS / "inner_selection.csv")
epoch_rows = []
for row in selection.itertuples(index=False):
    for method, epochs in ast.literal_eval(row.selected_epochs).items():
        epoch_rows.append(
            {
                "outer_fold": row.outer_fold,
                "seed": row.seed,
                "method_name": method,
                "epochs": epochs,
            }
        )
display(pd.DataFrame(epoch_rows))"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Визуализация"),
        nbformat.v4.new_code_cell(
            """display(
    Image(filename=str(RESULTS / "residue_aware_cv.png"))
)"""
        ),
        nbformat.v4.new_markdown_cell("## 7. Итоговый отчёт"),
        nbformat.v4.new_code_cell(
            """display(
    Markdown(
        (ROOT / "SA_RESIDUE_AWARE_CV_RU.md").read_text()
    )
)"""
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
