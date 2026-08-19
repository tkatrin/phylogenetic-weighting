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
            """# Предсказание конкретных GSC94-весов

Здесь Spearman больше не является основной целью. Сравниваются:

1. текущая rank-first graph network;
2. та же graph network с вложенной монотонной калибровкой;
3. residue residual graph, переобученный по weight-first loss.

Основная метрика — macro family MAE. RMSE, Neff error и JS используются как
ограничения. Старые test-60 полностью исключены."""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import subprocess
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
ROWS = ROOT / "analysis_outputs/full_split_300/full_300_rows.csv.gz"
MEAN_EMBEDDINGS = (
    ROOT / "analysis_outputs/sa_multilayer_full300/embeddings/layer_24"
)
RESIDUE_CACHE = ROOT / "analysis_outputs/sa_residue_cache_dev240"
BASELINE = ROOT / "analysis_outputs/sa_residue_aware_cv"
RESULTS = ROOT / "analysis_outputs/sa_weight_first_cv"
PANDIT = Path("data/Pandit17.0.gz")
REPORT = ROOT / "SA_WEIGHT_FIRST_CV_RU.md"

RUN_EXPENSIVE = False
assert ROWS.exists() and MEAN_EMBEDDINGS.exists()
assert RESIDUE_CACHE.exists() and BASELINE.exists()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. Полный grouped CV

Для каждого outer fold монотонная power-калибровка и один из трёх заранее
определённых weight-first loss-профилей выбираются только на inner-validation
с seed 42. Затем выбор замораживается для пяти outer seed.

Ячейка дорогая и по умолчанию повторно не запускается."""
        ),
        nbformat.v4.new_code_cell(
            """if RUN_EXPENSIVE:
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.run_sa_weight_first_cv",
            "--rows", str(ROWS),
            "--embedding-dir", str(MEAN_EMBEDDINGS),
            "--residue-store-dir", str(RESIDUE_CACHE),
            "--pandit", str(PANDIT),
            "--baseline-dir", str(BASELINE),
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
            "-m", "analysis.summarize_sa_weight_first_cv",
            "--result-dir", str(RESULTS),
            "--report", str(REPORT),
        ],
        cwd=ROOT,
        check=True,
    )

protocol = json.loads((RESULTS / "protocol.json").read_text())
display(pd.Series(protocol, name="value").to_frame())"""
        ),
        nbformat.v4.new_markdown_cell("## 2. Основные метрики"),
        nbformat.v4.new_code_cell(
            """summary = pd.read_csv(RESULTS / "ensemble_summary.csv")
columns = [
    "method_name", "mae_mean", "rmse_mean", "js_mean",
    "neff_err_mean", "spearman_mean",
]
display(summary[columns].round(4))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 3. Парные bootstrap-сравнения

Для ошибок отрицательная разница означает улучшение."""
        ),
        nbformat.v4.new_code_cell(
            """comparisons = pd.read_csv(RESULTS / "paired_comparisons.csv")
display(
    comparisons[
        comparisons["metric"].isin(
            ["mae", "rmse", "js", "neff_err", "spearman"]
        )
    ].round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 4. Ошибки по областям target"),
        nbformat.v4.new_code_cell(
            """display(
    pd.read_csv(RESULTS / "absolute_error_summary.csv").round(4)
)
display(
    pd.read_csv(
        RESULTS / "paired_target_region_comparisons.csv"
    ).round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 5. Выбранные inner-конфигурации"),
        nbformat.v4.new_code_cell(
            """display(
    pd.read_csv(RESULTS / "selection_summary.csv").round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Визуализации"),
        nbformat.v4.new_code_cell(
            """display(Image(filename=str(RESULTS / "weight_first_cv.png")))
display(
    Image(
        filename=str(
            RESULTS / "weight_first_target_regions.png"
        )
    )
)"""
        ),
        nbformat.v4.new_markdown_cell("## 7. Итоговый отчёт"),
        nbformat.v4.new_code_cell(
            """display(Markdown(REPORT.read_text()))"""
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
