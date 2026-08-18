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
    notebook["metadata"]["language_info"] = {"name": "python", "version": "3"}
    notebook["cells"] = [
        nbformat.v4.new_markdown_cell(
            """# Adaptive kernel model для Tree-Wasserstein

Эксперимент проверяет дифференцируемый аналог кластерных весов на 240
development-семействах. Модель использует frozen SaAMPLIFY-120M embeddings,
обучается напрямую по Tree-Wasserstein и при инференсе не требует ни дерева,
ни MSA. Конфигурация выбирается во внутренней validation; test-60 не используются."""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import subprocess

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
RESULTS = ROOT / "analysis_outputs/sa_adaptive_kernel_tree_cv"
REPORT = ROOT / "SA_ADAPTIVE_KERNEL_TREE_CV_RU.md"
ROWS = ROOT / "analysis_outputs/full_split_300/full_300_rows.csv.gz"
EMBEDDINGS = ROOT / "analysis_outputs/sa_multilayer_full300/embeddings/layer_24"
RESIDUE_STORE = ROOT / "analysis_outputs/sa_residue_cache_dev240"
FOLDS = ROOT / "analysis_outputs/sa_weight_first_cv/nested_cv_family_folds.csv"
STAGE_CACHE = ROOT / "analysis_outputs/sa_residue_aware_cv"
MODEL_PREDICTIONS = ROOT / "analysis_outputs/sa_weight_first_cv/ensemble_predictions.csv.gz"
CLUSTERING_PREDICTIONS = ROOT / "analysis_outputs/clustering_tree_wasserstein/selected_clustering_predictions.csv.gz"
PANDIT = Path("data/Pandit17.0.gz")

RUN_EXPENSIVE = False
assert RESULTS.exists() and REPORT.exists()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 1. Воспроизведение полного обучения

По умолчанию длительное обучение выключено, и ноутбук читает уже сохранённые
результаты. Для повторного запуска переключите `RUN_EXPENSIVE=True`."""
        ),
        nbformat.v4.new_code_cell(
            """if RUN_EXPENSIVE:
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.run_adaptive_kernel_tree_cv",
            "--rows", str(ROWS),
            "--embedding-dir", str(EMBEDDINGS),
            "--residue-store-dir", str(RESIDUE_STORE),
            "--pandit", str(PANDIT),
            "--folds-path", str(FOLDS),
            "--stage-cache-root", str(STAGE_CACHE),
            "--model-predictions", str(MODEL_PREDICTIONS),
            "--clustering-predictions", str(CLUSTERING_PREDICTIONS),
            "--output", str(RESULTS),
            "--device", "mps", "--max-epochs", "20", "--patience", "4", "--reuse",
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            str(ROOT / ".venv-analysis/bin/python"),
            "-m", "analysis.summarize_adaptive_kernel_tree_cv",
            "--result-dir", str(RESULTS),
            "--report", str(REPORT),
        ],
        cwd=ROOT,
        check=True,
    )

protocol = json.loads((RESULTS / "protocol.json").read_text())
display(pd.Series(protocol, name="value").to_frame())"""
        ),
        nbformat.v4.new_markdown_cell("## 2. Внутренний выбор функции потерь"),
        nbformat.v4.new_code_cell(
            """selections = []
for path in sorted(RESULTS.glob("fold_*/selection.json")):
    selections.append(json.loads(path.read_text()))
display(pd.DataFrame([
    {
        "fold": item["outer_fold"],
        "objective": item["selected_objective"],
        "epochs": item["selected_epochs"],
        "inner_score": item["selection_score"],
        **item["validation_metrics"],
    }
    for item in selections
]).round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 3. Итоговые метрики"),
        nbformat.v4.new_code_cell(
            """summary = pd.read_csv(RESULTS / "tree_metrics_summary.csv")
metrics = [
    "normalized_tree_wasserstein",
    "tree_wasserstein_skill",
    "mae",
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

Для ошибок отрицательное `mean_delta` означает преимущество новой модели."""
        ),
        nbformat.v4.new_code_cell(
            """comparisons = pd.read_csv(RESULTS / "paired_comparisons.csv")
display(
    comparisons[
        comparisons["first"].eq("sa_adaptive_kernel_tree__seed_ensemble")
        & comparisons["metric"].isin([
            "normalized_tree_wasserstein",
            "mae",
            "quantile_balanced_mae",
            "log_neff_error",
        ])
    ][["second", "metric", "mean_delta", "ci_2.5", "ci_97.5", "win_rate"]]
    .round(4)
)"""
        ),
        nbformat.v4.new_markdown_cell("## 5. Параметры адаптивного ядра"),
        nbformat.v4.new_code_cell(
            """parameters = pd.read_csv(RESULTS / "learned_parameter_summary.csv", index_col=0)
display(parameters.round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Визуализация"),
        nbformat.v4.new_code_cell(
            """display(Image(filename=str(RESULTS / "adaptive_kernel_tree_cv.png")))"""
        ),
        nbformat.v4.new_markdown_cell("## 7. Итоговый отчёт"),
        nbformat.v4.new_code_cell(
            """interpretation = json.loads((RESULTS / "interpretation.json").read_text())
display(pd.Series({key: value for key, value in interpretation.items() if key != "protocol"}))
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
