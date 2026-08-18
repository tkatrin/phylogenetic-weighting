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
            """# Пересмотр модели под GSC94 и Tree-Wasserstein

Здесь признаки намеренно зафиксированы. Сравнение меняет только predictor:
одномасштабная adaptive-kernel модель заменяется fine-to-coarse моделью,
которая приближает рекурсивное распределение ветвей GSC94.

Test-60 не используются. Fold 0 был разведочным, поэтому folds 1–4 также
показаны отдельно как анализ чувствительности, но не называются независимой
внешней валидацией."""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import subprocess

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd()
RESULTS = ROOT / "analysis_outputs/sa_multiscale_hierarchy_knn_tree_cv"
SIGNALS = ROOT / "analysis_outputs/gsc_hierarchy_signal_analysis"
REPORT = ROOT / "MODEL_ARCHITECTURE_REASSESSMENT_RU.md"
ROWS = ROOT / "analysis_outputs/full_split_300/full_300_rows.csv.gz"
EMBEDDINGS = ROOT / "analysis_outputs/sa_multilayer_full300/embeddings/layer_24"
RESIDUE_STORE = ROOT / "analysis_outputs/sa_residue_cache_dev240"
FOLDS = ROOT / "analysis_outputs/sa_weight_first_cv/nested_cv_family_folds.csv"
STAGE_CACHE = ROOT / "analysis_outputs/sa_residue_aware_cv"
ADAPTIVE_RESULTS = ROOT / "analysis_outputs/sa_adaptive_kernel_tree_cv"
MODEL_PREDICTIONS = ROOT / "analysis_outputs/sa_weight_first_cv/ensemble_predictions.csv.gz"
CLUSTERING_PREDICTIONS = ROOT / "analysis_outputs/clustering_tree_wasserstein/selected_clustering_predictions.csv.gz"
PANDIT = Path("data/Pandit17.0.gz")

RUN_EXPENSIVE = False
assert RESULTS.exists() and SIGNALS.exists() and REPORT.exists()"""
        ),
        nbformat.v4.new_markdown_cell("## 1. Полное воспроизведение"),
        nbformat.v4.new_code_cell(
            """if RUN_EXPENSIVE:
    subprocess.run([
        str(ROOT / ".venv-analysis/bin/python"),
        "-m", "analysis.analyze_gsc_hierarchy_signals",
        "--rows", str(ROWS), "--embedding-dir", str(EMBEDDINGS),
        "--pandit", str(PANDIT), "--folds-path", str(FOLDS),
        "--stage-cache-root", str(STAGE_CACHE), "--output", str(SIGNALS),
    ], cwd=ROOT, check=True)
    subprocess.run([
        str(ROOT / ".venv-analysis/bin/python"),
        "-m", "analysis.run_multiscale_hierarchy_tree_cv",
        "--rows", str(ROWS), "--embedding-dir", str(EMBEDDINGS),
        "--residue-store-dir", str(RESIDUE_STORE), "--pandit", str(PANDIT),
        "--folds-path", str(FOLDS), "--stage-cache-root", str(STAGE_CACHE),
        "--frozen-selection-root", str(ADAPTIVE_RESULTS),
        "--model-predictions", str(MODEL_PREDICTIONS),
        "--adaptive-predictions", str(ADAPTIVE_RESULTS / "ensemble_predictions.csv.gz"),
        "--clustering-predictions", str(CLUSTERING_PREDICTIONS),
        "--output", str(RESULTS), "--device", "mps", "--reuse",
    ], cwd=ROOT, check=True)
    subprocess.run([
        str(ROOT / ".venv-analysis/bin/python"),
        "-m", "analysis.summarize_multiscale_hierarchy_tree_cv",
        "--result-dir", str(RESULTS), "--signal-dir", str(SIGNALS),
        "--report", str(REPORT),
    ], cwd=ROOT, check=True)

display(pd.Series(json.loads((RESULTS / "protocol.json").read_text())))"""
        ),
        nbformat.v4.new_markdown_cell("## 2. Разложение истинного GSC94-веса"),
        nbformat.v4.new_code_cell(
            """components = pd.read_csv(SIGNALS / "gsc_component_summary.csv")
display(components.round(4))
display(pd.read_csv(SIGNALS / "gsc_cumulative_component_metrics_summary.csv").round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 3. Сигнал в неизменной PLM-геометрии"),
        nbformat.v4.new_code_cell(
            """signal_summary = pd.read_csv(SIGNALS / "signal_correlation_summary.csv")
display(signal_summary.round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 4. Результат на 240 семействах"),
        nbformat.v4.new_code_cell(
            """summary = pd.read_csv(RESULTS / "tree_metrics_summary.csv")
metrics = ["normalized_tree_wasserstein", "tree_wasserstein_skill", "mae", "quantile_balanced_mae", "log_neff_error"]
display(summary[summary.metric.isin(metrics)].pivot(index="method_name", columns="metric", values="mean").reindex(columns=metrics).round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 5. Чувствительность без pilot fold 0"),
        nbformat.v4.new_code_cell(
            """confirmation = pd.read_csv(RESULTS / "confirmatory_folds_1_4_summary.csv")
display(confirmation[confirmation.metric.isin(metrics)].pivot(index="method_name", columns="metric", values="mean").reindex(columns=metrics).round(4))
comparisons = pd.read_csv(RESULTS / "confirmatory_folds_1_4_comparisons.csv")
display(comparisons[comparisons.metric.eq("normalized_tree_wasserstein")][["second", "mean_delta", "ci_2.5", "ci_97.5"]].round(4))"""
        ),
        nbformat.v4.new_markdown_cell("## 6. Визуализация и полный вывод"),
        nbformat.v4.new_code_cell(
            """display(Image(filename=str(RESULTS / "multiscale_hierarchy_tree_cv.png")))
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
