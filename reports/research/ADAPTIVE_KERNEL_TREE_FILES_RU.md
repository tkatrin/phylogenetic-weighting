# Где находятся файлы adaptive-kernel эксперимента

Все пути ниже заданы относительно корня проекта.

## Основные материалы

- `SA_ADAPTIVE_KERNEL_TREE_CV_RU.md` — итоговый русскоязычный отчёт.
- `adaptive_kernel_tree_cv.ipynb` — чистый ноутбук для просмотра и повторного запуска.
- `adaptive_kernel_tree_cv_executed.ipynb` — уже выполненный ноутбук с таблицами и графиком.
- `analysis_outputs/sa_adaptive_kernel_tree_cv/adaptive_kernel_tree_cv.png` — итоговый рисунок.
- `analysis_outputs/sa_adaptive_kernel_tree_cv/ensemble_predictions.csv.gz` — out-of-fold предсказания ансамбля для 240 development-семейств.
- `analysis_outputs/sa_adaptive_kernel_tree_cv/tree_metrics_summary.csv` — средние метрики и bootstrap-интервалы.
- `analysis_outputs/sa_adaptive_kernel_tree_cv/paired_comparisons.csv` — парные bootstrap-сравнения.
- `analysis_outputs/sa_adaptive_kernel_tree_cv/protocol.json` — зафиксированный протокол.
- `analysis_outputs/sa_adaptive_kernel_tree_cv/interpretation.json` — машиночитаемый итог.

## Код

- `analysis/tree_wasserstein_models.py` — архитектура, differentiable Tree-Wasserstein loss и обучение.
- `analysis/run_adaptive_kernel_tree_cv.py` — полный nested 5-fold / 5-seed эксперимент.
- `analysis/summarize_adaptive_kernel_tree_cv.py` — таблицы, график и отчёт.
- `analysis/build_adaptive_kernel_tree_notebook.py` — сборка ноутбука.
- `tests/test_tree_wasserstein_models.py` — тесты метрики и модели.

## Повторный запуск

Полная команда уже записана в ноутбуке. По умолчанию `RUN_EXPENSIVE=False`,
поэтому выполненный ноутбук безопасно показывает сохранённые результаты. Для
переобучения нужно переключить флаг в `True`. Полный запуск требует локальные
SaAMPLIFY-эмбеддинги, residue cache, PANDIT и сохранённые baseline-предсказания.

Папки `analysis_outputs/sa_adaptive_kernel_tree_cv/fold_*/seed_*` содержат 25
checkpoint-файлов и промежуточные предсказания. Они оставлены в проекте, но не
включены в компактный архив, потому что занимают большую часть его объёма.
