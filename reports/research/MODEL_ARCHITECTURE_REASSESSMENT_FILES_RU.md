# Файлы пересмотра архитектуры

## Основные материалы

- `MODEL_ARCHITECTURE_REASSESSMENT_RU.md` — анализ статей, сигналов, архитектуры и результата.
- `model_architecture_reassessment.ipynb` — чистый ноутбук.
- `model_architecture_reassessment_executed.ipynb` — выполненный ноутбук.
- `analysis_outputs/sa_multiscale_hierarchy_knn_tree_cv/multiscale_hierarchy_tree_cv.png` — итоговый рисунок.
- `analysis_outputs/sa_multiscale_hierarchy_knn_tree_cv/ensemble_predictions.csv.gz` — 5-seed out-of-fold предсказания на development-240.
- `analysis_outputs/sa_multiscale_hierarchy_knn_tree_cv/tree_metrics_summary.csv` — основные метрики и bootstrap-интервалы.
- `analysis_outputs/sa_multiscale_hierarchy_knn_tree_cv/paired_comparisons.csv` — парные сравнения.
- `analysis_outputs/sa_multiscale_hierarchy_knn_tree_cv/confirmatory_folds_1_4_summary.csv` — анализ чувствительности без pilot fold 0.
- `analysis_outputs/gsc_hierarchy_signal_analysis/` — разложение GSC94 и диагностика сигналов.

## Код

- `analysis/multiscale_hierarchy_models.py` — новая архитектура.
- `analysis/analyze_gsc_hierarchy_signals.py` — разложение GSC94 и анализ неизменной PLM-геометрии.
- `analysis/run_multiscale_hierarchy_tree_cv.py` — контролируемый 5-fold / 5-seed эксперимент.
- `analysis/summarize_multiscale_hierarchy_tree_cv.py` — статистика, график и отчёт.
- `analysis/build_model_architecture_reassessment_notebook.py` — сборка ноутбука.
- `tests/test_multiscale_hierarchy_models.py` — тесты архитектуры и точности разложения.

## Отрицательные пилоты

- `analysis_outputs/sa_multiscale_hierarchy_tree_cv/` — буквальная мягкая рекурсия без learned component budget.
- `analysis_outputs/sa_multiscale_hierarchy_mixture_tree_cv/` — mixture-модель на квантильных масштабах.

Это только пилотные fold-0/seed-42 результаты. Они сохранены для честной истории
эксперимента, но не входят в итоговую таблицу и не должны использоваться как
самостоятельная оценка качества.

## Воспроизведение

Полные команды записаны в чистом ноутбуке. `RUN_EXPENSIVE=False` показывает
сохранённые результаты; переключение в `True` повторяет анализ и обучение.
Test-60 во всём эксперименте исключены.
