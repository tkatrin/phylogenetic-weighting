# Структура актуального исследования

Старый пакетный pipeline на Pandit/ESM2 удалён. Репозиторий теперь отражает фактически выполненное исследование SaAMPLIFY/PANTHER.

## `analysis/`

Исходный код подготовки выборок, вычисления embeddings, моделей, метрик и сравнений.

Основные группы модулей:

- `panther_external_dataset.py`, `run_panther_external_study.py` — получение и проверка PANTHER-семейств;
- `run_panther_sa_embeddings.py`, `amplify_models.py` — SaAMPLIFY-эмбеддинги и residue summaries;
- `sa_residue_models.py`, `weight_first_models.py`, `multiscale_hierarchy_models.py` — проверенные архитектуры;
- `phylogenetic_weight_metrics.py`, `phylo_local.py` — GSC94, Tree-Wasserstein, Z2/Z4 и balancing-метрики;
- `evaluate_panther_fresh_holdout.py`, `refit_panther_multiscale_final.py` — замороженное обучение и независимые оценки;
- `benchmark_panther_alignment_scaling.py` — wall-clock сравнение от сырого FASTA;
- `summarize_*.py` — формирование таблиц и отчётов.

Файлы `build_*_notebook.py` программно создают соответствующие чистые ноутбуки.

## `tests/`

Проверяются:

- корректность GSC94 и филогенетических метрик;
- grouped splits и отсутствие leakage;
- архитектуры и сохранение checkpoints;
- preprocessing и наборы признаков;
- классические методы;
- end-to-end runtime decomposition;
- замороженные правила и критерии подтверждения.

## `notebooks/research/`

Пары файлов без суффикса и с суффиксом `-executed`/`_executed` — соответственно чистый воспроизводимый ноутбук и сохранённый результат запуска. Ноутбуки отражают историю гипотез; актуальные выводы следует брать из PANTHER-отчётов, а не из ранних пилотов на 80 семействах.

## `reports/research/`

Полные русскоязычные отчёты, включая отрицательные результаты. Рекомендуемый порядок чтения приведён в [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md).

## `reports/data/`

В Git включены только небольшие данные, необходимые для аудита финального вывода:

- замороженный протокол выбора метода;
- manifest независимых семейств;
- время каждого семейства;
- macro- и per-family метрики;
- bootstrap-сравнения и итоговый JSON.

Сырые последовательности, официальные деревья, MSA, embeddings и checkpoints не включены.

## Локальные директории

`data/`, `models/`, `results/` и `analysis_outputs/` игнорируются Git. Они создаются при выполнении pipeline и могут занимать десятки гигабайт.
