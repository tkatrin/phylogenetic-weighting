# Phylogenetic weighting without alignment

Исследовательский проект о предсказании весов белковых последовательностей без предварительного множественного выравнивания и построения дерева.

Актуальный pipeline:

```text
raw protein sequences
        ↓
SaAMPLIFY-120M residue embeddings
        ↓
multiscale family-density model
        ↓
per-sequence balancing weights
```

Цель весов — уменьшить влияние избыточно представленных близких последовательностей и повысить вклад редких представителей семейства. Референсной целью служат GSC94-веса, рассчитанные по филогенетическому дереву.

## Главный результат

Финальная проверка скорости проведена на 200 новых PANTHER v19-семействах, которые не использовались при обучении или выборе архитектуры: 24 648 последовательностей, нулевое пересечение семейств и точных последовательностей с предыдущими данными.

| Pipeline от сырого FASTA | Полное время, с |
|---|---:|
| **SaAMPLIFY multiscale** | **1167,0** |
| Frozen hybrid SaAMPLIFY / MAFFT + Henikoff | 1392,6 |
| MAFFT + Henikoff | 2076,8 |
| MAFFT + clustering | 2101,2 |

SaAMPLIFY оказалась на 43,8% быстрее MAFFT + Henikoff и выиграла в 135 из 200 семейств. Преимущество сосредоточено в семействах, для которых `mafft --auto` использует итеративное уточнение. В быстром режиме FFT-NS-2 MAFFT остаётся быстрее.

На предыдущем независимом confirmation-200 многомасштабная модель также прошла заранее зафиксированный критерий качества: она улучшила representation-weighted RMSE, quantile-balanced MAE и ошибку Neff относительно Henikoff, сохранив Phylogenetic Z2 в пределах 5% допуска.

Полная интерпретация и ограничения:

- [финальная проверка скорости](reports/research/PANTHER_ALIGNMENT_RULE_CONFIRMATION_RU.md);
- [масштабирование MAFFT и вычислительная сложность](reports/research/PANTHER_ALIGNMENT_SCALING_RU.md);
- [независимая проверка multiscale-модели](reports/research/PANTHER_MULTISCALE_CONFIRMATION_RU.md);
- [индекс всех экспериментов](RESEARCH_RESULTS.md).

## Структура

```text
analysis/                  исходный код экспериментов и моделей
tests/                     134 unit/integrity tests
notebooks/research/        чистые и выполненные исследовательские ноутбуки
reports/research/          отчёты по всем этапам исследования
reports/data/              компактные итоговые таблицы и протоколы
reports/figures/           итоговые рисунки
data/                      локальные исходные данные, не хранятся в Git
models/                    checkpoints, не хранятся в Git
results/                   тяжёлые вычислительные артефакты, не хранятся в Git
```

Подробности: [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).

## Установка

Основная среда анализа:

```bash
python3.12 -m venv .venv-analysis
source .venv-analysis/bin/activate
pip install -r requirements-analysis.txt
```

Для SaAMPLIFY:

```bash
pip install -r requirements-amplify-120m.txt
```

ESM-2 150M использует отдельную среду из-за конфликта Python-пакетов `esm` и `fair-esm`:

```bash
python3.12 -m venv .venv-esm2
source .venv-esm2/bin/activate
pip install -r requirements-esm2-150m.txt
```

## Проверка

Быстрый воспроизводимый набор проверок не требует скачивания моделей или датасетов:

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

Основные исполняемые этапы доступны как Python-модули. Параметры каждого этапа можно посмотреть через `--help`, например:

```bash
python -m analysis.run_panther_external_study --help
python -m analysis.run_panther_sa_embeddings --help
python -m analysis.refit_panther_multiscale_final --help
python -m analysis.evaluate_panther_fresh_holdout --help
python -m analysis.benchmark_panther_alignment_scaling --help
```

Полный end-to-end запуск требует PANTHER-данных, локального checkpoint SaAMPLIFY и значительного времени. Точные выборки, seeds, версии моделей и критерии раскрытия holdout сохранены в отчётах и JSON-протоколах в `reports/data/`.

## Научная дисциплина

- train, validation и test разделяются по семействам;
- test-семейства не используются для настройки архитектуры и порогов;
- предсказания новых holdout сохраняются до доступа к GSC94-целям;
- результаты пяти seed усредняются без подбора весов на test;
- отрицательные результаты и post-hoc гипотезы отмечаются явно;
- датасеты, embeddings и checkpoints не коммитятся в репозиторий.

## Ограничение финального сравнения

Финальная таблица времени является честным сравнением от сырого FASTA и включает построение MSA для классических методов. Вторичная таблица качества на тех же 200 семействах использует классические веса по предоставленным PANTHER MSA. Для единого строгого утверждения «быстрее и качественнее» ещё требуется оценить веса, полученные именно из вновь построенных MAFFT-выравниваний.
