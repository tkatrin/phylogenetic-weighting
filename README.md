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

Строгое end-to-end сравнение проведено на 200 новых PANTHER v19-семействах, которые не использовались при обучении или выборе архитектуры: 24 648 последовательностей, нулевое пересечение семейств и точных последовательностей с предыдущими данными. Для Хеникаффа и кластеринга время включает построение нового MAFFT-выравнивания из сырого FASTA.

| Pipeline от сырого FASTA | Полное время, с |
|---|---:|
| SaAMPLIFY multiscale | 1167,0 |
| **MAFFT + Хеникафф** | **902,6** |
| **MAFFT + clustering** | **924,1** |

По качеству SaAMPLIFY лучше обоих полных классических pipelines: representation-weighted RMSE `0,9721` против `2,9445` у Хеникаффа и `1,2733` у кластеринга; quantile-balanced MAE `0,4595` против `0,9899` и `0,5861`; log-Neff error `0,1510` против `0,9502` и `0,2395`. Парные bootstrap-интервалы подтверждают улучшение относительно обоих методов.

Совместный критерий «качественнее и быстрее» не пройден: качество подтверждено, скорость — нет. Более ранний MAFFT-замер был примерно в 2,3 раза медленнее нового, поэтому прежнее утверждение о 43,8% выигрыше SaAMPLIFY по скорости не воспроизвелось. До контролируемых повторов скорость нужно считать неопределённой.

Полная интерпретация и ограничения:

- [строгое end-to-end сравнение качества и времени](reports/research/MAFFT_END_TO_END_QUALITY_CONFIRMATION_RU.md);
- [финальная проверка скорости](reports/research/PANTHER_ALIGNMENT_RULE_CONFIRMATION_RU.md);
- [масштабирование MAFFT и вычислительная сложность](reports/research/PANTHER_ALIGNMENT_SCALING_RU.md);
- [независимая проверка multiscale-модели](reports/research/PANTHER_MULTISCALE_CONFIRMATION_RU.md);
- [индекс всех экспериментов](RESEARCH_RESULTS.md).

## Структура

```text
analysis/                  исходный код экспериментов и моделей
tests/                     138 unit/integrity tests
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

Качество классических методов теперь вычислено по весам из тех же новых MAFFT-выравниваний, время которых вошло в pipeline. Ограничение относится к воспроизводимости wall-clock: MAFFT и SaAMPLIFY измерялись в отдельных последовательных запусках, а два повтора MAFFT сильно разошлись по абсолютному времени. Нужен interleaved benchmark с несколькими повторами.
