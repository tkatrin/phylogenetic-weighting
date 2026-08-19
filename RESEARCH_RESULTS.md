# Карта исследования

## Рекомендуемый короткий маршрут

1. [Внешняя выборка PANTHER](reports/research/PANTHER_EXTERNAL_STUDY_RU.md) — почему исходной выборки было недостаточно и как построена новая.
2. [Переобучение на PANTHER-800](reports/research/PANTHER_RETRAINED_FRESH_HOLDOUT_RU.md) — первая честная fresh-test оценка.
3. [Многомасштабная модель](reports/research/PANTHER_MULTISCALE_CONFIRMATION_RU.md) — заранее зафиксированный критерий качества и независимое подтверждение.
4. [Масштабирование MAFFT](reports/research/PANTHER_ALIGNMENT_SCALING_RU.md) — сложность и область преимущества по скорости.
5. [Финальная проверка правила](reports/research/PANTHER_ALIGNMENT_RULE_CONFIRMATION_RU.md) — следующие 200 семейств и текущий итог.
6. [Строгое end-to-end сравнение](reports/research/MAFFT_END_TO_END_QUALITY_CONFIRMATION_RU.md) — веса из реально построенных MAFFT MSA, Хеникафф и clustering отдельно, качество и полное время.
7. [Interleaved-бенчмарк и оптимизация inference](reports/research/INTERLEAVED_SPEED_OPTIMIZATION_RU.md) — три повтора, exact batching, двухоконный вариант и OOF runtime-router.

## Эволюция задачи и метрик

- [первичный локальный анализ](reports/research/RESULTS_RU.md);
- [честный nested grouped CV](reports/research/NESTED_CV_REPORT_RU.md);
- [сравнение с Henikoff и clustering](reports/research/CLASSICAL_COMPARISON_RU.md);
- [переоценка Tree-Wasserstein и филогенетических метрик](reports/research/PHYLOGENETIC_METRIC_REASSESSMENT_RU.md);
- [метрики именно для уравновешивания данных](reports/research/REBALANCING_METRIC_REASSESSMENT_RU.md).

## Поиск PLM и признаков

- [признаки из embeddings](reports/research/EMBEDDING_FEATURES_REPORT_RU.md);
- [ESM-2 150M](reports/research/ESM2_150M_PARTIAL80_RU.md);
- [AMPLIFY-120M и SaAMPLIFY-120M](reports/research/AMPLIFY_COMPARISON_80_RU.md);
- [расширенный поиск признаков SaAMPLIFY](reports/research/SA_FEATURE_SEARCH_80_RU.md);
- [несколько слоёв и архитектур](reports/research/SA_ADVANCED_MULTILAYER_80_RU.md).

## Архитектурные эксперименты

- [DeepSets](reports/research/DEEPSETS_MODEL_CARD_RU.md);
- [residue-aware модель](reports/research/SA_RESIDUE_AWARE_CV_RU.md);
- [weight-first objective](reports/research/SA_WEIGHT_FIRST_CV_RU.md);
- [adaptive kernel](reports/research/SA_ADAPTIVE_KERNEL_TREE_CV_RU.md);
- [архитектурный пересмотр по механизму GSC94](reports/research/MODEL_ARCHITECTURE_REASSESSMENT_RU.md).

Отрицательные эксперименты сохранены намеренно: они фиксируют проверенные гипотезы и не позволяют повторно выдавать post-hoc выбор за независимое подтверждение.

## Финальные числа

На 200 PANTHER confirmation-семействах три interleaved-повтора дали:

- SaAMPLIFY: 1248,2 с;
- MAFFT + Хеникафф: 913,6 с, включая выравнивание;
- MAFFT + clustering: 935,4 с, включая выравнивание;
- модель лучше обоих методов по трём основным метрикам качества и Z2;
- exact cross-family batching ускоряет Sa до 1055,3 с без изменения предсказаний;
- двухоконный вариант и OOF runtime-router не проходят совместный критерий;
- совместный критерий не пройден, потому что преимущество по времени остаётся у MAFFT.

Точные строки и протоколы находятся в [`reports/data/interleaved_speed_optimization/`](reports/data/interleaved_speed_optimization/).
