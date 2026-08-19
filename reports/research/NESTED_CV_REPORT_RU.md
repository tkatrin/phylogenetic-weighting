# Nested grouped cross-validation

## Итог

Преимущество признаков `full embedding + multimetric geometry` сохранилось
при строгом fold-local переобучении всего pipeline.

| Метод | Семейств | Spearman | MAE | Neff error | JS |
|---|---:|---:|---:|---:|---:|
| Full embedding + geometry | 180 | **0.6683** | **0.3183** | **0.1241** | **0.0367** |
| PCA64 + density16 | 180 | 0.6406 | 0.3243 | 0.1286 | 0.0380 |

Парная разница Spearman:

- mean delta: **+0.0277**;
- bootstrap 95% CI: **[+0.0221; +0.0338]**;
- median delta: **+0.0237**;
- full-geometry лучше на **83.9%** семейств.

## Протокол

Использованы только 180 исходных train-семейств.

- прежние 60 validation исключены;
- test не загружался;
- 5 outer folds по семействам, по 36 outer-test семейств;
- разбиение стратифицировано по размеру семейства;
- внутри каждого outer-train: 115 inner-train и 29 inner-validation семейств;
- inner-validation выбирает только число эпох;
- после выбора эпох модель обучается заново на всех 144 outer-train
  семействах;
- каждое семейство получает outer-test предсказание ровно один раз.

В каждом outer fold заново обучены:

- embedding scaler;
- PCA baseline;
- Elastic-Net probe филогенетических расстояний;
- 96 saliency coordinates;
- feature standardizer;
- MLP.

Cosine- и Euclidean-геометрия не обучаются и зависят только от эмбеддингов
последовательностей текущего семейства. Saliency-weighted L1-геометрия
пересчитывается по train-only probe каждого fold.

## Результаты по folds

| Outer fold | Full geometry | PCA + density | Delta |
|---:|---:|---:|---:|
| 0 | 0.6237 | 0.6030 | +0.0207 |
| 1 | 0.6898 | 0.6540 | +0.0358 |
| 2 | 0.7013 | 0.6733 | +0.0279 |
| 3 | 0.6453 | 0.6196 | +0.0256 |
| 4 | 0.6814 | 0.6530 | +0.0284 |

Full-geometry выиграла во всех пяти folds.

## Другие метрики

Все значения ниже — `full geometry minus PCA-density`.

| Метрика | Mean delta | 95% CI | Интерпретация |
|---|---:|---:|---|
| Spearman | +0.0277 | [+0.0221; +0.0338] | лучше |
| Kendall | +0.0240 | [+0.0198; +0.0287] | лучше |
| MAE | −0.0059 | [−0.0096; −0.0022] | меньше, лучше |
| RMSE | −0.0062 | [−0.0116; −0.0007] | меньше, лучше |
| NDCG@10 | +0.0120 | [+0.0017; +0.0217] | лучше |
| Top-k overlap | +0.0206 | [+0.0044; +0.0361] | лучше |
| Neff error | −0.0045 | [−0.0143; +0.0050] | различие неубедительно |
| JS divergence | −0.0013 | [−0.0021; −0.0006] | меньше, лучше |

Улучшение ранжирования не куплено ухудшением абсолютной ошибки или
калибровки. По Neff методы статистически не различаются.

## Early stopping

Число эпох выбиралось независимо внутри каждого outer fold.

| Fold | Full geometry | PCA + density |
|---:|---:|---:|
| 0 | 5 | 9 |
| 1 | 4 | 8 |
| 2 | 8 | 11 |
| 3 | 12 | 15 |
| 4 | 5 | 8 |

Full-geometry стабильно достигает оптимума раньше baseline, хотя обучение
обоих методов и так быстрое.

## Файлы

- `nested_grouped_cv_study.ipynb` — чистый ноутбук;
- `nested_grouped_cv_study-executed.ipynb` — выполненный ноутбук;
- `analysis/nested_grouped_cv.py` — реализация;
- `analysis_outputs/nested_cv/nested_cv_outer_per_family.csv` — outer-test
  метрики каждого семейства;
- `analysis_outputs/nested_cv/nested_cv_outer_predictions.csv.gz` —
  предсказания;
- `analysis_outputs/nested_cv/nested_cv_family_folds.csv` — точные разбиения;
- `analysis_outputs/nested_cv/nested_cv_interpretation.json` — парные
  сравнения;
- `analysis_outputs/nested_cv/nested_grouped_cv.png` — итоговый график;
- `analysis_outputs/nested_cv/fold_*/` — fold-specific probes, geometry caches
  и checkpoints.

## Ограничение

Это строгий post-development robustness audit, но не внешняя репликация:
семейство признаков было сформулировано до CV по результатам предыдущих
экспериментов. Поэтому результат сильно повышает уверенность в эффекте, но
окончательная оценка качества требует новой коллекции семейств, которая ещё
не участвовала ни в выборе признаков, ни в обсуждении результатов.
