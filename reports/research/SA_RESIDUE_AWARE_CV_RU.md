# Residue-aware SaAMPLIFY: grouped CV на 240 семействах

## Короткий вывод

Лучший five-seed ensemble: **Current graph**, macro Spearman **0,5951**.
Статистически подтверждённый прирост относительно текущего graph baseline: **нет**.

Residue-aware MLP − baseline: Δ Spearman **-0,0075**, 95% CI [-0,0108; -0,0040].
Residual graph − baseline: Δ Spearman **-0,0047**, 95% CI [-0,0081; -0,0011].

## Протокол без утечки

- В разработке использованы только прежние train-180 и validation-60.
- Текущие test-60 не загружались моделью и не участвовали в выборе.
- Пять grouped outer folds; каждое семейство оценено ровно один раз.
- Внутри fold заново обучались probe, PCA, standardizer и все модели.
- Для каждого fold использованы seed 42–46.
- Число эпох выбиралось один раз на inner-validation с seed 42 и фиксировалось для остальных seed.
- Ансамбль — простое среднее пяти нормированных предсказаний.
- Архитектуры и веса ансамбля по outer-CV не выбирались.

## Итоговые результаты

| Метод | Spearman | Kendall | MAE ↓ | RMSE ↓ | NDCG | Top-k | Neff error ↓ | JS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current graph | 0,5951 | 0,4305 | 0,3425 | 0,4633 | 0,7014 | 0,3233 | 0,1135 | 0,0404 |
| Residue-aware MLP | 0,5876 | 0,4240 | 0,3327 | 0,4519 | 0,6937 | 0,3171 | 0,1307 | 0,0388 |
| Residue residual graph | 0,5905 | 0,4264 | 0,3308 | 0,4497 | 0,6969 | 0,3175 | 0,1294 | 0,0385 |

## Парные сравнения

| Сравнение | Метрика | Δ | 95% CI | Доля побед семейств |
|---|---|---:|---:|---:|
| Residue-aware MLP − Current graph | spearman | -0,0075 | [-0,0108; -0,0040] | 0,325 |
| Residue-aware MLP − Current graph | mae | -0,0098 | [-0,0130; -0,0069] | 0,325 |
| Residue-aware MLP − Current graph | rmse | -0,0114 | [-0,0154; -0,0077] | 0,350 |
| Residue-aware MLP − Current graph | neff_err | 0,0172 | [-0,0041; 0,0312] | 0,708 |
| Residue-aware MLP − Current graph | js | -0,0016 | [-0,0023; -0,0010] | 0,300 |
| Residue residual graph − Current graph | spearman | -0,0047 | [-0,0081; -0,0011] | 0,408 |
| Residue residual graph − Current graph | mae | -0,0118 | [-0,0152; -0,0085] | 0,304 |
| Residue residual graph − Current graph | rmse | -0,0136 | [-0,0181; -0,0094] | 0,333 |
| Residue residual graph − Current graph | neff_err | 0,0159 | [-0,0055; 0,0307] | 0,725 |
| Residue residual graph − Current graph | js | -0,0019 | [-0,0026; -0,0013] | 0,279 |
| Residue residual graph − Residue-aware MLP | spearman | 0,0029 | [0,0010; 0,0047] | 0,596 |
| Residue residual graph − Residue-aware MLP | mae | -0,0019 | [-0,0030; -0,0008] | 0,375 |
| Residue residual graph − Residue-aware MLP | rmse | -0,0022 | [-0,0036; -0,0007] | 0,362 |
| Residue residual graph − Residue-aware MLP | neff_err | -0,0013 | [-0,0041; 0,0013] | 0,529 |
| Residue residual graph − Residue-aware MLP | js | -0,0003 | [-0,0005; -0,0001] | 0,350 |

## Устойчивость и время обучения

- current_graph: Spearman 0,5886 ± 0,0028 между seed.
- residue_aware_mlp: Spearman 0,5776 ± 0,0031 между seed.
- residue_residual_graph: Spearman 0,5831 ± 0,0013 между seed.

Суммарное время всех inner/outer fit: **55,2 мин**.

## Интерпретация

Residue-level эксперимент проверяет новый источник сигнала, а не очередную замену регрессора. Статические summary и attention используют один последний слой SaAMPLIFY; выравнивание не требуется.
Residue-aware ветвь является чистым отрицательным результатом по основной метрике: её не следует переносить в основной pipeline.
Хотя residue residual graph статистически улучшил MAE/RMSE/JS и сам residue-aware MLP, он статистически уступил current graph по Spearman. Ошибка Neff при этом не улучшилась.
Результат остаётся development-CV. Даже при положительном приросте окончательное утверждение требует новой внешней коллекции семейств, потому что прежний test уже многократно использовался в истории проекта.

## Файлы

- `sa_residue_aware_cv.ipynb` — воспроизводимый ноутбук;
- `analysis_outputs/sa_residue_aware_cv/` — метрики и checkpoints;
- `analysis_outputs/sa_residue_cache_dev240/` — residue-кэш;
- `analysis_outputs/sa_residue_aware_cv/residue_aware_cv.png` — график.

## Рекомендуемый следующий шаг

Оставить current graph основным ранжирующим алгоритмом. Для улучшения MAE/RMSE/JS без изменения Spearman следующим опытом должна быть cross-fitted монотонная калибровка его предсказаний. Если цель — именно рост Spearman, проверять нужно уже не ещё один pooling, а residue-level matching только между соседями графа.
