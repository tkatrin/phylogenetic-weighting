# Переоценка моделей по филогенетически осмысленным метрикам

## Короткий вывод

Новая основная метрика подтверждает, что calibrated graph и weight-first residual лучше current graph распределяют массу по эталонному дереву. Между двумя новыми вариантами различия нет.
Residual − current graph: Δ normalized tree-Wasserstein **-0,0030**, 95% CI [-0,0045; -0,0015].
Однако обе новые модели достоверно ухудшают quantile-balanced MAE. Поэтому по заранее сформулированному Pareto-правилу ни одна модель пока не является окончательным победителем.

## Метрики

| Метод | Tree-Wasserstein ↓ | Tree skill ↑ | MAE skill ↑ | Quantile-balanced MAE ↓ | Log-Neff error ↓ |
|---|---:|---:|---:|---:|---:|
| Uniform weights | 0,1217 | 0,0000 | 0,0000 | 0,7264 | 0,2691 |
| Current graph | 0,0920 | 0,2097 | 0,1701 | 0,4625 | 0,0989 |
| Calibrated graph | 0,0890 | 0,2399 | 0,1933 | 0,4674 | 0,1093 |
| Weight-first residual | 0,0890 | 0,2427 | 0,1940 | 0,4756 | 0,1011 |

## Парные сравнения с current graph

| Модель | Метрика | Δ | 95% CI | Решение |
|---|---|---:|---:|---|
| Calibrated graph | tree-Wasserstein | -0,0030 | [-0,0037; -0,0024] | лучше |
| Weight-first residual | tree-Wasserstein | -0,0030 | [-0,0045; -0,0015] | лучше |
| Calibrated graph | quantile-balanced MAE | 0,0049 | [0,0026; 0,0071] | хуже |
| Weight-first residual | quantile-balanced MAE | 0,0131 | [0,0083; 0,0180] | хуже |
| Calibrated graph | log-Neff | 0,0104 | [0,0059; 0,0149] | хуже |
| Weight-first residual | log-Neff | 0,0022 | [-0,0098; 0,0120] | различие не подтверждено |

## Uniform baseline

Все три модели достоверно лучше единичных весов. Tree-Wasserstein skill: current graph **0,2097**, calibrated graph **0,2399**, residual **0,2427**.

## Вариативность эталона из-за rooting

| Вариант GSC94 относительно midpoint | Tree-Wasserstein | MAE | Quantile-balanced MAE | Log-Neff |
|---|---:|---:|---:|---:|
| GSC94 as-is vs midpoint | 0,0178 | 0,0350 | 0,0405 | 0,0096 |
| GSC94 first-leaf vs midpoint | 0,0147 | 0,0302 | 0,0347 | 0,0126 |

Средняя ошибка current graph примерно в **5,7 раза** больше наблюдаемой rooting-вариативности GSC94. Следовательно, модель ещё не приблизилась к уровню неопределённости эталона.
Это только нижняя оценка шума: здесь не учтены bootstrap-деревья, другие выравнивания и повторная оценка длин ветвей.

## Интерпретация

Current graph и weight-first residual образуют Pareto-фронт. Residual лучше восстанавливает филогенетическое распределение массы и обычные веса, сохраняет Neff, но хуже работает с крайними весами. Current graph лучше сохраняет края, но хуже распределяет массу между ветвями дерева.
Residual и calibrated graph по tree-Wasserstein практически равны: Δ -0,0000, 95% CI [-0,0014; 0,0014].

## Следующий шаг

Следующее обучение следует проводить с дифференцируемым tree-Wasserstein loss по известным training-деревьям и отдельным quantile-balanced/tail loss. Дерево нужно только при обучении и оценке; применение модели останется MSA-free. Кандидат принимается только при улучшении tree-Wasserstein без ухудшения quantile-balanced MAE и log-Neff.

Текущие test-60 не использовались; результат остаётся development-CV.
