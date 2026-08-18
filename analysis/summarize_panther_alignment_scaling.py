from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor


SEED = 20260803
MODEL = "sa_end_to_end_seconds"
HENIKOFF = "henikoff_end_to_end_seconds"
CLUSTERING = "clustering_end_to_end_seconds"


def paired_mean_ci(delta: np.ndarray, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(20_000, len(delta)))
    means = delta[indices].mean(axis=1)
    return float(delta.mean()), *np.quantile(means, [0.025, 0.975]).tolist()


def cross_validated_selector(
    runtime: pd.DataFrame,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    data = runtime.merge(
        manifest[["FAM", "raw_length_min", "raw_length_mean"]],
        on="FAM",
        validate="one_to_one",
    )
    features = [
        "ANO",
        "raw_residues",
        "raw_length_min",
        "raw_length_median",
        "raw_length_mean",
        "raw_length_max",
    ]
    x = np.log1p(data[features].to_numpy(dtype=float))
    y = np.log(data[HENIKOFF].to_numpy() / data[MODEL].to_numpy())
    prediction = np.empty(len(data), dtype=float)
    folds = np.empty(len(data), dtype=int)
    splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(splitter.split(x)):
        model = DecisionTreeRegressor(
            max_depth=2,
            min_samples_leaf=8,
            random_state=SEED,
        ).fit(x[train], y[train])
        prediction[test] = model.predict(x[test])
        folds[test] = fold
    result = data[["FAM", "ANO", HENIKOFF, CLUSTERING, MODEL]].copy()
    result["outer_fold"] = folds
    result["predicted_log_henikoff_over_sa"] = prediction
    result["selected_method"] = np.where(prediction > 0, "SaAMPLIFY", "MAFFT+Henikoff")
    result["selected_seconds"] = np.where(
        prediction > 0,
        result[MODEL],
        result[HENIKOFF],
    )
    result["oracle_seconds"] = np.minimum(result[MODEL], result[HENIKOFF])
    return result


def summarize(
    runtime_path: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path,
    report_path: str | Path,
) -> dict[str, object]:
    runtime = pd.read_csv(runtime_path)
    manifest = pd.read_csv(manifest_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(runtime) != 200 or runtime["FAM"].nunique() != 200:
        raise AssertionError("The scaling confirmation must contain 200 families")

    method_rows = []
    for label, column in [
        ("SaAMPLIFY multiscale", MODEL),
        ("MAFFT + Henikoff", HENIKOFF),
        ("MAFFT + PANTHER clustering", CLUSTERING),
    ]:
        method_rows.append(
            {
                "method": label,
                "total_seconds": float(runtime[column].sum()),
                "median_family_seconds": float(runtime[column].median()),
                "p95_family_seconds": float(runtime[column].quantile(0.95)),
                "max_family_seconds": float(runtime[column].max()),
            }
        )
    method_summary = pd.DataFrame(method_rows)
    method_summary.to_csv(output_dir / "runtime_summary.csv", index=False)

    strategy_rows = []
    for strategy, group in runtime.groupby("mafft_auto_strategy", sort=False):
        strategy_rows.append(
            {
                "mafft_auto_strategy": strategy,
                "families": len(group),
                "model_wins_vs_henikoff": int((group[MODEL] < group[HENIKOFF]).sum()),
                "sa_total_seconds": float(group[MODEL].sum()),
                "henikoff_total_seconds": float(group[HENIKOFF].sum()),
                "clustering_total_seconds": float(group[CLUSTERING].sum()),
                "sa_over_henikoff_total": float(group[MODEL].sum() / group[HENIKOFF].sum()),
            }
        )
    strategy_summary = pd.DataFrame(strategy_rows)
    strategy_summary.to_csv(output_dir / "runtime_by_strategy.csv", index=False)

    delta = (runtime[HENIKOFF] - runtime[MODEL]).to_numpy()
    mean_delta, low, high = paired_mean_ci(delta)
    worst = runtime.loc[runtime[HENIKOFF].idxmax()]
    without_worst = runtime[runtime["FAM"] != worst["FAM"]]
    selector = cross_validated_selector(runtime, manifest)
    selector.to_csv(output_dir / "selector_outer_predictions.csv", index=False)
    candidate_rule = (runtime["ANO"] <= 589) & (runtime["raw_length_max"] > 1745)
    results = {
        "families": 200,
        "sequences": int(runtime["ANO"].sum()),
        "raw_residues": int(runtime["raw_residues"].sum()),
        "model_wins_vs_henikoff": int((runtime[MODEL] < runtime[HENIKOFF]).sum()),
        "model_wins_vs_clustering": int((runtime[MODEL] < runtime[CLUSTERING]).sum()),
        "sa_total_seconds": float(runtime[MODEL].sum()),
        "henikoff_total_seconds": float(runtime[HENIKOFF].sum()),
        "clustering_total_seconds": float(runtime[CLUSTERING].sum()),
        "sa_over_henikoff_total": float(runtime[MODEL].sum() / runtime[HENIKOFF].sum()),
        "sa_over_clustering_total": float(runtime[MODEL].sum() / runtime[CLUSTERING].sum()),
        "paired_mean_henikoff_minus_sa_seconds": mean_delta,
        "paired_mean_ci_2.5": low,
        "paired_mean_ci_97.5": high,
        "largest_mafft_family": str(worst["FAM"]),
        "largest_mafft_family_seconds": float(worst[HENIKOFF]),
        "largest_mafft_family_sa_seconds": float(worst[MODEL]),
        "sa_over_henikoff_without_largest_mafft_family": float(
            without_worst[MODEL].sum() / without_worst[HENIKOFF].sum()
        ),
        "oracle_hybrid_seconds": float(np.minimum(runtime[MODEL], runtime[HENIKOFF]).sum()),
        "cross_validated_selector_seconds": float(selector["selected_seconds"].sum()),
        "cross_validated_selector_sa_choices": int(selector["selected_method"].eq("SaAMPLIFY").sum()),
        "candidate_rule": "choose SaAMPLIFY when N <= 589 and maximum raw length > 1745 aa",
        "candidate_rule_choices": int(candidate_rule.sum()),
        "candidate_rule_seconds_apparent_in_sample": float(
            np.where(candidate_rule, runtime[MODEL], runtime[HENIKOFF]).sum()
        ),
        "candidate_rule_requires_new_holdout": True,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False)
    )

    def row(strategy: str) -> pd.Series:
        return strategy_summary.set_index("mafft_auto_strategy").loc[strategy]

    report = f"""# Полная скорость: SaAMPLIFY против MSA + классические веса

## Итог

Все методы получили только сырые FASTA. Измерены все 200 независимых PANTHER-семейств: {results['sequences']:,} последовательностей и {results['raw_residues']:,} аминокислотных остатков. MAFFT 7.526 запускался как `mafft --auto --amino --thread 10`; после нового MSA отдельно считались Henikoff и замороженная лучшая PANTHER-кластеризация.

| Pipeline | Суммарно, с | Медиана семейства, с | P95, с | Максимум, с |
|---|---:|---:|---:|---:|
| SaAMPLIFY multiscale | {method_summary.iloc[0].total_seconds:.1f} | {method_summary.iloc[0].median_family_seconds:.3f} | {method_summary.iloc[0].p95_family_seconds:.2f} | {method_summary.iloc[0].max_family_seconds:.1f} |
| MAFFT + Henikoff | {method_summary.iloc[1].total_seconds:.1f} | {method_summary.iloc[1].median_family_seconds:.3f} | {method_summary.iloc[1].p95_family_seconds:.2f} | {method_summary.iloc[1].max_family_seconds:.1f} |
| MAFFT + clustering | {method_summary.iloc[2].total_seconds:.1f} | {method_summary.iloc[2].median_family_seconds:.3f} | {method_summary.iloc[2].p95_family_seconds:.2f} | {method_summary.iloc[2].max_family_seconds:.1f} |

По сумме модель быстрее на {100 * (1-results['sa_over_henikoff_total']):.1f}% Henikoff и на {100 * (1-results['sa_over_clustering_total']):.1f}% кластеризации, но выигрывает лишь в {results['model_wins_vs_henikoff']}/200 семействах. Медианное семейство, наоборот, быстрее у MAFFT. Парная bootstrap-разность `Henikoff − model` равна {mean_delta:.3f} с на семейство, 95% CI [{low:.3f}; {high:.3f}], то есть общий выигрыш статистически неустойчив.

Главный выброс — {worst.FAM}: MAFFT + Henikoff {worst[HENIKOFF]:.1f} с против {worst[MODEL]:.1f} с модели. Без него модель была бы в {without_worst[MODEL].sum() / without_worst[HENIKOFF].sum():.3f} раза медленнее MAFFT + Henikoff. Поэтому корректное утверждение — не общий speedup, а преимущество на определённом типе семейств.

## Где модель быстрее

| Режим `MAFFT --auto` | Семейств | Побед модели | SaAMPLIFY, с | MAFFT + Henikoff, с | Отношение model / classical |
|---|---:|---:|---:|---:|---:|
| L-INS-i, до 1000 итераций | {int(row('L-INS-i (max 1000 iterations)').families)} | {int(row('L-INS-i (max 1000 iterations)').model_wins_vs_henikoff)} | {row('L-INS-i (max 1000 iterations)').sa_total_seconds:.1f} | {row('L-INS-i (max 1000 iterations)').henikoff_total_seconds:.1f} | {row('L-INS-i (max 1000 iterations)').sa_over_henikoff_total:.3f} |
| L-INS-i, до 2 итераций | {int(row('L-INS-i (max 2 iterations)').families)} | {int(row('L-INS-i (max 2 iterations)').model_wins_vs_henikoff)} | {row('L-INS-i (max 2 iterations)').sa_total_seconds:.1f} | {row('L-INS-i (max 2 iterations)').henikoff_total_seconds:.1f} | {row('L-INS-i (max 2 iterations)').sa_over_henikoff_total:.3f} |
| FFT-NS-i, до 2 итераций | {int(row('FFT-NS-i (max 2 iterations)').families)} | {int(row('FFT-NS-i (max 2 iterations)').model_wins_vs_henikoff)} | {row('FFT-NS-i (max 2 iterations)').sa_total_seconds:.1f} | {row('FFT-NS-i (max 2 iterations)').henikoff_total_seconds:.1f} | {row('FFT-NS-i (max 2 iterations)').sa_over_henikoff_total:.3f} |
| FFT-NS-2 | {int(row('FFT-NS-2').families)} | {int(row('FFT-NS-2').model_wins_vs_henikoff)} | {row('FFT-NS-2').sa_total_seconds:.1f} | {row('FFT-NS-2').henikoff_total_seconds:.1f} | {row('FFT-NS-2').sa_over_henikoff_total:.3f} |

Модель особенно выгодна для умеренного числа длинных, неоднородных белков, пока `--auto` сохраняет итеративное уточнение. Примеры: PTHR24039 (217 последовательностей, максимум 9782 aa) — ускорение 12.3×; PTHR24126 (422, максимум 4380 aa) — 5.4×; PTHR43081 (159, максимум 5140 aa) — 4.7×. После перехода к FFT-NS-2 на сотнях и тысячах последовательностей MAFFT резко ускоряется: на этой группе модель суммарно медленнее в 8.2 раза.

## Сложность

Оптимальное MSA с sum-of-pairs целевой функцией в общем случае NP-hard; поэтому практические программы используют эвристики ([Just, 2001](https://doi.org/10.1089/106652701753307511)). Для прогрессивного/FFT-NS-i семейства методов MAFFT опубликована оценка `O(N²L) + O(NL²)` по времени и `O(N²) + O(L²) + O(NL)` по памяти, где `N` — число последовательностей, `L` — характерная длина ([Katoh & Toh, 2008](https://academic.oup.com/bib/article/9/4/286/266493)). Быстрый FFT-NS-2 использует приблизительные k-mer distances, но исходная матрица расстояний всё равно требует `O(N²)` операций ([официальное описание MAFFT](https://mafft.cbrc.jp/alignment/software/algorithms/algorithms.html)). Для очень больших `N` PartTree сокращает построение guide tree до среднего `O(N log N)`, ценой некоторой точности ([Katoh & Toh, 2007](https://doi.org/10.1093/bioinformatics/btl592)).

SaAMPLIFY считает каждую последовательность независимо. При ограничении chunk 1022 residue стоимость embeddings равна сумме квадратов длин chunks и сверху линейна по общему числу остатков с коэффициентом chunk size. Но текущая голова строит полную `N×N` матрицу расстояний: `O(N²D)` времени и `O(N²)` памяти. Поэтому нынешняя архитектура не имеет асимптотического преимущества над PartTree на десятках тысяч последовательностей. Её ниша — дорогие по длине MSA при умеренном `N`.

## Возможный hybrid

Простое дерево глубины 2, обучаемое только на известных до выравнивания размерах FASTA, в честной 5-fold CV выбирает SaAMPLIFY для {results['cross_validated_selector_sa_choices']} семейств и даёт {results['cross_validated_selector_seconds']:.1f} с против {results['henikoff_total_seconds']:.1f} с always-MAFFT и {results['sa_total_seconds']:.1f} с always-SaAMPLIFY. Однако этот итог также чувствителен к тяжёлому выбросу.

После просмотра всех данных получено понятное кандидатное правило: использовать модель при `N ≤ 589` и максимальной длине `> 1745 aa`, иначе MAFFT. На этих же данных оно выглядит очень сильным, но это уже post-hoc результат и требует проверки на следующих независимых семействах до практического применения.

## Ограничения

- Wall-clock относится к Apple M5: MAFFT использовал 10 CPU threads, SaAMPLIFY — MPS GPU.
- Модель и MAFFT были прогреты; установка и скачивание checkpoint не включены. Загрузка SaAMPLIFY занимает ещё около 0.73 с один раз на процесс.
- Измерено `--auto`, то есть стандартный компромисс MAFFT. Принудительный `--retree 1` может быть примерно вдвое быстрее, но грубее; официальный MAFFT прямо отмечает этот компромисс ([MAFFT tips](https://mafft.cbrc.jp/alignment/software/tips.html)).
- Время обучения головы не относится к применению обученной модели и не включено.
- Эти 200 семейств раскрыты; кандидатный hybrid-selector нельзя считать независимо подтверждённым.
"""
    Path(report_path).write_text(report)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize PANTHER runtime scaling")
    parser.add_argument("--runtime-path", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize(
        args.runtime_path,
        args.manifest_path,
        args.output_dir,
        args.report_path,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
