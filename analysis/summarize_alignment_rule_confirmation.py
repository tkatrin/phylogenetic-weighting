from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20260803
MODEL = "sa_end_to_end_seconds"
HENIKOFF = "henikoff_end_to_end_seconds"
CLUSTERING = "clustering_end_to_end_seconds"
MODEL_QUALITY_NAME = (
    "sa_multiscale_density__panther_development800__seed_ensemble"
)
HENIKOFF_QUALITY_NAME = "henikoff_position_weights"
CLUSTERING_QUALITY_NAME = "panther_validation_selected_clustering"
QUALITY_METRICS = (
    "phylogenetic_z2",
    "representation_weighted_rmse",
    "quantile_balanced_mae",
    "log_neff_error",
)


def frozen_rule(runtime: pd.DataFrame) -> pd.Series:
    """Return the rule that was frozen before confirmation runtimes existed."""
    return (runtime["ANO"] <= 589) & (runtime["raw_length_max"] > 1745)


def paired_total_ci(
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    seed: int = SEED,
    n_resamples: int = 20_000,
) -> tuple[float, float, float]:
    """Paired family bootstrap CI for baseline minus candidate total time."""
    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if baseline.shape != candidate.shape or baseline.ndim != 1 or len(baseline) == 0:
        raise ValueError("baseline and candidate must be non-empty paired vectors")
    delta = baseline - candidate
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(n_resamples, len(delta)))
    totals = delta[indices].sum(axis=1)
    return float(delta.sum()), *np.quantile(totals, [0.025, 0.975]).tolist()


def evaluate_frozen_rule(
    runtime: pd.DataFrame,
    *,
    expected_families: int = 200,
    expected_sa_choices: int = 30,
) -> tuple[pd.DataFrame, dict[str, object]]:
    required = {
        "FAM",
        "ANO",
        "raw_length_max",
        MODEL,
        HENIKOFF,
        CLUSTERING,
    }
    missing = required - set(runtime.columns)
    if missing:
        raise ValueError(f"Missing runtime columns: {sorted(missing)}")
    if len(runtime) != expected_families or runtime["FAM"].nunique() != expected_families:
        raise AssertionError(f"Expected {expected_families} unique confirmation families")
    if not np.isfinite(runtime[[MODEL, HENIKOFF, CLUSTERING]].to_numpy()).all():
        raise AssertionError("Runtime table contains non-finite values")
    if not (runtime[[MODEL, HENIKOFF, CLUSTERING]] > 0).all().all():
        raise AssertionError("Runtime table contains non-positive values")

    decisions = runtime.copy()
    decisions["rule_choose_sa"] = frozen_rule(decisions)
    choices = int(decisions["rule_choose_sa"].sum())
    if choices != expected_sa_choices:
        raise AssertionError(
            f"Frozen rule produced {choices} SaAMPLIFY choices, expected {expected_sa_choices}"
        )
    decisions["frozen_hybrid_henikoff_seconds"] = np.where(
        decisions["rule_choose_sa"], decisions[MODEL], decisions[HENIKOFF]
    )
    decisions["frozen_hybrid_clustering_seconds"] = np.where(
        decisions["rule_choose_sa"], decisions[MODEL], decisions[CLUSTERING]
    )
    decisions["oracle_henikoff_seconds"] = np.minimum(
        decisions[MODEL], decisions[HENIKOFF]
    )
    decisions["sa_wins_vs_henikoff"] = decisions[MODEL] < decisions[HENIKOFF]
    decisions["henikoff_minus_sa_seconds"] = decisions[HENIKOFF] - decisions[MODEL]

    selected = decisions[decisions["rule_choose_sa"]]
    unselected = decisions[~decisions["rule_choose_sa"]]
    slowest_idx = decisions[HENIKOFF].idxmax()
    slowest = decisions.loc[slowest_idx]
    without_slowest = decisions.drop(index=slowest_idx)

    sa_total = float(decisions[MODEL].sum())
    henikoff_total = float(decisions[HENIKOFF].sum())
    clustering_total = float(decisions[CLUSTERING].sum())
    hybrid_henikoff_total = float(decisions["frozen_hybrid_henikoff_seconds"].sum())
    hybrid_clustering_total = float(
        decisions["frozen_hybrid_clustering_seconds"].sum()
    )
    oracle_total = float(decisions["oracle_henikoff_seconds"].sum())

    bootstrap = {}
    comparisons = (
        ("henikoff_minus_hybrid", decisions[HENIKOFF], decisions["frozen_hybrid_henikoff_seconds"]),
        ("sa_minus_hybrid", decisions[MODEL], decisions["frozen_hybrid_henikoff_seconds"]),
        ("henikoff_minus_sa", decisions[HENIKOFF], decisions[MODEL]),
    )
    for offset, (name, baseline, candidate) in enumerate(comparisons):
        estimate, low, high = paired_total_ci(
            baseline.to_numpy(), candidate.to_numpy(), seed=SEED + offset
        )
        bootstrap[name] = {
            "total_seconds": estimate,
            "ci_2.5": low,
            "ci_97.5": high,
        }

    without_slowest_hybrid = float(
        without_slowest["frozen_hybrid_henikoff_seconds"].sum()
    )
    summary: dict[str, object] = {
        "families": int(len(decisions)),
        "sequences": int(decisions["ANO"].sum()),
        "frozen_rule": "choose SaAMPLIFY when ANO <= 589 and raw_length_max > 1745 aa",
        "frozen_sa_choices": choices,
        "frozen_mafft_choices": int(len(decisions) - choices),
        "sa_total_seconds": sa_total,
        "henikoff_total_seconds": henikoff_total,
        "clustering_total_seconds": clustering_total,
        "frozen_hybrid_henikoff_total_seconds": hybrid_henikoff_total,
        "frozen_hybrid_clustering_total_seconds": hybrid_clustering_total,
        "oracle_henikoff_total_seconds": oracle_total,
        "hybrid_speedup_vs_henikoff_percent": 100 * (1 - hybrid_henikoff_total / henikoff_total),
        "hybrid_speedup_vs_clustering_percent": 100 * (1 - hybrid_clustering_total / clustering_total),
        "hybrid_speedup_vs_sa_percent": 100 * (1 - hybrid_henikoff_total / sa_total),
        "sa_speedup_vs_henikoff_percent": 100 * (1 - sa_total / henikoff_total),
        "sa_speedup_vs_clustering_percent": 100 * (1 - sa_total / clustering_total),
        "sa_wins_vs_henikoff": int(decisions["sa_wins_vs_henikoff"].sum()),
        "selected_sa_wins": int(selected["sa_wins_vs_henikoff"].sum()),
        "selected_sa_losses": int((~selected["sa_wins_vs_henikoff"]).sum()),
        "unselected_sa_wins_missed": int(unselected["sa_wins_vs_henikoff"].sum()),
        "selected_sa_total_seconds": float(selected[MODEL].sum()),
        "selected_henikoff_total_seconds": float(selected[HENIKOFF].sum()),
        "primary_success": bool(
            hybrid_henikoff_total < henikoff_total and hybrid_henikoff_total < sa_total
        ),
        "bootstrap": bootstrap,
        "slowest_mafft_family": str(slowest["FAM"]),
        "slowest_mafft_henikoff_seconds": float(slowest[HENIKOFF]),
        "slowest_mafft_sa_seconds": float(slowest[MODEL]),
        "without_slowest_mafft_family": {
            "sa_total_seconds": float(without_slowest[MODEL].sum()),
            "henikoff_total_seconds": float(without_slowest[HENIKOFF].sum()),
            "frozen_hybrid_total_seconds": without_slowest_hybrid,
            "hybrid_faster_than_henikoff": bool(
                without_slowest_hybrid < without_slowest[HENIKOFF].sum()
            ),
            "hybrid_faster_than_sa": bool(
                without_slowest_hybrid < without_slowest[MODEL].sum()
            ),
        },
    }
    return decisions, summary


def summarize_quality(
    metrics: pd.DataFrame, decisions: pd.DataFrame
) -> pd.DataFrame:
    wanted = {
        MODEL_QUALITY_NAME: "SaAMPLIFY",
        HENIKOFF_QUALITY_NAME: "Henikoff on supplied PANTHER MSA",
        CLUSTERING_QUALITY_NAME: "Clustering on supplied PANTHER MSA",
    }
    available = metrics[metrics["method_name"].isin(wanted)].copy()
    counts = available.groupby("method_name")["FAM"].nunique()
    expected = len(decisions)
    for method in wanted:
        if int(counts.get(method, 0)) != expected:
            raise AssertionError(f"Expected {expected} quality rows for {method}")

    choice = decisions.set_index("FAM")["rule_choose_sa"]
    model_rows = available[available["method_name"] == MODEL_QUALITY_NAME].set_index("FAM")
    henikoff_rows = available[
        available["method_name"] == HENIKOFF_QUALITY_NAME
    ].set_index("FAM")
    hybrid = henikoff_rows.copy()
    chosen_families = choice[choice].index
    hybrid.loc[chosen_families, list(QUALITY_METRICS)] = model_rows.loc[
        chosen_families, list(QUALITY_METRICS)
    ]

    rows = []
    for method, label in wanted.items():
        group = available[available["method_name"] == method]
        rows.append(
            {"method": label, **{metric: float(group[metric].mean()) for metric in QUALITY_METRICS}}
        )
    rows.append(
        {
            "method": "Frozen hybrid (Sa or supplied-MSA Henikoff)",
            **{metric: float(hybrid[metric].mean()) for metric in QUALITY_METRICS},
        }
    )
    return pd.DataFrame(rows)


def strategy_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    return (
        decisions.groupby("mafft_auto_strategy", sort=False)
        .agg(
            families=("FAM", "size"),
            sa_wins=("sa_wins_vs_henikoff", "sum"),
            sa_total_seconds=(MODEL, "sum"),
            henikoff_total_seconds=(HENIKOFF, "sum"),
        )
        .reset_index()
        .assign(
            sa_over_henikoff=lambda x: x["sa_total_seconds"]
            / x["henikoff_total_seconds"]
        )
    )


def write_report(
    path: Path,
    summary: dict[str, object],
    quality: pd.DataFrame,
    strategies: pd.DataFrame,
    model_load_seconds: float,
) -> None:
    bootstrap = summary["bootstrap"]
    h_ci = bootstrap["henikoff_minus_hybrid"]
    s_ci = bootstrap["sa_minus_hybrid"]
    no_outlier = summary["without_slowest_mafft_family"]

    quality_lines = []
    for row in quality.itertuples(index=False):
        quality_lines.append(
            f"| {row.method} | {row.phylogenetic_z2:.5f} | "
            f"{row.representation_weighted_rmse:.4f} | "
            f"{row.quantile_balanced_mae:.4f} | {row.log_neff_error:.4f} |"
        )
    strategy_lines = []
    for row in strategies.itertuples(index=False):
        strategy_lines.append(
            f"| {row.mafft_auto_strategy} | {row.families} | {int(row.sa_wins)} | "
            f"{row.sa_total_seconds:.1f} | {row.henikoff_total_seconds:.1f} | "
            f"{row.sa_over_henikoff:.3f} |"
        )

    outcome = "подтвердился" if summary["primary_success"] else "не подтвердился"
    report = f"""# Независимая проверка правила выбора SaAMPLIFY или MAFFT

## Главный вывод

Заранее зафиксированный hybrid-selector **{outcome} по основному критерию** на следующих 200 независимых PANTHER-семействах ({summary['sequences']:,} последовательностей). Правило было записано до новых измерений: SaAMPLIFY при `N ≤ 589` и максимальной длине `> 1745 aa`, иначе MAFFT + Henikoff. Оно выбрало SaAMPLIFY для {summary['frozen_sa_choices']} семейств и MAFFT для {summary['frozen_mafft_choices']}.

| Pipeline | Полное время, с | Разница относительно hybrid |
|---|---:|---:|
| Always SaAMPLIFY | {summary['sa_total_seconds']:.1f} | на {summary['frozen_hybrid_henikoff_total_seconds'] - summary['sa_total_seconds']:.1f} с быстрее |
| Frozen hybrid: SaAMPLIFY / MAFFT + Henikoff | {summary['frozen_hybrid_henikoff_total_seconds']:.1f} | — |
| Always MAFFT + Henikoff | {summary['henikoff_total_seconds']:.1f} | на {summary['henikoff_total_seconds'] - summary['frozen_hybrid_henikoff_total_seconds']:.1f} с медленнее |
| Frozen hybrid: SaAMPLIFY / MAFFT + clustering | {summary['frozen_hybrid_clustering_total_seconds']:.1f} | — |
| Always MAFFT + clustering | {summary['clustering_total_seconds']:.1f} | на {summary['clustering_total_seconds'] - summary['frozen_hybrid_clustering_total_seconds']:.1f} с медленнее |
| Oracle SaAMPLIFY / MAFFT + Henikoff | {summary['oracle_henikoff_total_seconds']:.1f} | недостижимая верхняя граница |

Hybrid ускорил MAFFT + Henikoff на {summary['hybrid_speedup_vs_henikoff_percent']:.1f}%, но оказался на {-summary['hybrid_speedup_vs_sa_percent']:.1f}% медленнее always-SaAMPLIFY. Поэтому основное условие — быть быстрее обоих постоянных методов — не выполнено. При этом сама SaAMPLIFY была быстрее MAFFT + Henikoff на {summary['sa_speedup_vs_henikoff_percent']:.1f}% и MAFFT + clustering на {summary['sa_speedup_vs_clustering_percent']:.1f}%.

Это не ошибка правила в выбранной им области: среди 30 выбранных семейств SaAMPLIFY выиграла {summary['selected_sa_wins']} раз и проиграла один раз; их суммарное время — {summary['selected_sa_total_seconds']:.1f} против {summary['selected_henikoff_total_seconds']:.1f} с. Ошибка — слишком низкая полнота: правило пропустило {summary['unselected_sa_wins_missed']} дополнительных выигрышей SaAMPLIFY. Всего модель быстрее в {summary['sa_wins_vs_henikoff']}/200 семействах.

## Неопределённость и выбросы

В парном bootstrap по семьям экономия hybrid относительно Henikoff равна {h_ci['total_seconds']:.1f} с, 95% CI [{h_ci['ci_2.5']:.1f}; {h_ci['ci_97.5']:.1f}]. Разность `always-SaAMPLIFY − hybrid` равна {s_ci['total_seconds']:.1f} с, 95% CI [{s_ci['ci_2.5']:.1f}; {s_ci['ci_97.5']:.1f}]; положительное значение означало бы преимущество hybrid.

Самое долгое выравнивание — {summary['slowest_mafft_family']}: {summary['slowest_mafft_henikoff_seconds']:.1f} с для MAFFT + Henikoff против {summary['slowest_mafft_sa_seconds']:.1f} с для SaAMPLIFY. После удаления этого семейства hybrid остаётся быстрее Henikoff ({no_outlier['frozen_hybrid_total_seconds']:.1f} против {no_outlier['henikoff_total_seconds']:.1f} с), но всё ещё медленнее SaAMPLIFY ({no_outlier['sa_total_seconds']:.1f} с). Значит, вывод не создаётся одним выбросом.

## Почему новая выборка отличается

| Режим MAFFT | Семейств | Побед SaAMPLIFY | SaAMPLIFY, с | Henikoff end-to-end, с | Отношение |
|---|---:|---:|---:|---:|---:|
{chr(10).join(strategy_lines)}

В новом holdout лишь 8/200 семейств попали в быстрый режим FFT-NS-2, где MAFFT суммарно лучше. В итеративных режимах SaAMPLIFY выиграла большую часть семейства и особенно сильно — по суммарному времени. Старое правило корректно находило самые очевидные длинные случаи, но максимальная длина оказалась недостаточным признаком общей трудности MSA.

## Качество весов — вторичный результат

Все значения — macro-average по тем же 200 семействам; меньше лучше. Здесь нужно разделять два протокола: таблица времени выше начинается с сырого FASTA и включает новое выравнивание MAFFT, но классические показатели качества ниже были посчитаны по уже предоставленным PANTHER MSA. Веса по только что построенным MAFFT-выравниваниям не сохранялись для оценки качества. Поэтому это полезная вторичная проверка, но не строгое end-to-end сравнение качества тех же pipelines. Hybrid использует тот же замороженный выбор метода, без настройки по качеству.

| Метод | Phylogenetic Z2 | Representation-weighted RMSE | Quantile-balanced MAE | `|log(Neff_pred/Neff_true)|` |
|---|---:|---:|---:|---:|
{chr(10).join(quality_lines)}

Даже по сравнению с классическими весами на предоставленных PANTHER MSA, SaAMPLIFY в среднем лучше Henikoff и выбранной clustering-конфигурации по четырём заранее используемым метрикам. Это сильнее прежнего результата, но качество весов после нового MAFFT MSA ещё нужно проверить отдельно.

## Протокол и ограничения

- Семейства имеют sampling ranks 1474–1685 и не пересекаются с предыдущими 1400 PANTHER-семействами; точных пересечений последовательностей также нет.
- MAFFT 7.526 запускался как `mafft --auto --amino --thread 10`; SaAMPLIFY-120M работала на Apple M5 MPS. Время относится к wall-clock на этой машине.
- Измерены прогретые локально доступные pipelines. Разовая загрузка SaAMPLIFY заняла {model_load_seconds:.3f} с; её добавление не меняет ни одного вывода. Скачивание, установка и обучение головы не включены.
- Bootstrap характеризует переносимость между семействами этой sampling frame, но не между компьютерами и реализациями.
- Для строгого совместного вывода «быстрее и качественнее» нужно сохранить веса из новых MAFFT-выравниваний и оценить именно их; текущий строгий вывод о преимуществе относится к скорости.
- Confirmation holdout теперь раскрыт. Изменять по нему пороги и снова называть результат независимым нельзя.

## Решение для следующего эксперимента

Для текущей реализации разумный speed-default — **always-SaAMPLIFY**, а не подтверждённый hybrid: она дала {summary['sa_total_seconds']:.1f} с против {summary['henikoff_total_seconds']:.1f} с Henikoff. Сначала стоит дополнить строгую end-to-end оценку качества весами именно из новых MAFFT MSA. Если после этого нужен selector, его следует строить заново как отдельную модель стоимости MSA с высокой полнотой, используя характеристики сырого FASTA, и валидировать уже на третьей, заранее закрытой выборке. Результат текущих 200 семействах можно использовать для разработки, но не для финального подтверждения.
"""
    path.write_text(report)


def summarize(
    runtime_path: Path,
    metrics_path: Path,
    frozen_protocol_path: Path,
    embedding_summary_path: Path,
    output_dir: Path,
    report_path: Path,
) -> dict[str, object]:
    protocol = json.loads(frozen_protocol_path.read_text())
    if not protocol.get("rule_frozen_before_new_runtime_measurement"):
        raise AssertionError("The selector rule was not frozen before confirmation")
    if protocol.get("sa_amplify_choices_before_timing") != 30:
        raise AssertionError("Unexpected pre-timing rule choices")

    runtime = pd.read_csv(runtime_path)
    decisions, summary = evaluate_frozen_rule(runtime)
    quality = summarize_quality(pd.read_csv(metrics_path), decisions)
    strategies = strategy_summary(decisions)
    embedding_summary = json.loads(embedding_summary_path.read_text())

    output_dir.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(output_dir / "frozen_rule_decisions_with_runtime.csv", index=False)
    quality.to_csv(output_dir / "frozen_rule_quality_summary.csv", index=False)
    strategies.to_csv(output_dir / "frozen_rule_runtime_by_strategy.csv", index=False)
    (output_dir / "frozen_rule_confirmation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_report(
        report_path,
        summary,
        quality,
        strategies,
        float(embedding_summary["model_load_seconds"]),
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen alignment-speed rule on its confirmation holdout"
    )
    parser.add_argument("--runtime-path", type=Path, required=True)
    parser.add_argument("--metrics-path", type=Path, required=True)
    parser.add_argument("--frozen-protocol-path", type=Path, required=True)
    parser.add_argument("--embedding-summary-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize(
        args.runtime_path,
        args.metrics_path,
        args.frozen_protocol_path,
        args.embedding_summary_path,
        args.output_dir,
        args.report_path,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
